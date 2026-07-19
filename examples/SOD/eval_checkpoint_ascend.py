# Copyright 2026 The SOD-Ascend Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
"""Text-only AIME/GPQA checkpoint evaluation with vLLM-Ascend.

Workers generate one JSONL record per problem and are resumable.  Aggregation
reports sample accuracy, majority@N, pass@N, answer-format rate, token count,
and length clipping.  This evaluator deliberately exposes no external tools;
the agentic SandboxFusion evaluation remains a separate protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


DEFAULT_DATA_ROOT = Path("/home/wxq/project/data/SOD/Open-AgentRL-Eval")
PROMPT_VERSION = "sod-text-only-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--model-label")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--max-model-len", type=int, default=12288)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.78)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="sod_ascend")
    parser.add_argument("--wandb-name", default="qwen3_1p7b_sft_vs_base_text_eval")
    args = parser.parse_args()
    if not args.aggregate and (not args.model or not args.model_label):
        parser.error("worker mode requires --model and --model-label")
    if not 0 <= args.shard_id < args.num_shards:
        parser.error("--shard-id must be in [0, --num-shards)")
    return args


def load_problems(data_root: Path) -> list[dict[str, Any]]:
    specs = [
        ("aime2024", data_root / "aime2024/aime_2024_problems.parquet"),
        ("aime2025", data_root / "aime2025/aime_2025_problems.parquet"),
        ("gpqa_diamond", data_root / "gpqa-diamond/gpqa_diamond.parquet"),
    ]
    problems: list[dict[str, Any]] = []
    for dataset, path in specs:
        for local_index, row in enumerate(pq.read_table(path).to_pylist()):
            if dataset == "aime2024":
                problem_id = str(row["ID"])
                question = str(row["Problem"])
                answer = str(row["Answer"])
                task = "math"
            elif dataset == "aime2025":
                problem_id = str(row["id"])
                question = str(row["problem"])
                answer = str(row["answer"])
                task = "math"
            else:
                problem_id = str(local_index)
                question = str(row["problem"])
                answer = str(row["solution"])
                task = "science"
            problems.append(
                {
                    "global_index": len(problems),
                    "dataset": dataset,
                    "problem_id": problem_id,
                    "question": question,
                    "answer": answer,
                    "task": task,
                }
            )
    return problems


def build_messages(problem: dict[str, Any]) -> list[dict[str, str]]:
    if problem["task"] == "math":
        instruction = (
            "Solve the following problem using only your internal reasoning; external tools are not available. "
            "Think carefully and put only the final numerical answer inside \\boxed{}.\n\n"
        )
    else:
        instruction = (
            "Solve the following multiple-choice science problem using only your internal reasoning; external "
            "tools are not available. Think carefully and put only the final uppercase option letter inside "
            "\\boxed{}.\n\n"
        )
    return [
        {"role": "system", "content": "You are a careful reasoning assistant."},
        {"role": "user", "content": instruction + problem["question"]},
    ]


def eval_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "prompt_version": PROMPT_VERSION,
        "model": str(Path(args.model).resolve()) if args.model else None,
        "model_label": args.model_label,
        "n": args.n,
        "max_tokens": args.max_tokens,
        "max_model_len": args.max_model_len,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "seed": args.seed,
        "enable_thinking": True,
        "tools": False,
    }


def fingerprint(config: dict[str, Any]) -> str:
    payload = json.dumps(config, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def worker_output_path(args: argparse.Namespace) -> Path:
    return args.output_dir / f"{args.model_label}.shard-{args.shard_id:02d}-of-{args.num_shards:02d}.jsonl"


def read_completed(output_dir: Path, model_label: str, expected_fingerprint: str) -> set[str]:
    """Read completed keys across old and current sharding layouts.

    Evaluation can therefore be resharded (for example, TP=2/two shards to
    TP=1/four shards) without regenerating records already persisted by a
    previous worker topology.
    """
    completed: set[str] = set()
    for path in sorted(output_dir.glob(f"{model_label}.shard-*.jsonl")):
        with path.open() as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("fingerprint") != expected_fingerprint:
                    raise RuntimeError(f"Incompatible record in {path}:{line_number}; use a new output directory.")
                completed.add(f"{record['dataset']}::{record['problem_id']}")
    return completed


def score_text(text: str, answer: str) -> dict[str, Any]:
    from verl.utils.reward_score import math_dapo

    try:
        result = math_dapo.compute_score(text, answer, strict_box_verify=True)
        return {
            "correct": bool(result.get("acc", False)),
            "pred": result.get("pred"),
            "score": float(result.get("score", -1.0)),
        }
    except Exception as exc:  # keep a malformed generation from aborting a shard
        return {"correct": False, "pred": None, "score": -1.0, "score_error": f"{type(exc).__name__}: {exc}"}


def run_worker(args: argparse.Namespace) -> None:
    from vllm import LLM, SamplingParams

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = eval_config(args)
    config_fingerprint = fingerprint(config)
    output_path = worker_output_path(args)
    completed = read_completed(args.output_dir, args.model_label, config_fingerprint)
    problems = [p for p in load_problems(args.data_root) if p["global_index"] % args.num_shards == args.shard_id]
    if args.limit > 0:
        problems = problems[: args.limit]
    pending = [p for p in problems if f"{p['dataset']}::{p['problem_id']}" not in completed]
    print(
        f"worker={args.model_label}/{args.shard_id} assigned={len(problems)} "
        f"completed={len(completed)} pending={len(pending)} output={output_path}",
        flush=True,
    )
    if not pending:
        return

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=max(args.batch_size * args.n, 64),
        max_num_batched_tokens=args.max_model_len,
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        enforce_eager=True,
        seed=args.seed + args.shard_id,
    )
    sampling = SamplingParams(
        n=args.n,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    with output_path.open("a", buffering=1) as output_file:
        for offset in range(0, len(pending), args.batch_size):
            batch = pending[offset : offset + args.batch_size]
            request_outputs = llm.chat(
                [build_messages(problem) for problem in batch],
                sampling_params=sampling,
                use_tqdm=True,
                chat_template_kwargs={"enable_thinking": True},
            )
            if len(request_outputs) != len(batch):
                raise RuntimeError(f"Expected {len(batch)} request outputs, got {len(request_outputs)}")
            for problem, request_output in zip(batch, request_outputs, strict=True):
                samples = []
                for candidate in request_output.outputs:
                    scored = score_text(candidate.text, problem["answer"])
                    samples.append(
                        {
                            "text": candidate.text,
                            "token_count": len(candidate.token_ids),
                            "finish_reason": candidate.finish_reason,
                            **scored,
                        }
                    )
                record = {
                    "fingerprint": config_fingerprint,
                    "config": config,
                    "dataset": problem["dataset"],
                    "problem_id": problem["problem_id"],
                    "global_index": problem["global_index"],
                    "answer": problem["answer"],
                    "samples": samples,
                }
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(
                f"worker={args.model_label}/{args.shard_id} generated={min(offset + len(batch), len(pending))}/{len(pending)}",
                flush=True,
            )


def majority_is_correct(samples: list[dict[str, Any]], answer: str) -> bool:
    predictions = [str(sample["pred"]) for sample in samples if sample.get("pred") not in (None, "")]
    if not predictions:
        return False
    majority_prediction = Counter(predictions).most_common(1)[0][0]
    return score_text(f"\\boxed{{{majority_prediction}}}", answer)["correct"]


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    samples = [sample for record in records for sample in record["samples"]]
    token_counts = [sample["token_count"] for sample in samples]
    return {
        "problems": len(records),
        "samples": len(samples),
        "sample_accuracy": sum(sample["correct"] for sample in samples) / max(len(samples), 1),
        "majority_at_n": sum(majority_is_correct(record["samples"], record["answer"]) for record in records)
        / max(len(records), 1),
        "pass_at_n": sum(any(sample["correct"] for sample in record["samples"]) for record in records)
        / max(len(records), 1),
        "format_rate": sum(sample.get("pred") not in (None, "") for sample in samples) / max(len(samples), 1),
        "avg_output_tokens": statistics.fmean(token_counts) if token_counts else 0.0,
        "length_clip_rate": sum(sample.get("finish_reason") == "length" for sample in samples) / max(len(samples), 1),
    }


def format_pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    models = summary["models"]
    baseline = "base"
    candidate = "sft"
    lines = [
        "# Qwen3-1.7B SFT checkpoint text-only evaluation",
        "",
        "The baseline is the untrained `/home/wxq/project/model/Qwen3-1.7B`; the candidate is the final ",
        "cold-start SFT checkpoint. Both use identical prompts and sampling. External tools are disabled, so this ",
        "measures checkpoint reasoning quality rather than the full SandboxFusion agentic protocol.",
        "",
        "| Dataset | Model | Problems | Sample accuracy | Majority@N | Pass@N | Format rate | Avg tokens | Clip rate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in ("aime2024", "aime2025", "gpqa_diamond", "all"):
        for model in (baseline, candidate):
            metric = models[model][dataset]
            lines.append(
                f"| {dataset} | {model} | {metric['problems']} | {format_pct(metric['sample_accuracy'])} | "
                f"{format_pct(metric['majority_at_n'])} | {format_pct(metric['pass_at_n'])} | "
                f"{format_pct(metric['format_rate'])} | {metric['avg_output_tokens']:.1f} | "
                f"{format_pct(metric['length_clip_rate'])} |"
            )
    lines.extend(
        [
            "",
            "## SFT minus baseline",
            "",
            "| Dataset | Sample accuracy delta | Majority@N delta | Pass@N delta |",
            "|---|---:|---:|---:|",
        ]
    )
    for dataset, delta in summary["delta_sft_minus_base"].items():
        lines.append(
            f"| {dataset} | {100 * delta['sample_accuracy']:+.2f} pp | "
            f"{100 * delta['majority_at_n']:+.2f} pp | {100 * delta['pass_at_n']:+.2f} pp |"
        )
    lines.extend(["", "## Configuration", "", "```json", json.dumps(summary["config"], indent=2), "```", ""])
    path.write_text("\n".join(lines))


def upload_wandb(summary: dict[str, Any], args: argparse.Namespace) -> str:
    import wandb

    run = wandb.init(project=args.wandb_project, name=args.wandb_name, config=summary["config"])
    flat_metrics: dict[str, float] = {}
    for model, datasets in summary["models"].items():
        for dataset, metrics in datasets.items():
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    flat_metrics[f"eval/{model}/{dataset}/{key}"] = value
    for dataset, metrics in summary["delta_sft_minus_base"].items():
        for key, value in metrics.items():
            flat_metrics[f"eval/delta_sft_minus_base/{dataset}/{key}"] = value
    run.log(flat_metrics)
    url = run.url
    run.finish()
    return url


def run_aggregate(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_by_model: dict[str, list[dict[str, Any]]] = {"base": [], "sft": []}
    fingerprints: dict[str, set[str]] = {"base": set(), "sft": set()}
    for path in sorted(args.output_dir.glob("*.jsonl")):
        with path.open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                model_label = str(record["config"]["model_label"])
                if model_label not in records_by_model:
                    continue
                records_by_model[model_label].append(record)
                fingerprints[model_label].add(record["fingerprint"])

    expected = len(load_problems(args.data_root))
    for model, records in records_by_model.items():
        unique_keys = {(r["dataset"], r["problem_id"]) for r in records}
        if len(unique_keys) != len(records):
            raise RuntimeError(f"Duplicate records detected for {model}: records={len(records)}, unique={len(unique_keys)}")
        if len(fingerprints[model]) != 1 and records:
            raise RuntimeError(f"Multiple evaluation configurations found for {model}: {fingerprints[model]}")
        if not args.allow_partial and len(records) != expected:
            raise RuntimeError(f"Incomplete {model} evaluation: expected {expected}, found {len(records)}")

    summary: dict[str, Any] = {"models": {}, "delta_sft_minus_base": {}}
    for model, records in records_by_model.items():
        summary["models"][model] = {}
        for dataset in ("aime2024", "aime2025", "gpqa_diamond"):
            summary["models"][model][dataset] = summarize_records(
                [record for record in records if record["dataset"] == dataset]
            )
        summary["models"][model]["all"] = summarize_records(records)

    first_record = next((records[0] for records in records_by_model.values() if records), None)
    summary["config"] = dict(first_record["config"]) if first_record else {}
    summary["config"].pop("model", None)
    summary["config"].pop("model_label", None)
    for dataset in ("aime2024", "aime2025", "gpqa_diamond", "all"):
        summary["delta_sft_minus_base"][dataset] = {
            key: summary["models"]["sft"][dataset][key] - summary["models"]["base"][dataset][key]
            for key in ("sample_accuracy", "majority_at_n", "pass_at_n")
        }

    summary_path = args.output_dir / "summary.json"
    markdown_path = args.output_dir / "RESULTS.md"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    write_markdown(summary, markdown_path)
    print(markdown_path.read_text(), flush=True)
    if args.wandb:
        url = upload_wandb(summary, args)
        summary["wandb_url"] = url
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        print(f"W&B: {url}", flush=True)


def main() -> None:
    args = parse_args()
    if args.aggregate:
        run_aggregate(args)
    else:
        run_worker(args)


if __name__ == "__main__":
    main()
