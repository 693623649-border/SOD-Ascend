# Copyright 2026 The SOD-Ascend Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Open-AgentRL dataset adapter and outcome reward for SOD."""

import json
import os
from typing import Any

import datasets

from verl.utils.dataset import RLHFDataset
from verl.utils.reward_score import math_dapo
from verl.utils.reward_score import sandbox_fusion as sandbox_reward

_TOOL_HINT = (
    "\n\nHint: The tool can provide precise calculations and help verify the result. "
    "First form a high-level solution strategy, then use the tool when useful."
)
_MATH_FORMAT = (
    "\n\nOnce the answer is final, do not call tools again. Return it as "
    "\\boxed{The final answer goes here}. Do not put units inside \\boxed{}."
)
_SCIENCE_FORMAT = (
    "\n\nOnce the answer is final, do not call tools again. Put only the final "
    "uppercase option letter inside \\boxed{}."
)
_CODE_FORMAT = (
    "\n\nAnalyze the problem first and use the tool to test the program when useful. "
    "After verification, do not call tools again. Submit only a Python program "
    "inside a ```python code block; it must read stdin and write stdout."
)
_NUMERIC_BOX_ONLY = (
    "\nDo not put units inside \\boxed{}. The content of \\boxed{} must be "
    "only the final numerical value, without units."
)


def _json_or_value(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _reward_ground_truth(value: Any) -> str:
    """Use one Arrow type across math, science, and structured code answers."""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _prompt_text(row: dict[str, Any]) -> str:
    prompt = row.get("prompt")
    if isinstance(prompt, list) and prompt:
        content = prompt[0].get("content", "") if isinstance(prompt[0], dict) else str(prompt[0])
    elif isinstance(prompt, str):
        content = prompt
    else:
        content = row.get("problem") or row.get("Problem") or row.get("question") or ""
    return str(content)


def normalize_open_agentrl_row(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize the paper's train/eval datasets to verl's multi-turn schema."""
    data_source = str(row.get("data_source") or row.get("source") or "math_dapo")
    source_lower = data_source.lower()
    problem = _prompt_text(row)

    # Open-AgentRL-30K already ships the complete TIR prompt for these two
    # sources.  Re-wrapping it duplicates the tool and answer instructions and
    # changes the paper's training distribution.
    if source_lower in {"math_dapo", "mega-science"}:
        content = problem + _NUMERIC_BOX_ONLY
        ability = row.get("ability") or "MATH"
    elif source_lower in {"aime2024", "aime2025"}:
        content = "Analyze and solve the following math problem step by step.\n\n" + problem + _TOOL_HINT + _MATH_FORMAT
        ability = "MATH"
    elif source_lower == "gpqa_diamond" or row.get("domain"):
        domain = str(row.get("domain") or row.get("ability") or "science")
        content = f"Analyze and solve the following {domain} problem step by step.\n\n" + problem
        content += _TOOL_HINT + _SCIENCE_FORMAT
        ability = domain
    elif source_lower == "livecodebench_v6":
        reward_data = _json_or_value(row.get("reward_model", {}))
        ground_truth = reward_data.get("ground_truth", {}) if isinstance(reward_data, dict) else {}
        ground_truth = _json_or_value(ground_truth)
        public_examples = ""
        if isinstance(ground_truth, dict):
            public_examples = (
                "\n\nPublic examples:\nInput: "
                + str(ground_truth.get("inputs", []))
                + "\nOutput: "
                + str(ground_truth.get("outputs", []))
            )
        content = problem + public_examples + _CODE_FORMAT
        ability = row.get("ability") or "CODE"
    elif "code" in source_lower or "livecodebench" in source_lower:
        # The remaining code rows already contain the problem-specific wrapper.
        content = problem + _CODE_FORMAT
        ability = row.get("ability") or "CODE"
    else:
        content = "Analyze and solve the following math problem step by step.\n\n" + problem
        content += _TOOL_HINT + _MATH_FORMAT + _NUMERIC_BOX_ONLY
        ability = row.get("ability") or "MATH"

    source_reward_model = _json_or_value(row.get("reward_model", {}))
    if not isinstance(source_reward_model, dict):
        source_reward_model = {"ground_truth": source_reward_model}
    if "ground_truth" not in source_reward_model:
        if source_lower == "aime2024":
            ground_truth = row.get("Answer", "")
        elif source_lower == "aime2025":
            ground_truth = row.get("answer", "")
        else:
            ground_truth = row.get("solution", row.get("answer", row.get("Answer", "")))
    else:
        ground_truth = source_reward_model["ground_truth"]
    reward_model = {
        "style": str(source_reward_model.get("style") or "rule"),
        "ground_truth": _reward_ground_truth(ground_truth),
    }

    extra_info = _json_or_value(row.get("extra_info", {}))
    if not isinstance(extra_info, dict):
        extra_info = {}

    return {
        "data_source": data_source,
        "prompt": [{"role": "user", "content": content}],
        "ability": ability,
        "reward_model": reward_model,
        "agent_name": "tool_agent",
        "extra_info": extra_info,
    }


class SODDataset(RLHFDataset):
    """Dataset loader for Open-AgentRL-30K and Open-AgentRL-Eval parquet files."""

    def _read_files_and_tokenize(self):
        dataframes = []
        for parquet_file in self.data_files:
            if parquet_file.endswith(".parquet"):
                dataframe = datasets.load_dataset("parquet", data_files=parquet_file)["train"]
            elif parquet_file.endswith((".json", ".jsonl")):
                dataframe = datasets.load_dataset("json", data_files=parquet_file)["train"]
            else:
                raise ValueError(f"Unsupported SOD dataset file: {parquet_file}")
            dataframe = dataframe.map(normalize_open_agentrl_row, remove_columns=dataframe.column_names)
            dataframes.append(dataframe)

        self.dataframe = datasets.concatenate_datasets(dataframes)
        if os.environ.get("SOD_EXCLUDE_CODE", "0") == "1":
            self.dataframe = self.dataframe.filter(
                lambda row: "code" not in str(row["data_source"]).lower()
                and "livecodebench" not in str(row["data_source"]).lower()
            )
        if self.max_samples > 0 and self.max_samples < len(self.dataframe):
            self.dataframe = self.dataframe.select(range(self.max_samples))
        self.dataframe = self.maybe_filter_out_long_prompts(self.dataframe)
        print(f"SOD dataset len: {len(self.dataframe)}")


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """Compute SOD's outcome reward for math, science, and code trajectories."""
    source_lower = str(data_source or "").lower()
    if "code" in source_lower or "livecodebench" in source_lower:
        sandbox_url = os.environ.get("SOD_SANDBOX_URL", "http://127.0.0.1:8080/run_code")
        pass_rate, _ = sandbox_reward.compute_score(
            sandbox_fusion_url=sandbox_url,
            concurrent_semaphore=None,
            memory_limit_mb=int(os.environ.get("SOD_SANDBOX_MEMORY_MB", "2048")),
            completion=solution_str,
            test_cases=_json_or_value(ground_truth),
            continuous=False,
            timeout=int(os.environ.get("SOD_SANDBOX_TIMEOUT", "60")),
        )
        correct = pass_rate >= 1.0
        result = {"score": 1.0 if correct else -1.0, "acc": correct, "pred": ""}
    else:
        result = math_dapo.compute_score(solution_str, ground_truth, strict_box_verify=True)

    turns = int((extra_info or {}).get("num_turns", 0) or 0)
    if result["score"] < 0:
        tool_bonus = max(turns - 2, 0) * 0.05
        result["score"] = min(-0.6, float(result["score"]) + tool_bonus)
    if result.get("pred") is None:
        result["pred"] = ""
    return result
