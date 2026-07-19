#!/usr/bin/env bash
# Compare base Qwen3-1.7B and the final SFT checkpoint on AIME/GPQA.

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO_ROOT"

set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
set -u

BASE_MODEL=${BASE_MODEL:-/home/wxq/project/model/Qwen3-1.7B}
SFT_MODEL=${SFT_MODEL:-$REPO_ROOT/checkpoints/sod_ascend/qwen3_1p7b_sft/global_step_465/huggingface}
OUTPUT_DIR=${OUTPUT_DIR:-$REPO_ROOT/checkpoints/sod_ascend/eval/sft_vs_base_text_n8}
N=${N:-8}
MAX_TOKENS=${MAX_TOKENS:-8192}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-12288}
# TP=1 has KV capacity for roughly 33 worst-case 12K sequences. Submit 64
# sequences (8 prompts x 8 samples) so the scheduler always has replacements
# when shorter generations finish, instead of draining into a low-utilization
# batch tail.
BATCH_SIZE=${BATCH_SIZE:-8}
TEMPERATURE=${TEMPERATURE:-0.6}
TOP_P=${TOP_P:-0.95}
TOP_K=${TOP_K:-20}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.78}
LIMIT=${LIMIT:-0}
WANDB_EVAL=${WANDB_EVAL:-1}

export SOC_VERSION=${SOC_VERSION:-ascend910_9362}
export VLLM_USE_V1=${VLLM_USE_V1:-1}
export VLLM_ASCEND_ENABLE_NZ=${VLLM_ASCEND_ENABLE_NZ:-0}
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1

python3 scripts/check_hf_model.py "$BASE_MODEL"
python3 scripts/check_hf_model.py "$SFT_MODEL"
mkdir -p "$OUTPUT_DIR/logs"

COMMON_ARGS=(
    --output-dir "$OUTPUT_DIR"
    --num-shards 4
    --tensor-parallel-size 1
    --batch-size "$BATCH_SIZE"
    --n "$N"
    --max-tokens "$MAX_TOKENS"
    --max-model-len "$MAX_MODEL_LEN"
    --temperature "$TEMPERATURE"
    --top-p "$TOP_P"
    --top-k "$TOP_K"
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
    --limit "$LIMIT"
)

pids=()
launch_worker() {
    local devices=$1
    local model=$2
    local label=$3
    local shard=$4
    # Give every evaluator and its vLLM EngineCore child a dedicated process
    # group.  Killing only the Python parent can otherwise leave an orphaned
    # EngineCore consuming an NPU without being able to persist results.
    setsid env ASCEND_RT_VISIBLE_DEVICES="$devices" ASCEND_VISIBLE_DEVICES="$devices" \
        python3 examples/SOD/eval_checkpoint_ascend.py \
        --model "$model" --model-label "$label" --shard-id "$shard" \
        "${COMMON_ARGS[@]}" \
        >"$OUTPUT_DIR/logs/$label-shard-$shard.log" 2>&1 &
    pids+=("$!")
}

terminate_workers() {
    trap - EXIT INT TERM
    local pid active=0
    for pid in "${pids[@]:-}"; do
        if kill -TERM -- "-$pid" 2>/dev/null; then
            active=1
        fi
    done
    if (( active != 0 )); then
        sleep 2
        for pid in "${pids[@]:-}"; do
            kill -KILL -- "-$pid" 2>/dev/null || true
        done
    fi
}
on_exit() {
    local status=$?
    terminate_workers
    exit "$status"
}
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

launch_worker 0 "$BASE_MODEL" base 0
launch_worker 1 "$BASE_MODEL" base 1
launch_worker 2 "$BASE_MODEL" base 2
launch_worker 3 "$BASE_MODEL" base 3
launch_worker 4 "$SFT_MODEL" sft 0
launch_worker 5 "$SFT_MODEL" sft 1
launch_worker 6 "$SFT_MODEL" sft 2
launch_worker 7 "$SFT_MODEL" sft 3

failure=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
        failure=1
    fi
done
if (( failure != 0 )); then
    echo "At least one evaluation worker failed. See $OUTPUT_DIR/logs." >&2
    exit 1
fi

AGGREGATE_ARGS=(--aggregate --output-dir "$OUTPUT_DIR")
if [[ "$LIMIT" != "0" ]]; then
    AGGREGATE_ARGS+=(--allow-partial)
fi
if [[ "$WANDB_EVAL" == "1" && "$LIMIT" == "0" ]]; then
    AGGREGATE_ARGS+=(--wandb)
fi
python3 examples/SOD/eval_checkpoint_ascend.py "${AGGREGATE_ARGS[@]}"
