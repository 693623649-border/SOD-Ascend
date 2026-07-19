#!/usr/bin/env bash
# Sequential cold-start SFT -> SOD pipeline for the local 8-device A3 node.

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SFT_OUTPUT=${SFT_OUTPUT:-$REPO_ROOT/checkpoints/sod_ascend/qwen3_1p7b_sft}
PIPELINE_SMOKE=${PIPELINE_SMOKE:-0}

SFT_ENV=(
    MODEL_PATH=${MODEL_PATH:-/home/wxq/project/model/Qwen3-1.7B}
    SAVE_PATH=$SFT_OUTPUT
    PROJECT_NAME=${PROJECT_NAME:-sod_ascend}
    WANDB_MODE=${WANDB_MODE:-online}
)
if [[ "$PIPELINE_SMOKE" == "1" ]]; then
    SFT_ENV+=(SFT_SMOKE=1 EXPERIMENT_NAME=qwen3_1p7b_sft_smoke_a3)
fi

env "${SFT_ENV[@]}" bash "$REPO_ROOT/examples/SOD/run_sft_ascend.sh" "$@"

latest_checkpoint=$(find "$SFT_OUTPUT" -maxdepth 1 -type d -name 'global_step_*' -print | sort -V | tail -n 1)
student_hf_path=$latest_checkpoint/huggingface
if [[ -z "$latest_checkpoint" || ! -f "$student_hf_path/config.json" ]]; then
    echo "SFT did not produce a Hugging Face checkpoint under $SFT_OUTPUT." >&2
    exit 2
fi

SOD_ENV=(
    STUDENT_MODEL=$student_hf_path
    PROJECT_NAME=${PROJECT_NAME:-sod_ascend}
    WANDB_MODE=${WANDB_MODE:-online}
)
if [[ "$PIPELINE_SMOKE" == "1" ]]; then
    SOD_ENV+=(SOD_SMOKE=1 EXPERIMENT_NAME=qwen3_1p7b_sod_smoke_a3)
fi

env "${SOD_ENV[@]}" bash "$REPO_ROOT/examples/SOD/run_sod_ascend.sh"
