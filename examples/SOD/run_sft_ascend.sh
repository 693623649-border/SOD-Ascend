#!/usr/bin/env bash
# Cold-start SFT for SOD on all eight logical Ascend A3 devices.

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO_ROOT"

set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
set -u

export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export ASCEND_VISIBLE_DEVICES=${ASCEND_VISIBLE_DEVICES:-$ASCEND_RT_VISIBLE_DEVICES}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-1500}
export HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-60000-60050}
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-61000-61050}
export SOC_VERSION=${SOC_VERSION:-ascend910_9362}
export WANDB_MODE=${WANDB_MODE:-online}
export PYTHONUNBUFFERED=1

MODEL_PATH=${MODEL_PATH:-/home/wxq/project/model/Qwen3-1.7B}
TRAIN_DATA=${TRAIN_DATA:-/home/wxq/project/data/SOD/Open-AgentRL-SFT-3K/full_sft_3k_shuffled_v4.parquet}
SAVE_PATH=${SAVE_PATH:-$REPO_ROOT/checkpoints/sod_ascend/qwen3_1p7b_sft}
PROJECT_NAME=${PROJECT_NAME:-sod_ascend}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3_1p7b_cold_start_sft_a3}

NPROC_PER_NODE=${NPROC_PER_NODE:-8}
SP_SIZE=${SP_SIZE:-2}
MAX_LENGTH=${MAX_LENGTH:-32768}
MAX_TOKEN_LEN_PER_GPU=${MAX_TOKEN_LEN_PER_GPU:-32768}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-32}
MICRO_BATCH_SIZE_PER_GPU=${MICRO_BATCH_SIZE_PER_GPU:-2}
LR=${LR:-2e-5}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-5}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-}
SAVE_FREQ=${SAVE_FREQ:-50}
MAX_CKPTS_TO_KEEP=${MAX_CKPTS_TO_KEEP:-2}
SFT_SMOKE=${SFT_SMOKE:-0}
DRY_RUN=${DRY_RUN:-0}

if [[ "$SFT_SMOKE" == "1" ]]; then
    MAX_LENGTH=${MAX_LENGTH_SMOKE:-4096}
    MAX_TOKEN_LEN_PER_GPU=${MAX_TOKEN_LEN_PER_GPU_SMOKE:-4096}
    TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE_SMOKE:-8}
    MICRO_BATCH_SIZE_PER_GPU=${MICRO_BATCH_SIZE_PER_GPU_SMOKE:-1}
    TOTAL_TRAINING_STEPS=1
    SAVE_FREQ=1
fi

if (( NPROC_PER_NODE % SP_SIZE != 0 )); then
    echo "SP_SIZE must divide NPROC_PER_NODE." >&2
    exit 2
fi

TRAINER_ARGS=(trainer.total_epochs=$TOTAL_EPOCHS)
if [[ -n "$TOTAL_TRAINING_STEPS" ]]; then
    TRAINER_ARGS+=(trainer.total_training_steps=$TOTAL_TRAINING_STEPS)
fi

COMMAND=(
    torchrun --standalone --nnodes=1 --nproc_per_node=$NPROC_PER_NODE
    -m verl.trainer.sft_trainer
    data.train_files="$TRAIN_DATA"
    data.val_files=null
    data.train_batch_size=$TRAIN_BATCH_SIZE
    data.micro_batch_size_per_gpu=$MICRO_BATCH_SIZE_PER_GPU
    data.max_token_len_per_gpu=$MAX_TOKEN_LEN_PER_GPU
    data.max_length=$MAX_LENGTH
    data.truncation=right
    data.messages_key=messages
    data.tools_key=tools
    data.ignore_input_ids_mismatch=True
    data.use_dynamic_bsz=True
    model.path="$MODEL_PATH"
    model.use_remove_padding=True
    model.enable_gradient_checkpointing=True
    engine=fsdp
    engine.strategy=fsdp2
    engine.ulysses_sequence_parallel_size=$SP_SIZE
    engine.use_torch_compile=False
    optim.lr=$LR
    optim.lr_warmup_steps_ratio=0.03
    optim.lr_scheduler_type=cosine
    checkpoint.save_contents='["model","optimizer","extra","hf_model"]'
    trainer.device=npu
    trainer.n_gpus_per_node=$NPROC_PER_NODE
    trainer.nnodes=1
    trainer.project_name=$PROJECT_NAME
    trainer.experiment_name=$EXPERIMENT_NAME
    trainer.logger='["console","wandb"]'
    trainer.default_local_dir="$SAVE_PATH"
    trainer.resume_mode=auto
    trainer.save_freq=$SAVE_FREQ
    trainer.max_ckpt_to_keep=$MAX_CKPTS_TO_KEEP
    trainer.test_freq=-1
    "${TRAINER_ARGS[@]}"
    "$@"
)

if [[ "$DRY_RUN" == "1" ]]; then
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
    exit 0
fi

python3 scripts/check_hf_model.py "$MODEL_PATH"
if [[ ! -f "$TRAIN_DATA" ]]; then
    echo "Training data does not exist: $TRAIN_DATA" >&2
    exit 2
fi

exec "${COMMAND[@]}"
