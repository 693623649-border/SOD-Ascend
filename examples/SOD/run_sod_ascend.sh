#!/usr/bin/env bash
# SOD on one 8-device Ascend A3 node: six devices for student/rollout and two for teacher.

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO_ROOT"

set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
set -u

# Local machine defaults. Override when device visibility differs.
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export ASCEND_VISIBLE_DEVICES=${ASCEND_VISIBLE_DEVICES:-$ASCEND_RT_VISIBLE_DEVICES}
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-1500}
export HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-60000-60050}
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-61000-61050}
export SOC_VERSION=${SOC_VERSION:-ascend910_9362}
export VLLM_USE_V1=${VLLM_USE_V1:-1}
export VLLM_ASCEND_ENABLE_NZ=${VLLM_ASCEND_ENABLE_NZ:-0}
export PYTHONUNBUFFERED=1

# Do not send loopback SandboxFusion traffic through the machine-wide HTTP
# proxy. Merge both spellings so a caller-provided private SandboxFusion host
# is honored by curl, urllib and requests alike.
SANDBOX_NO_PROXY="127.0.0.1,localhost"
if [[ -n "${NO_PROXY:-}" ]]; then
    SANDBOX_NO_PROXY+=",$NO_PROXY"
fi
if [[ -n "${no_proxy:-}" ]]; then
    SANDBOX_NO_PROXY+=",$no_proxy"
fi
export NO_PROXY="$SANDBOX_NO_PROXY"
export no_proxy="$SANDBOX_NO_PROXY"

STUDENT_MODEL=${STUDENT_MODEL:-/home/wxq/project/model/Qwen3-1.7B}
TEACHER_MODEL=${TEACHER_MODEL:-/home/wxq/project/model/SOD-GRPO_teacher-4B}
TRAIN_FILES=${TRAIN_FILES:-"['/home/wxq/project/data/SOD/Open-AgentRL-30K/Open-AgentRL-30K.parquet']"}
VAL_FILES=${VAL_FILES:-"['/home/wxq/project/data/SOD/Open-AgentRL-Eval/aime2024/aime_2024_problems.parquet','/home/wxq/project/data/SOD/Open-AgentRL-Eval/aime2025/aime_2025_problems.parquet','/home/wxq/project/data/SOD/Open-AgentRL-Eval/gpqa-diamond/gpqa_diamond.parquet']"}
SOD_SANDBOX_URL=${SOD_SANDBOX_URL:-http://127.0.0.1:8080/run_code}
export SOD_SANDBOX_URL
export WANDB_MODE=${WANDB_MODE:-online}

ACTOR_NPUS=${ACTOR_NPUS:-6}
TEACHER_NPUS=${TEACHER_NPUS:-2}
ROLLOUT_TP=${ROLLOUT_TP:-2}
TEACHER_TP=${TEACHER_TP:-2}
TRAIN_SP=${TRAIN_SP:-2}

MAX_TURNS=${MAX_TURNS:-16}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-2560}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-20480}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-18}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-18}
ROLLOUT_N=${ROLLOUT_N:-16}
VAL_N=${VAL_N:-8}
ACTOR_LR=${ACTOR_LR:-1e-6}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.78}
TEACHER_MEMORY_UTILIZATION=${TEACHER_MEMORY_UTILIZATION:-0.82}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-256}
STEPWISE_EPSILON=${STEPWISE_EPSILON:-1e-6}
STEPWISE_DELTA=${STEPWISE_DELTA:-0.2}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-}
SAVE_FREQ=${SAVE_FREQ:-10}
TEST_FREQ=${TEST_FREQ:-10}
MAX_CKPTS_TO_KEEP=${MAX_CKPTS_TO_KEEP:-2}
PROJECT_NAME=${PROJECT_NAME:-sod_ascend}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3_1p7b_sod_a3}
OUTPUT_DIR=${OUTPUT_DIR:-$REPO_ROOT/checkpoints/$PROJECT_NAME/$EXPERIMENT_NAME}
DRY_RUN=${DRY_RUN:-0}
SOD_SMOKE=${SOD_SMOKE:-0}
REQUIRE_SANDBOX=${REQUIRE_SANDBOX:-1}

if [[ "$SOD_SMOKE" == "1" ]]; then
    MAX_TURNS=${MAX_TURNS_SMOKE:-2}
    MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH_SMOKE:-512}
    MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH_SMOKE:-1024}
    TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE_SMOKE:-6}
    PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE_SMOKE:-6}
    ROLLOUT_N=${ROLLOUT_N_SMOKE:-2}
    VAL_N=${VAL_N_SMOKE:-1}
    TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-1}
    SAVE_FREQ=-1
    TEST_FREQ=-1
    TRAIN_MAX_SAMPLES=${TRAIN_MAX_SAMPLES_SMOKE:-128}
    VAL_MAX_SAMPLES=${VAL_MAX_SAMPLES_SMOKE:-32}
    REQUIRE_SANDBOX=${REQUIRE_SANDBOX_SMOKE:-0}
fi

if (( ACTOR_NPUS + TEACHER_NPUS != 8 )); then
    echo "ACTOR_NPUS + TEACHER_NPUS must equal the 8 visible NPUs." >&2
    exit 2
fi
if (( ACTOR_NPUS % ROLLOUT_TP != 0 )); then
    echo "ROLLOUT_TP must divide ACTOR_NPUS." >&2
    exit 2
fi
if (( ACTOR_NPUS % TRAIN_SP != 0 )); then
    echo "TRAIN_SP must divide ACTOR_NPUS." >&2
    exit 2
fi
if (( TEACHER_NPUS % TEACHER_TP != 0 )); then
    echo "TEACHER_TP must divide TEACHER_NPUS." >&2
    exit 2
fi

MAX_MODEL_LEN=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 1))
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$MAX_MODEL_LEN}

DATA_ARGS=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="$TRAIN_FILES"
    data.val_files="$VAL_FILES"
    data.train_batch_size=$TRAIN_BATCH_SIZE
    data.max_prompt_length=$MAX_PROMPT_LENGTH
    data.max_response_length=$MAX_RESPONSE_LENGTH
    data.filter_overlong_prompts=True
    data.truncation=error
    data.return_raw_chat=True
    data.custom_cls.path=examples/SOD/sod_data.py
    data.custom_cls.name=SODDataset
)
if [[ -n "${TRAIN_MAX_SAMPLES:-}" ]]; then
    DATA_ARGS+=(data.train_max_samples=$TRAIN_MAX_SAMPLES)
fi
if [[ -n "${VAL_MAX_SAMPLES:-}" ]]; then
    DATA_ARGS+=(data.val_max_samples=$VAL_MAX_SAMPLES)
fi

MODEL_ARGS=(
    actor_rollout_ref.model.path="$STUDENT_MODEL"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
)

ACTOR_ARGS=(
    actor_rollout_ref.actor.strategy=fsdp2
    actor_rollout_ref.actor.optim.lr=$ACTOR_LR
    actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$PPO_MAX_TOKEN_LEN_PER_GPU
    actor_rollout_ref.actor.loss_agg_mode=token-mean
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.fsdp_config.strategy=fsdp2
    actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=$TRAIN_SP
    actor_rollout_ref.actor.fsdp_config.offload_policy=False
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False
)

ROLLOUT_ARGS=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP
    actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_MEMORY_UTILIZATION
    actor_rollout_ref.rollout.max_model_len=$MAX_MODEL_LEN
    actor_rollout_ref.rollout.max_num_batched_tokens=$MAX_MODEL_LEN
    actor_rollout_ref.rollout.max_num_seqs=$MAX_NUM_SEQS
    actor_rollout_ref.rollout.enable_chunked_prefill=False
    actor_rollout_ref.rollout.enable_prefix_caching=False
    actor_rollout_ref.rollout.enforce_eager=True
    actor_rollout_ref.rollout.n=$ROLLOUT_N
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$PPO_MAX_TOKEN_LEN_PER_GPU
    actor_rollout_ref.rollout.multi_turn.enable=True
    actor_rollout_ref.rollout.multi_turn.max_user_turns=$MAX_TURNS
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=$MAX_TURNS
    actor_rollout_ref.rollout.multi_turn.function_tool_path=examples/SOD/sandbox_fusion_tool.py
    actor_rollout_ref.rollout.multi_turn.format=hermes
    actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode=disable
    actor_rollout_ref.rollout.multi_turn.max_tool_response_length=1024
    actor_rollout_ref.rollout.agent.num_workers=32
    actor_rollout_ref.rollout.val_kwargs.top_p=0.6
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
    actor_rollout_ref.rollout.val_kwargs.n=$VAL_N
)

SOD_ARGS=(
    distillation.enabled=True
    distillation.n_gpus_per_node=$TEACHER_NPUS
    distillation.nnodes=1
    distillation.teacher_models.teacher_model.model_path="$TEACHER_MODEL"
    distillation.teacher_models.teacher_model.inference.name=vllm
    distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=$TEACHER_TP
    distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=$TEACHER_MEMORY_UTILIZATION
    distillation.teacher_models.teacher_model.inference.max_model_len=$MAX_MODEL_LEN
    distillation.teacher_models.teacher_model.inference.max_num_batched_tokens=$MAX_MODEL_LEN
    distillation.teacher_models.teacher_model.inference.max_num_seqs=$MAX_NUM_SEQS
    distillation.teacher_models.teacher_model.inference.enable_chunked_prefill=False
    distillation.teacher_models.teacher_model.inference.enable_prefix_caching=False
    distillation.teacher_models.teacher_model.inference.enforce_eager=True
    distillation.distillation_loss.loss_mode=k1
    distillation.distillation_loss.use_task_rewards=True
    distillation.distillation_loss.distillation_loss_coef=1.0
    distillation.distillation_loss.use_policy_gradient=True
    distillation.distillation_loss.loss_max_clamp=null
    distillation.distillation_loss.log_prob_min_clamp=null
    distillation.distillation_loss.stepwise_enable=True
    distillation.distillation_loss.stepwise_epsilon=$STEPWISE_EPSILON
    distillation.distillation_loss.stepwise_delta=$STEPWISE_DELTA
)

REWARD_ARGS=(
    reward.custom_reward_function.path=examples/SOD/sod_data.py
    reward.custom_reward_function.name=compute_score
    reward.sandbox_fusion.url="$SOD_SANDBOX_URL"
)

TRAINER_ARGS=(
    trainer.device=npu
    trainer.use_v1=True
    trainer.logger='["console","wandb"]'
    trainer.project_name=$PROJECT_NAME
    trainer.experiment_name=$EXPERIMENT_NAME
    trainer.n_gpus_per_node=$ACTOR_NPUS
    trainer.nnodes=1
    trainer.val_before_train=False
    trainer.log_val_generations=8
    trainer.save_freq=$SAVE_FREQ
    trainer.test_freq=$TEST_FREQ
    trainer.max_actor_ckpt_to_keep=$MAX_CKPTS_TO_KEEP
    trainer.total_epochs=$TOTAL_EPOCHS
    trainer.default_local_dir="$OUTPUT_DIR"
)
if [[ -n "$TOTAL_TRAINING_STEPS" ]]; then
    TRAINER_ARGS+=(trainer.total_training_steps=$TOTAL_TRAINING_STEPS)
fi

COMMAND=(
    python3 -m verl.trainer.main_ppo
    "${DATA_ARGS[@]}"
    "${MODEL_ARGS[@]}"
    "${ACTOR_ARGS[@]}"
    "${ROLLOUT_ARGS[@]}"
    "${SOD_ARGS[@]}"
    "${REWARD_ARGS[@]}"
    "${TRAINER_ARGS[@]}"
    "$@"
)

if [[ "$DRY_RUN" == "1" ]]; then
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
    exit 0
fi

python3 scripts/check_hf_model.py "$STUDENT_MODEL"
python3 scripts/check_hf_model.py "$TEACHER_MODEL"
if [[ "$REQUIRE_SANDBOX" == "1" ]]; then
    CHECK_SANDBOX=1 SOD_SANDBOX_URL="$SOD_SANDBOX_URL" \
        bash scripts/check_sod_ascend_env.sh
fi

exec "${COMMAND[@]}"
