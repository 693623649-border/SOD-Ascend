# SOD-Ascend

基于 verl 与 vLLM-Ascend，在单机 8 卡昇腾 A3 上复现
*SOD: Step-wise On-policy Distillation for Small Language Model Agents* 的训练与评估流程。

[![Branch](https://img.shields.io/badge/branch-sod--ascend-blue)](https://github.com/693623649-border/SOD-Ascend/tree/sod-ascend)
[![Hardware](https://img.shields.io/badge/hardware-Ascend%20A3-red)](https://www.hiascend.com/)
[![Framework](https://img.shields.io/badge/framework-verl-green)](https://github.com/verl-project/verl)
[![Rollout](https://img.shields.io/badge/rollout-vLLM--Ascend-orange)](https://github.com/vllm-project/vllm-ascend)

本分支围绕 Qwen3-1.7B student 和 SOD-GRPO_teacher-4B 构建两阶段训练：先通过
Open-AgentRL-SFT-3K 完成 agentic cold-start SFT，再让 student 在 Open-AgentRL-30K 上生成
on-policy 多轮工具轨迹，结合 GRPO outcome reward 与 frozen teacher 的 step-wise OPD 信号更新
student。

> 当前状态：正式 cold-start SFT 已完成，8 卡 SOD smoke 已完成；正式 SOD 长训需要先提供可用、
> 隔离且至少支持 32 路并发的 SandboxFusion `/run_code` 服务。没有 sandbox 的 smoke 仅用于验证
> 架构，不能作为论文等价训练结果。

详细的 agentic 任务设计、teacher–student 时序、loss 推导、昇腾修改和实测指标见
[SOD 昇腾实验配置、流程与适配总结](docs/SOD_ASCEND_EXPERIMENT_SUMMARY.md)。

## 方法与实验流程

```text
Qwen3-1.7B
    │
    │  Stage 1: Open-AgentRL-SFT-3K
    │           8 NPU FSDP2 + Ulysses SP=2
    ▼
cold-start SFT student
    │
    │  Stage 2: Open-AgentRL-30K multi-turn rollout
    │           ├─ student 调用 Python code_interpreter
    │           ├─ SandboxFusion 返回 tool observation
    │           ├─ verifier 计算 math/science/code outcome reward
    │           └─ frozen 4B teacher 计算 sampled-token log-prob
    ▼
GRPO task loss + step-wise SOD loss
    │
    ▼
更新 Qwen3-1.7B student ──► 同步到 3 个 vLLM-Ascend rollout replica
    │
    └─► AIME 2024 / AIME 2025 / GPQA Diamond evaluation + W&B
```

Agentic rollout 统一使用 Hermes function calling 和一个无状态 Python 工具：

| 任务 | Agent 行为 | 结果校验 |
|---|---|---|
| Math / AIME | 自然语言推理，按需调用 Python 计算或验证 | 严格匹配 `\boxed{数值}` |
| Science / GPQA | 推理选项，按需调用工具辅助计算 | 严格匹配 `\boxed{选项字母}` |
| Code / LiveCodeBench | 在 sandbox 中调试候选程序 | SandboxFusion 执行测试用例 |

assistant 生成的 reasoning、tool call 和最终答案使用 `response_mask=1`；工具 observation 与
padding 使用 `response_mask=0`。每个连续的 assistant-token 区间构成一个 SOD step，因此工具
输出会改变后续 teacher conditioning，但不会直接进入蒸馏 loss。

对第 `k` 个 assistant step，当前实现使用 sampled reverse-KL `k1`：

```text
g_t = log pi_old(y_t | h_t) - log pi_teacher(y_t | h_t)
d_k = mean_{t in step k} |g_t|
w_1 = 1
w_k = min((d_1 + epsilon) / (d_k + epsilon), 1 + delta)

L_actor = L_GRPO_task + 1.0 * L_SOD
```

teacher 不生成替代轨迹，也不选择工具；它只对 student 实际访问的状态和 sampled token 打分。
`w_k` 在后续 step divergence 增大时降低 teacher signal，从而缓解错误工具调用导致的轨迹分布
漂移。

## 昇腾硬件与软件栈

本分支在以下单机环境完成验证：

| 项目 | 配置 |
|---|---|
| CPU 架构 | AArch64 |
| NPU | 8 个 Ascend910 逻辑设备，项目中按 Ascend A3 使用 |
| 单逻辑设备 HBM | 64 GiB |
| CANN | 9.0.0 |
| PyTorch / torch-npu | 2.9.0 / 2.9.0.post2 |
| Triton Ascend | 3.2.1 |
| vLLM / vLLM-Ascend | 0.18.0 / `releases/v0.18.0` |
| Transformers | 5.3.0 |

`npu-smi` 在本机显示 physical ID 8–15，但 CANN runtime 逻辑 ID 是 0–7。训练脚本必须使用
逻辑 ID：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ASCEND_VISIBLE_DEVICES=$ASCEND_RT_VISIBLE_DEVICES
```

### 8 卡资源拓扑

```text
Cold-start SFT
  NPU 0–7: FSDP2，DP 4 × Ulysses SP 2

SOD
  NPU 0–5: student actor + rollout
             actor:   DP 3 × Ulysses SP 2
             rollout: 3 replicas × vLLM TP 2
  NPU 6–7: frozen teacher
             teacher: 1 replica × vLLM TP 2
```

student 的 6 张卡在 actor 更新和 rollout 阶段复用，不为 rollout 固定保留空闲卡。1.7B student
采用 TP=2 而非 TP=6，使 6 张卡形成 3 个并行 vLLM server；4B teacher 单独使用两卡 TP=2，
避免和 actor 抢占 HBM。

### 针对昇腾完成的主要适配

- 使用 `trainer.device=npu`、torch-npu 和 HCCL，修复 A3 runtime ID、board ID 与 physical ID
  不一致时的设备识别。
- 固定 torch 2.9、torch-npu 2.9 与 vLLM/vLLM-Ascend 0.18 版本组合；通用 vLLM 使用
  `VLLM_TARGET_DEVICE=empty` 构建，NPU kernel 由 vLLM-Ascend 提供。
- 使用 `SOC_VERSION=ascend910_9362` 和 `COMPILE_CUSTOM_KERNELS=1` 构建 Ascend 自定义算子，
  禁用 build isolation，防止安装过程替换已匹配的 torch/torch-npu。
- SOD step 边界、divergence 和 weight 均使用设备端 tensor 运算，避免逐 token `.item()`
  引起 NPU/host 同步。
- 设置独立 HCCL host/NPU socket 端口与 1500 秒连接超时，并禁止 Ray 重写已规划的逻辑 NPU
  可见性。
- 开启 remove-padding、dynamic batch、gradient checkpointing；关闭 CPU offload，减少
  host/device 搬运。
- 当前稳定基线使用 vLLM V1 async + eager mode；暂时关闭 torch compile、chunked prefill、
  prefix caching 和 NZ layout，待正式长训稳定后再逐项 A/B。
- 加入模型 safetensors shard 完整性检查、8 卡 HCCL 检查和正式训练 SandboxFusion 硬门禁。

## 安装

前置条件：管理员已安装匹配的 Ascend driver、CANN 9.0.0 与 ATB，以下环境脚本可用：

```text
/usr/local/Ascend/ascend-toolkit/set_env.sh
/usr/local/Ascend/nnal/atb/set_env.sh
```

克隆当前分支并安装：

```bash
git clone --branch sod-ascend \
  https://github.com/693623649-border/SOD-Ascend.git
cd SOD-Ascend

bash scripts/install_sod_ascend.sh
source .venv/bin/activate
```

安装脚本会构建匹配版本的 vLLM 和 vLLM-Ascend，默认把源码依赖放在 `external/`。不要将
vLLM-Ascend 构建目录改为隐藏目录；CANN AscendC packer 的递归搜索可能跳过隐藏路径。

验证软件栈、8 卡状态与 HCCL：

```bash
bash scripts/check_sod_ascend_env.sh

torchrun --standalone --nnodes=1 --nproc_per_node=8 \
  scripts/check_npu_allreduce.py

pytest -q \
  tests/trainer/distillation/test_sod_stepwise_on_cpu.py \
  tests/examples/sod
```

## 模型与数据

脚本的本机默认路径如下，均可通过环境变量覆盖：

| 角色 | 默认路径或变量 |
|---|---|
| Qwen3-1.7B base | `MODEL_PATH=/home/wxq/project/model/Qwen3-1.7B` |
| 4B teacher | `TEACHER_MODEL=/home/wxq/project/model/SOD-GRPO_teacher-4B` |
| SFT 数据 | `TRAIN_DATA=/home/wxq/project/data/SOD/Open-AgentRL-SFT-3K/full_sft_3k_shuffled_v4.parquet` |
| SOD 数据 | `TRAIN_FILES=['/home/wxq/project/data/SOD/Open-AgentRL-30K/Open-AgentRL-30K.parquet']` |
| Eval 数据 | `/home/wxq/project/data/SOD/Open-AgentRL-Eval/` |

数据规模：

| 数据集 | 样本数 | 用途 |
|---|---:|---|
| Open-AgentRL-SFT-3K | 3,000 | agentic cold-start SFT |
| Open-AgentRL-30K | 30,128 | SOD rollout/train |
| AIME 2024 | 30 | 数学评估 |
| AIME 2025 | 30 | 数学评估 |
| GPQA Diamond | 198 | 科学评估 |

student 和 teacher 必须共享相同的 Qwen3 tokenizer/token ID 映射。正式 SOD 应使用 cold-start
SFT 输出的 `global_step_*/huggingface`，不能直接使用 base checkpoint。

检查模型 shard 是否完整：

```bash
python3 scripts/check_hf_model.py /path/to/student
python3 scripts/check_hf_model.py /path/to/teacher
```

## Stage 1：Cold-start SFT

正式默认配置：

| 参数 | 值 |
|---|---:|
| NPU | 8 |
| engine | FSDP2 + Ulysses SP=2 |
| max sequence / token per NPU | 32768 / 32768 |
| global batch / micro batch | 32 / 2 |
| learning rate | `2e-5` |
| epochs | 5 |
| scheduler | cosine，warmup ratio 0.03 |
| checkpoint | 每 50 steps，最多保留最近 2 个 |

先运行单步 smoke：

```bash
SFT_SMOKE=1 \
EXPERIMENT_NAME=qwen3_1p7b_sft_smoke_a3 \
bash examples/SOD/run_sft_ascend.sh
```

正式 SFT：

```bash
MODEL_PATH=/home/wxq/project/model/Qwen3-1.7B \
WANDB_MODE=online \
EXPERIMENT_NAME=qwen3_1p7b_cold_start_sft_a3 \
bash examples/SOD/run_sft_ascend.sh
```

输出默认位于：

```text
checkpoints/sod_ascend/qwen3_1p7b_sft/global_step_N/huggingface
```

## Stage 2：SOD Agentic 训练

正式默认配置：

| 参数 | 值 |
|---|---:|
| student / teacher NPU | 6 / 2 |
| rollout / teacher TP | 2 / 2 |
| student rollout replicas | 3 |
| train / PPO mini-batch | 18 / 18 prompts |
| rollout `n` | 16 / prompt |
| max prompt / response | 2560 / 20480 tokens |
| max turns | user 16 + assistant 16 |
| agent workers / vLLM max sequences | 32 / 256 |
| actor learning rate | `1e-6` |
| student / teacher HBM fraction | 0.78 / 0.82 |
| distillation | sampled `k1`，step-wise，coefficient 1.0 |
| step weight | `epsilon=1e-6`，`delta=0.2` |

### SandboxFusion 前置条件

正式 SOD 会执行模型生成的 Python 代码，必须把 SandboxFusion 部署在独立、隔离的 CPU 节点
或宿主机，不能用训练进程的普通 subprocess 代替。训练容器只需要一个可访问的：

```text
http://<sandbox-private-ip>:8080/run_code
```

要求：

- 至少支持 32 路并发；
- 仅允许训练节点访问，不暴露公网；
- 不挂载模型、数据、W&B credential 或 Docker socket；
- 使用 isolation 模式执行不可信代码，并限制网络、CPU、内存和进程数；
- 本机为 AArch64，而官方 `server-20250609` 镜像为 amd64，优先部署在独立 x86_64 CPU 节点。

从训练环境执行门禁：

```bash
NO_PROXY=127.0.0.1,localhost,<sandbox-private-ip> \
SOD_SANDBOX_URL=http://<sandbox-private-ip>:8080/run_code \
CHECK_SANDBOX=1 \
bash scripts/check_sod_ascend_env.sh
```

### SOD smoke

下面的 smoke 只检查 6+2 卡、teacher log-prob、step-wise loss 和权重同步链路。没有 sandbox
时可跳过门禁，但产生 `SandboxError` 的轨迹不能用于质量结论：

```bash
SOD_SMOKE=1 \
REQUIRE_SANDBOX_SMOKE=0 \
SOD_EXCLUDE_CODE=1 \
STUDENT_MODEL=/path/to/global_step_N/huggingface \
TEACHER_MODEL=/home/wxq/project/model/SOD-GRPO_teacher-4B \
bash examples/SOD/run_sod_ascend.sh
```

### 正式 SOD

```bash
NO_PROXY=127.0.0.1,localhost,<sandbox-private-ip> \
SOD_SANDBOX_URL=http://<sandbox-private-ip>:8080/run_code \
REQUIRE_SANDBOX=1 \
STUDENT_MODEL=/path/to/global_step_N/huggingface \
TEACHER_MODEL=/home/wxq/project/model/SOD-GRPO_teacher-4B \
WANDB_MODE=online \
EXPERIMENT_NAME=qwen3_1p7b_sod_a3_full \
bash examples/SOD/run_sod_ascend.sh
```

也可以串联两阶段：

```bash
PIPELINE_SMOKE=1 bash examples/SOD/run_pipeline_ascend.sh

# SandboxFusion 就绪后执行正式 pipeline
SOD_SANDBOX_URL=http://<sandbox-private-ip>:8080/run_code \
bash examples/SOD/run_pipeline_ascend.sh
```

只展开最终 Hydra 命令、不启动训练：

```bash
DRY_RUN=1 bash examples/SOD/run_sft_ascend.sh
DRY_RUN=1 bash examples/SOD/run_sod_ascend.sh
```

## Evaluation

提供 8 卡并行的 text-only checkpoint 对比：NPU 0–3 评估 Qwen3-1.7B base，NPU 4–7 评估
最终 SFT checkpoint，每个模型按 4 个 shard 并行，覆盖 AIME 2024、AIME 2025 和 GPQA
Diamond。

```bash
BASE_MODEL=/home/wxq/project/model/Qwen3-1.7B \
SFT_MODEL=/path/to/global_step_N/huggingface \
WANDB_EVAL=1 \
bash examples/SOD/run_eval_checkpoints_ascend.sh
```

默认使用 `n=8`、max output 8192、temperature 0.6、top-p 0.95、top-k 20。该脚本不启用
SandboxFusion，衡量的是 checkpoint 的 text-only reasoning 能力，不等价于完整 agentic TIR
评估。

## W&B、checkpoint 与当前结果

训练脚本默认同时写 console 与 W&B，project 为 `sod_ascend`。可以通过
`PROJECT_NAME`、`EXPERIMENT_NAME` 和 `WANDB_MODE` 覆盖。

| 实验 | 状态 | 结果 / W&B |
|---|---|---|
| SFT smoke | 完成 | [gmv2fh2r](https://wandb.ai/693623649-/sod_ascend/runs/gmv2fh2r) |
| 正式 SFT | 完成 | 5 epochs / 465 steps，final loss 0.12154；[a7zag7jn](https://wandb.ai/693623649-/sod_ascend/runs/a7zag7jn) |
| 早期 SOD smoke | 完成 | 6 student + 2 teacher；[ofwiugv4](https://wandb.ai/693623649-/sod_ascend/runs/ofwiugv4) |
| 最终 student + 4B teacher smoke | 完成 | 1 个真实更新 step；[2zi5jqhv](https://wandb.ai/693623649-/sod_ascend/runs/2zi5jqhv) |
| 正式 SOD 长训 | 待启动 | 等待隔离的 SandboxFusion 服务 |

正式 SFT 共训练 35.86M tokens，峰值 reserved HBM 58.95 GiB，常规 MFU 约 20%–26%，
AICore 瞬时峰值 89%。中间 step 50–450 checkpoint 已清理，仅保留最终
`global_step_465/huggingface`；正式 SOD 默认每 10 steps 保存和验证，并只保留最近 2 个 actor
checkpoint。

## 性能与故障排查

- rollout 慢时先检查 SandboxFusion latency、错误率和并发；外部工具不足 32 路会直接让
  vLLM replica 等待。
- 监控 response length：大量轨迹达到上限时，单纯增加 `max_num_seqs` 不会解决长尾生成。
- 重点观察 `sod_divergence`、`sod_weight_min/max`、task reward、task/SOD clip fraction、
  rollout/actor log-prob correlation 和 8 卡 HBM/AICore。
- 发生 OOM 时依次降低 `MAX_RESPONSE_LENGTH`、`ROLLOUT_N`/`TRAIN_BATCH_SIZE`、vLLM HBM
  fraction，最后再降低 `MAX_NUM_SEQS`。
- `train_batch_size` 与 `ppo_mini_batch_size` 需要保持可被 student actor DP=3 整除。
- 内网 SandboxFusion 地址必须加入 `NO_PROXY` 和 `no_proxy`，避免请求进入机器级 HTTP 代理。

## 主要文件

| 文件 | 作用 |
|---|---|
| [`docs/SOD_ASCEND_EXPERIMENT_SUMMARY.md`](docs/SOD_ASCEND_EXPERIMENT_SUMMARY.md) | 完整实验配置、算法和适配报告 |
| [`examples/SOD/run_pipeline_ascend.sh`](examples/SOD/run_pipeline_ascend.sh) | SFT → SOD 串联入口 |
| [`examples/SOD/run_sft_ascend.sh`](examples/SOD/run_sft_ascend.sh) | 8 卡 cold-start SFT |
| [`examples/SOD/run_sod_ascend.sh`](examples/SOD/run_sod_ascend.sh) | 6+2 卡 SOD 训练 |
| [`examples/SOD/run_eval_checkpoints_ascend.sh`](examples/SOD/run_eval_checkpoints_ascend.sh) | 8 卡 base/SFT text-only 评估 |
| [`examples/SOD/sod_data.py`](examples/SOD/sod_data.py) | 数据标准化与 outcome reward |
| [`examples/SOD/sandbox_fusion_tool.py`](examples/SOD/sandbox_fusion_tool.py) | SandboxFusion Python tool |
| [`verl/trainer/distillation/losses.py`](verl/trainer/distillation/losses.py) | sampled OPD 与 step-wise SOD loss |
| [`verl/workers/config/distillation.py`](verl/workers/config/distillation.py) | 蒸馏配置与合法性检查 |
| [`scripts/install_sod_ascend.sh`](scripts/install_sod_ascend.sh) | 昇腾依赖安装与源码构建 |
| [`scripts/check_sod_ascend_env.sh`](scripts/check_sod_ascend_env.sh) | NPU、依赖和 sandbox 门禁 |

## 上游与致谢

本仓库基于 [verl](https://github.com/verl-project/verl) 开发，rollout 后端使用
[vLLM](https://github.com/vllm-project/vllm) 与
[vLLM-Ascend](https://github.com/vllm-project/vllm-ascend)，NPU 训练运行时使用
[Ascend PyTorch](https://github.com/Ascend/pytorch)。Sandbox 服务使用
[SandboxFusion](https://github.com/bytedance/SandboxFusion)。

如需了解 verl 的通用功能、其他算法和上游安装方式，请访问
[verl 官方文档](https://verl.readthedocs.io/)；本 README 只描述 `sod-ascend` 分支的实验路径。

verl/HybridFlow 的引用信息见上游仓库。使用本实验时，也请引用 SOD 论文及其原始实现。

本仓库沿用上游 [Apache License 2.0](LICENSE)。
