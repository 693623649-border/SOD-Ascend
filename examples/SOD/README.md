# SOD on Ascend A3

本目录把论文 *SOD: Step-wise On-policy Distillation for Small Language Model Agents*
（本机论文文件为 `/home/wxq/project/SOD/2605.07725.pdf`）移植到当前版 verl 的原生
OPD 架构，并针对本机 8 个 runtime 逻辑 Ascend A3 NPU（每个 64 GiB HBM）提供可运行配置。
`npu-smi` 显示的物理 ID 为 8–15，但 CANN runtime 可见编号是 0–7，脚本使用后者。

## 实现映射

student 先生成包含工具调用与观察的多轮轨迹。`response_mask=1` 的连续区间被视为一个
assistant step，工具观察和 padding 的 mask 为 0，因此不参与蒸馏。对第 `k` 个 step：

```text
d_k = mean_{t in I_k} |log p_student_old(y_t) - log p_teacher(y_t)|
w_1 = 1
w_k = min((d_1 + epsilon) / (d_k + epsilon), 1 + delta)
```

最后把 `w_k * (log p_teacher - log p_student_old)` 作为 token-level OPD advantage，
与 GRPO task advantage 一起优化。比值使用论文连乘式的望远镜化等价形式。具体实现位于：

- `verl/trainer/distillation/losses.py`：全 tensor 的 step 边界、`d_k`、`w_k` 和 k1 OPD；
- `verl/workers/config/distillation.py`：SOD 配置和合法性检查；
- `tests/trainer/distillation/test_sod_stepwise_on_cpu.py`：论文附录 stable/error/recovery 模式测试；
- `sod_data.py`、`sandbox_fusion_tool.py`：Open-AgentRL 数据、结果奖励和多轮工具。

权重计算没有逐 token `.item()`，避免 Ascend host/device 同步。SOD 使用 rollout 时保存的
`old_log_probs`，因此一次 PPO 更新内的 step 权重保持固定，和论文及原始 SOD 仓库一致。

## 本机配置

依赖版本遵循仓库内 Ascend 官方安装指南：CANN 9.0.0、torch 2.9.0、
torch-npu 2.9.0.post2、vLLM/vLLM-Ascend 0.18.0、transformers 5.3.0。

```bash
cd /home/wxq/project/SOD-Ascend
UV_BIN=/home/wxq/.local/bin/uv PYTHON_BIN=/usr/bin/python3 \
  bash scripts/install_sod_ascend.sh
source .venv/bin/activate
bash scripts/check_sod_ascend_env.sh
```

本机默认资源分配如下：

| 阶段 | NPU 分配 | 并行设置 |
|---|---:|---|
| cold-start SFT | 8 | FSDP2 + Ulysses SP=2 |
| SOD actor/rollout | 6 | FSDP2 SP=2；vLLM TP=2，形成 3 个 rollout replica |
| SOD teacher | 2 | vLLM-Ascend TP=2 |

这使两个阶段都申请全部 8 张卡。SOD 没有 CPU offload；默认 rollout `n=16`，用更多并发
填满 3 个 student rollout replica。首次运行仍应先做 smoke，再按实际 HBM 和 token
吞吐调高 batch、`max_num_seqs` 或显存利用率。

### 本机实测

- 8 卡 HCCL all-reduce、torch-npu tensor 运算和 vLLM-Ascend 导入均已通过；
- SFT smoke 已完成 1 step 并产出可加载 HF checkpoint；
- SOD smoke 已用 `6 actor/rollout + 2 teacher` 完成 1 个训练 step，确认
  `sod_divergence`、`sod_weight`、`sod_steps` 和蒸馏梯度均进入训练；
- 最终 SFT student 与官方 `SOD-GRPO_teacher-4B` 的联合 smoke 已再次通过：stepwise
  divergence 0.48836、weight 0.99889、distillation loss 0.61359，8 张 NPU 均参与；
- 正式 SFT 使用 32K token 动态 batch 完成 5 epochs / 465 steps，共训练 35.86M tokens；
  最终 loss 为 0.12154，HF 输出位于 `global_step_465/huggingface`；
- 已清理 SFT 的 step 50--450 中间 checkpoint，目前仅保留 `global_step_465`；
- 实测峰值保留显存 58.95 GiB，部分物理卡总 HBM 接近 64 GiB；常规 step 的训练 MFU
  约 20%–26%，AICore 瞬时峰值 89%，因此该配置不再上调 token 预算。

对应 W&B run：

- [SFT smoke](https://wandb.ai/693623649-/sod_ascend/runs/gmv2fh2r)
- [SOD smoke](https://wandb.ai/693623649-/sod_ascend/runs/ofwiugv4)
- [最终 student + 官方 teacher smoke](https://wandb.ai/693623649-/sod_ascend/runs/2zi5jqhv)
- [正式 SFT](https://wandb.ai/693623649-/sod_ascend/runs/a7zag7jn)

## 数据与模型

默认路径：

```text
student base  /home/wxq/project/model/Qwen3-1.7B
teacher       /home/wxq/project/model/SOD-GRPO_teacher-4B
SFT data      /home/wxq/project/data/SOD/Open-AgentRL-SFT-3K/
RL data       /home/wxq/project/data/SOD/Open-AgentRL-30K/
eval data     /home/wxq/project/data/SOD/Open-AgentRL-Eval/
```

SOD 训练应使用 cold-start SFT 输出的 `global_step_*/huggingface` 作为 student，而不是直接
使用 base checkpoint。teacher 与 student 必须共享 Qwen3 tokenizer/vocab。

## 运行与 W&B

脚本默认 `WANDB_MODE=online`，并把 console 与训练指标同步到 `sod_ascend` project。
本机已经存在 W&B 登录信息时无需再次输入 key。为避免每个含 optimizer 的 SFT checkpoint
约占 30 GiB，脚本默认只保留最近两个 checkpoint；可用 `MAX_CKPTS_TO_KEEP` 覆盖。

先完成两阶段各一步的端到端检查：

```bash
cd /home/wxq/project/SOD-Ascend
source .venv/bin/activate
PIPELINE_SMOKE=1 bash examples/SOD/run_pipeline_ascend.sh
```

全量 cold-start SFT 后自动开始 SOD：

```bash
bash examples/SOD/run_pipeline_ascend.sh
```

也可以分阶段运行：

```bash
bash examples/SOD/run_sft_ascend.sh
STUDENT_MODEL=/absolute/path/to/global_step_N/huggingface \
  bash examples/SOD/run_sod_ascend.sh
```

只校验 Hydra 命令而不训练：

```bash
DRY_RUN=1 bash examples/SOD/run_sft_ascend.sh
DRY_RUN=1 bash examples/SOD/run_sod_ascend.sh
```

## SandboxFusion 与容量边界

论文的 TIR 轨迹需要 SandboxFusion。当前工具默认访问
`http://127.0.0.1:8080/run_code`；可用 `SOD_SANDBOX_URL` 覆盖。不要用普通 host
subprocess 代替 sandbox 执行模型生成代码。

正式 SOD 脚本会先实际提交一个 `6 * 7` 请求检查 sandbox，服务不可用时拒绝启动，避免
静默训练大量 `SandboxError` 轨迹。smoke 默认跳过该门禁；仅做架构诊断时也可显式设置
`REQUIRE_SANDBOX=0`，但这样的结果不属于论文等价实验。

如果训练任务本身运行在 Docker 容器中，应在宿主机或独立 CPU 服务器部署 SandboxFusion，
再把 `SOD_SANDBOX_URL` 指向训练容器可访问的地址。内网地址还应加入 `NO_PROXY`，例如：

```bash
NO_PROXY=127.0.0.1,localhost,172.17.0.1 \
SOD_SANDBOX_URL=http://172.17.0.1:8080/run_code \
  bash examples/SOD/run_sod_ascend.sh
```

服务不可用时可以用 `SOD_EXCLUDE_CODE=1` 暂时排除 code 数据完成数学/科学链路验证；
数学题中的工具调用仍会收到明确的 SandboxError，因此这只能验证训练架构，不能替代论文的
完整 TIR 实验。

论文使用 8×H20 96 GiB，且 response 上限 20480。当前 A3 单卡 64 GiB，所以正式脚本保留
论文长度上限，但 smoke 降至 1024。若发生 OOM，按以下顺序降低：

1. `MAX_RESPONSE_LENGTH`；
2. `ROLLOUT_N` 和 `TRAIN_BATCH_SIZE`（保持 batch 可被 actor DP=3 整除）；
3. `GPU_MEMORY_UTILIZATION` / `TEACHER_MEMORY_UTILIZATION`。
