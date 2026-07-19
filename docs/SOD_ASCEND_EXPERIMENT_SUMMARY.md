# SOD 昇腾实验配置、流程与适配总结

更新时间：2026-07-19（UTC）

## 1. 文档范围与当前结论

本仓库以 `verl` 的原生 On-Policy Distillation（OPD）框架为底座，实现论文
*SOD: Step-wise On-policy Distillation for Small Language Model Agents*
（`/home/wxq/project/SOD/2605.07725.pdf`），并适配本机 8 个逻辑 Ascend A3 NPU。

当前实验状态如下：

| 环节 | 状态 | 产物或结论 |
|---|---|---|
| 昇腾软件栈与 8 卡通信 | 已验证 | torch-npu、HCCL、vLLM-Ascend 可用 |
| SOD 算法与数据单元测试 | 已验证 | 相关测试 29 个通过 |
| cold-start SFT smoke | 已完成 | 1 step，可加载 HF checkpoint |
| 正式 cold-start SFT | 已完成 | 5 epochs / 465 steps，最终 loss 0.12154 |
| 最终 student + 官方 4B teacher SOD smoke | 已完成 | 8 卡完成 1 个参数更新 step |
| 正式 SOD 长训 | 尚未启动 | 等待可用且隔离的 SandboxFusion `/run_code` 服务 |

因此，SOD 的模型链路、teacher log-prob、step-wise 权重、GRPO/OPD 联合更新、
vLLM-Ascend 权重同步和 W&B 上报均已在本机跑通。正式论文等价训练目前唯一的外部前置条件
是安全代码沙箱；不能把架构 smoke 等同于正式长训结果。

仓库基线信息：

```text
repository  /home/wxq/project/SOD-Ascend
upstream    https://github.com/verl-project/verl.git
branch      main
base commit e003163
verl        0.9.0.dev0
```

## 2. SOD 方法在本仓库中的实现

### 2.1 两阶段训练

实验由两个阶段组成：

1. 使用 Open-AgentRL-SFT-3K 对 Qwen3-1.7B 做 cold-start SFT，使 student 学会多轮
   tool-integrated reasoning（TIR）的基本格式。
2. 使用完成 SFT 的 student 生成 on-policy 多轮轨迹，由 SOD-GRPO_teacher-4B 对
   student 实际采样 token 计算 teacher log-prob，并把 step-wise OPD 信号和任务奖励结合
   更新 student。

整体数据流如下：

```text
Open-AgentRL-SFT-3K
        │
        ▼
Qwen3-1.7B ── cold-start SFT ──► global_step_465/huggingface
                                          │
                                          ▼
Open-AgentRL-30K ──► student 多轮 rollout ──► SandboxFusion 工具观察
                                          │
                       ┌──────────────────┴─────────────────┐
                       ▼                                    ▼
              规则任务奖励 / GRPO                  4B teacher log-prob
                       │                                    │
                       └──────────► step-wise SOD ◄─────────┘
                                          │
                                          ▼
                                FSDP2 student 参数更新
                                          │
                                          ▼
                                同步到 vLLM rollout 副本
```

### 2.2 Step-wise OPD

`response_mask=1` 的每段连续 assistant token 被视为一个 reasoning step；工具返回内容和
padding 的 mask 为 0，不参与蒸馏。对第 `k` 个 step 的 token 集合 `I_k`：

```text
d_k = mean_{t in I_k} |log p_student_old(y_t) - log p_teacher(y_t)|
w_1 = 1
w_k = min((d_1 + epsilon) / (d_k + epsilon), 1 + delta)
```

当前配置为 `epsilon=1e-6`、`delta=0.2`。后续使用 `w_k` 加权 sampled reverse-KL
（`k1`）OPD 信号，并与 GRPO task advantage 一起通过 policy-gradient 路径更新 student。
比值形式是论文相邻 step 连乘权重的望远镜化等价形式。

实现上的关键点：

- 使用生成轨迹时冻结的 `old_log_probs`，权重在一次 PPO 更新的各 mini-batch 中保持不变；
- 权重计算处于 `torch.no_grad()`，不会形成第二条梯度路径；
- step 聚合使用 `scatter_add_` 等设备端 tensor 操作；
- 工具观察和 padding 不影响 `d_k`，同时作为 step 边界；
- 输出 `sod_divergence`、`sod_weight`、`sod_weight_min/max` 和 `sod_steps` 指标。

核心代码：

- [`verl/trainer/distillation/losses.py`](../verl/trainer/distillation/losses.py)
- [`verl/workers/config/distillation.py`](../verl/workers/config/distillation.py)
- [`verl/trainer/config/distillation/distillation.yaml`](../verl/trainer/config/distillation/distillation.yaml)
- [`tests/trainer/distillation/test_sod_stepwise_on_cpu.py`](../tests/trainer/distillation/test_sod_stepwise_on_cpu.py)

## 3. 本机硬件与软件环境

### 3.1 硬件

| 项目 | 本机配置 |
|---|---|
| 架构 | AArch64 |
| CPU | 640 logical CPUs，8 NUMA nodes |
| 主机内存 | 2.0 TiB |
| NPU | 8 个 Ascend910 逻辑设备，项目中按 Ascend A3 使用 |
| 单逻辑设备 HBM | 64 GiB |
| runtime 逻辑 ID | 0–7 |
| `npu-smi` physical ID | 8–15 |
| board ID | 4–7，每个 board 两个计算 die |
| 产品标识 | `IT22HMDA_4_S` |

训练脚本必须使用 CANN runtime 的逻辑 ID `0–7`，不能直接把 `npu-smi` 展示的
physical ID `8–15` 写入 `ASCEND_RT_VISIBLE_DEVICES`。

### 3.2 实际软件版本

| 组件 | 版本或来源 |
|---|---|
| CANN | 9.0.0 |
| NPU software/driver | 25.5.0 |
| Python | 3.10.12 |
| PyTorch | 2.9.0 |
| torch-npu | 2.9.0.post2 |
| Triton Ascend | 3.2.1 |
| vLLM | 0.18.0 editable build，`VLLM_TARGET_DEVICE=empty` |
| vLLM-Ascend | `releases/v0.18.0` 源码及自定义算子；SCM 包版本显示为 dev build |
| transformers | 5.3.0 |
| Ray | 2.56.1 |
| W&B | 0.28.1 |

环境安装和检查入口：

```bash
cd /home/wxq/project/SOD-Ascend
bash scripts/install_sod_ascend.sh
source .venv/bin/activate
bash scripts/check_sod_ascend_env.sh
```

## 4. 模型与数据

### 4.1 模型

| 角色 | 路径 | 结构 |
|---|---|---|
| student base | `/home/wxq/project/model/Qwen3-1.7B` | Qwen3，28 层，hidden 2048，BF16 |
| cold-start student | `checkpoints/sod_ascend/qwen3_1p7b_sft/global_step_465/huggingface` | 正式 SFT 最终产物 |
| SOD teacher | `/home/wxq/project/model/SOD-GRPO_teacher-4B` | Qwen3，36 层，hidden 2560，BF16 |

student 和 teacher 的词表大小均为 151936，共享 Qwen3 tokenizer/vocab。正式 SOD 必须使用
cold-start SFT 输出作为 student，不能直接从 base 模型开始。

### 4.2 数据

| 数据集 | 路径 | 数量 | 用途 |
|---|---|---:|---|
| Open-AgentRL-SFT-3K | `data/SOD/Open-AgentRL-SFT-3K/full_sft_3k_shuffled_v4.parquet` | 3,000 | cold-start SFT |
| Open-AgentRL-30K | `data/SOD/Open-AgentRL-30K/Open-AgentRL-30K.parquet` | 30,128 | SOD rollout/train |
| AIME 2024 | `data/SOD/Open-AgentRL-Eval/aime2024/` | 30 | 数学验证 |
| AIME 2025 | `data/SOD/Open-AgentRL-Eval/aime2025/` | 30 | 数学验证 |
| GPQA Diamond | `data/SOD/Open-AgentRL-Eval/gpqa-diamond/` | 198 | 科学验证 |

Open-AgentRL-30K 按大类统计为：

| 类别 | 样本数 |
|---|---:|
| Math | 22,818 |
| Code | 4,310 |
| Science | 3,000 |

[`examples/SOD/sod_data.py`](../examples/SOD/sod_data.py) 负责把不同来源统一为 verl 的
multi-turn schema，并分别处理：

- math/science：严格 `\boxed{}` 结果校验；
- code：通过 SandboxFusion 执行测试用例，以全部通过作为正奖励；
- 失败轨迹：保留负奖励，并根据额外有效工具轮次提供小幅 shaping，奖励上限仍为 `-0.6`；
- eval：统一 AIME/GPQA 不同字段名与 Arrow 类型；
- smoke：可用 `SOD_EXCLUDE_CODE=1` 暂时过滤 code 样本，但不代表论文等价训练。

## 5. Cold-start SFT 配置

配置入口为 [`examples/SOD/run_sft_ascend.sh`](../examples/SOD/run_sft_ascend.sh)。

| 配置项 | 正式值 |
|---|---:|
| NPU 数量 | 8 |
| 训练引擎 | FSDP2 |
| Ulysses sequence parallel | 2 |
| 最大序列长度 | 32768 |
| 每卡动态 token 上限 | 32768 |
| global train batch | 32 |
| micro batch / NPU | 2 |
| optimizer learning rate | `2e-5` |
| warmup ratio | 0.03 |
| scheduler | cosine |
| epochs | 5 |
| 保存频率 | 每 50 steps |
| checkpoint 内容 | model、optimizer、extra、HF model |
| remove padding | 开启 |
| gradient checkpointing | 开启 |
| dynamic batch | 开启 |
| torch compile | 关闭 |
| 精度日志 | console + W&B |

SFT smoke 会把序列长度降至 4096、global batch 降至 8、micro batch 降至 1，只运行
1 step。

### 5.1 正式 SFT 实测结果

| 指标 | 结果 |
|---|---:|
| epochs / steps | 5 / 465 |
| 训练 token | 35.86M |
| 最终 loss | 0.12154 |
| 峰值 reserved HBM | 58.95 GiB |
| 常规训练 MFU | 约 20%–26% |
| AICore 瞬时峰值 | 89% |
| 最终 checkpoint | `global_step_465/huggingface` |

原 step 50–450 的 9 个中间 checkpoint 已按磁盘清理要求永久删除，释放约 262 GiB；
当前 SFT 目录约 30 GiB，仅保留 `global_step_465` 和 checkpoint tracker。

## 6. 正式 SOD 配置

配置入口为 [`examples/SOD/run_sod_ascend.sh`](../examples/SOD/run_sod_ascend.sh)。下表是正式
长训的默认计划值；它们已经通过 Hydra 配置检查，但 20K response 的完整长训仍需在
SandboxFusion 就绪后验证吞吐和 OOM 边界。

### 6.1 资源与并行

| 组件 | NPU | 配置 |
|---|---:|---|
| student actor + rollout | 6 | FSDP2 SP=2；vLLM TP=2，3 个 rollout replicas |
| teacher | 2 | vLLM-Ascend TP=2，1 个 teacher replica |
| 合计 | 8 | 单机全卡参与，无 CPU offload |

关键运行设置：

- actor 使用 FSDP2、Ulysses SP=2、dynamic batch、remove padding 和 gradient checkpointing；
- actor `torch.compile=False`，FSDP offload 关闭；
- rollout/teacher 均使用 vLLM-Ascend V1、async rollout、TP=2、eager mode；
- chunked prefill 和 prefix caching 暂时关闭，以当前昇腾版本的稳定性为先；
- student rollout 显存利用率 0.78，teacher 显存利用率 0.82；
- `max_num_seqs=256`，multi-turn agent worker 数为 32。

### 6.2 数据、rollout 与优化

| 配置项 | 正式值 |
|---|---:|
| advantage estimator | GRPO |
| task reward | 开启 |
| reward KL | 关闭 |
| actor KL loss | 关闭 |
| train batch | 18 prompts |
| PPO mini-batch | 18 |
| rollout samples `n` | 16 / prompt |
| validation samples `n` | 8 / prompt |
| max prompt length | 2560 |
| max response length | 20480 |
| vLLM max model length | 23041 |
| max user/assistant turns | 各 16 |
| max tool response | 1024 tokens |
| actor learning rate | `1e-6` |
| total epochs | 1 |
| checkpoint / validation frequency | 每 10 steps |
| 保留 actor checkpoint | 最近 2 个 |

validation 显式设置 `temperature=1.0`、`top_p=0.6`、`do_sample=True`。multi-turn 工具调用
采用 Hermes 格式。

### 6.3 蒸馏损失

| 配置项 | 值 |
|---|---:|
| loss mode | sampled reverse-KL `k1` |
| policy-gradient OPD | 开启 |
| task reward | 开启 |
| distillation coefficient | 1.0 |
| step-wise weighting | 开启 |
| epsilon | `1e-6` |
| delta | 0.2 |
| loss/log-prob clamp | 关闭（`null`） |
| actor loss aggregation | token mean |

### 6.4 SOD smoke 覆盖值

| 配置项 | Smoke 值 |
|---|---:|
| max turns | 2 |
| max prompt / response | 512 / 1024 |
| train / PPO mini-batch | 6 / 6 |
| rollout `n` / validation `n` | 2 / 1 |
| train / validation max samples | 128 / 32 |
| training steps | 1 |
| save / test | 关闭 |

最终 student + 官方 teacher smoke 额外设置了 `SOD_EXCLUDE_CODE=1`，并在没有可用
SandboxFusion 时完成架构验证。部分数学轨迹仍主动调用工具并得到明确 `SandboxError`，因此该
run 只能证明 SOD 训练链路可行，不能作为完整 TIR 质量结论。

### 6.5 提高 8 卡利用率的 Infra 配置

这里的“GPU 利用率”在本机具体指 Ascend NPU 的 HBM 占用、AICore 利用率和各训练阶段的
设备活跃程度。Agentic RL 会在 rollout、工具等待、teacher 打分和 actor 更新之间切换，无法
像纯 SFT 一样保证 8 卡始终同时执行同一种计算；当前 infra 的目标是减少空卡、通信等待、
padding 计算和频繁 host/device 搬运。

#### 资源池与并行拓扑

```text
SFT:
  8 NPU = DP 4 × Ulysses SP 2

SOD:
  NPU 0–5  student actor/rollout
             ├─ actor:   DP 3 × Ulysses SP 2
             └─ rollout: 3 replicas × vLLM TP 2
  NPU 6–7  teacher:      1 replica × vLLM TP 2
```

- SFT 通过 `torchrun --nproc_per_node=8` 启动 8 个 rank，FSDP2 和 SP=2 让全部设备参加
  forward/backward/all-reduce；global batch 32 和 micro batch 2 与 DP=4 匹配。
- SOD 不为 rollout 单独预留额外卡，而是让 6 张 student 卡承担 actor 训练和 vLLM rollout，
  在生成与更新阶段复用相同资源池，避免固定 rollout 卡在反向传播阶段长期闲置。
- student 选择 TP=2 而不是 TP=6：1.7B 模型在两卡可容纳，因此 6 卡可以形成 3 个独立
  rollout replica；相对单个 TP=6 实例，可以同时推进更多 agent trajectory。
- 4B teacher 单独占用 2 卡 TP=2，不与 actor 抢 HBM；teacher 只计算 student 已采样 token
  的 log-prob，不承担 rollout，从而把其算力集中在蒸馏打分。
- `ACTOR_NPUS + TEACHER_NPUS == 8`、TP/SP 整除关系在脚本启动时强制校验，防止 Ray 因
  错误拓扑只创建部分 worker。

#### Rollout 并发与流水线供给

- rollout 使用 vLLM V1 `mode=async`；3 个 TP=2 server 并行服务生成请求。
- `train_batch_size=18`、`rollout.n=16`，一个完整 batch 最多产生 `18 × 16 = 288` 条
  sampled trajectories，为 3 个 rollout replica 提供足够请求，减少短暂断粮。
- `max_num_seqs=256`、agent `num_workers=32`，使模型生成和 HTTP 工具调用可以并发推进；
  某些 trajectory 等待 SandboxFusion 时，其余 trajectory 仍可继续生成。
- `max_num_batched_tokens=23041` 与最大模型长度一致，避免 scheduler 接受超出当前 HBM
  预算的 batch；后续应依据真实平均长度再向上调度，而不是只提高 `max_num_seqs`。
- actor 权重更新完成后直接同步到 3 个 vLLM replica，避免重新启动 server 或重复加载完整
  checkpoint。

#### 减少 padding、搬运与通信气泡

- `use_remove_padding=True` 只对有效 token 做 attention/MLP 计算。
- `use_dynamic_bsz=True` 按 token 数而不是固定样本数组织 actor micro-batch；
  `ppo_max_token_len_per_gpu=23041` 用于限制每卡动态 token 负载，降低长短轨迹混合导致的
  straggler。
- SOD actor 的 DP=3，`train_batch_size=18` 和 `ppo_mini_batch_size=18` 均可被 DP 整除，
  避免最后一个 rank 获得不完整 batch。
- actor、rollout 和 teacher 模型均驻留 HBM，`offload_policy=False`，不在每一步把参数或
  optimizer state 往返搬到 CPU。
- gradient checkpointing 用更多 NPU 重计算换取 HBM 空间，使 64 GiB 设备仍能承载更长
  response 和更多并发请求。
- HCCL host/NPU socket 使用独立端口范围，并把连接超时提高到 1500 秒；Ray 启动多个
  vLLM/FSDP worker 时可减少端口冲突和初始化误超时。
- `RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1` 防止 Ray 二次重排逻辑 NPU ID，
  保持 6+2 placement 与 CANN runtime 映射一致。

#### 显存水位与稳定性取舍

| 组件 | vLLM HBM fraction | Smoke 观测总 HBM |
|---|---:|---:|
| student rollout | 0.78 | 每卡约 54–55 GiB |
| teacher | 0.82 | 每卡约 57.5 GiB |

- 预留约 10%–20% HBM 给 KV cache 之外的执行图、临时 tensor、权重同步和 CANN workspace，
  避免为了表面上的满显存导致周期性 OOM。
- 当前组合使用 eager mode，并关闭 torch compile、chunked prefill、prefix caching 和 NZ
  layout。这些设置不是理论吞吐最优，而是当前 CANN 9.0.0、torch-npu 2.9 和
  vLLM-Ascend 0.18 组合中经过验证的稳定基线；正式长训稳定后再逐项做 A/B 启用。
- SFT 实测常规 MFU 约 20%–26%、AICore 瞬时峰值 89%，峰值 reserved HBM 58.95 GiB；
  说明 32K SFT 已接近当前显存边界，不继续盲目增加 token budget。

需要注意：当前 verl 流程仍有阶段性气泡。student 生成时 teacher 可能等待完整轨迹，actor
反向传播时 teacher 也不会持续满载；“8 卡均分配并有工作”不等于“8 卡 AICore 始终 100%”。
进一步提高端到端利用率，需要在正式轨迹上评估 teacher scoring 与下一批 rollout 的流水重叠，
同时确保外部 SandboxFusion 至少有 32 路并发和足够 CPU，否则工具服务会成为新的供给瓶颈。

### 6.6 SOD Agentic 环境设置

本实验的 agentic environment 是 verl async multi-turn rollout 加一个隔离的 Python
`code_interpreter` function tool。它不是在训练进程内执行代码的 Gym 环境；环境状态通过
assistant/tool 消息序列保存在 trajectory 中。

#### Agent 与工具协议

| 设置 | 当前值 |
|---|---|
| agent 标识 | `tool_agent` |
| multi-turn | 开启 |
| tool-call 格式 | Hermes |
| function tool | `code_interpreter(code: string)` |
| tool 实现 | `examples/SOD/sandbox_fusion_tool.py` |
| 最大 user turns | 16 |
| 最大 assistant turns | 16 |
| agent workers | 32 |
| 最大 tool observation | 1024 tokens |
| Sandbox timeout | 默认 60 秒 |
| Sandbox memory | 默认 2048 MiB |
| Sandbox language | Python |

一次 agent loop 为：

```text
problem prompt
    │
    ▼
student assistant reasoning
    │
    ├─ 无工具调用 ──────────────────────────────► final answer
    │
    └─ Hermes function call: code_interpreter
                         │
                         ▼
              POST SandboxFusion /run_code
                         │
                         ▼
               stdout/stderr tool observation
                         │
                         └────────► 下一轮 assistant reasoning
```

工具层会去除模型输出中可选的 Markdown Python fence，再把源码、60 秒 compile/run timeout
和 2048 MiB 内存限制发给 SandboxFusion。返回给 agent 的 observation 由 compile stderr、
run stdout 和 run stderr 拼接；服务异常时返回显式 `SandboxError`，不会退化为训练主机上的
`subprocess` 执行。

#### 不同任务的 Prompt 环境

- `math_dapo`、`mega-science`：保留数据自带的完整 TIR prompt，只补充最终 boxed 数值格式，
  避免重复插入工具说明改变论文数据分布。
- AIME：要求先形成高层解题策略，在有帮助时调用工具，最终只输出 `\boxed{数值}`。
- GPQA/science：允许使用工具做精确计算或验证，最终 `\boxed{}` 内只放大写选项字母。
- Code：要求先分析、按需调用工具测试程序，最终只提交读取 stdin、写入 stdout 的 Python
  code block；LiveCodeBench 数据还会在 prompt 中加入 public input/output examples。
- 所有任务都要求最终答案确定后不再调用工具，避免在 terminal answer 后产生无意义 tool
  turns。

#### Environment Reward

| 任务类型 | Reward 计算 |
|---|---|
| Math / Science | `math_dapo.compute_score(..., strict_box_verify=True)` |
| Code | SandboxFusion 执行隐藏/结构化测试，`pass_rate >= 1.0` 才视为正确 |
| 正确 | `+1.0` |
| 错误 | 基础 `-1.0`，多于 2 个 turns 后每轮 `+0.05` shaping，最高仍不超过 `-0.6` |

这种 shaping 不会把错误答案变成正奖励；它只在失败轨迹之间保留少量“是否进行有效多轮工具
交互”的差异。GRPO task reward 保持开启，同时叠加 step-wise OPD 信号。

#### Agentic 轨迹与 SOD step 的关系

- student assistant 的连续生成 token 对应 `response_mask=1`，构成一个 reasoning step。
- tool call 后的 SandboxFusion observation 对应 `response_mask=0`，不计算 student/teacher
  divergence，并自然切断前后两个 assistant steps。
- teacher 不运行自己的 agent、不选择工具，也不生成替代答案；teacher 只在 student 实际
  trajectory 上计算 token log-prob。这保证蒸馏信号是严格 on-policy 的。
- terminal answer 同样属于最后一个 assistant step，并参与 task reward 与 OPD。

#### 安全和可复现门禁

- 正式训练默认 `REQUIRE_SANDBOX=1`，启动前必须成功执行 `print(6 * 7)`。
- `SOD_SANDBOX_URL` 是唯一代码执行入口；内部/宿主机地址通过合并后的
  `NO_PROXY`/`no_proxy` 绕过机器级 HTTP 代理。
- `SOD_EXCLUDE_CODE=1` 只允许用于无 sandbox 的诊断 smoke，不能用于论文等价正式训练。
- SandboxFusion 需要部署在训练容器之外，且不能挂载模型、数据、W&B credential 或 Docker
  socket。
- multi-turn tokenization sanity check 当前设为 `disable`，用于兼容 Open-AgentRL/Qwen3 的
  自定义 Hermes 轨迹；因此正式训练应额外监控无效 JSON tool call、截断 observation 和
  `SandboxError` 比例。

## 7. 正式 SOD 单步执行流程

一次训练 step 的具体流程如下：

1. 检查 student、teacher 的 `config.json`、safetensors index 和所有 shard 是否完整。
2. 正式模式向 `SOD_SANDBOX_URL` 提交 `print(6 * 7)`，sandbox 不可用则拒绝启动。
3. Ray 创建 6-NPU actor/rollout 资源池和 2-NPU teacher 资源池。
4. 3 个 student vLLM TP=2 replica 对一批 prompt 异步生成 `n=16` 条多轮轨迹。
5. 轨迹需要计算时调用 `code_interpreter`，Python 代码只发送给 SandboxFusion。
6. `compute_score` 对 math/science 做 boxed-answer 校验，对 code 执行测试用例。
7. student FSDP2 worker 计算 rollout token 的 `old_log_probs`。
8. teacher TP=2 对同一批 student token 计算 teacher log-prob，不从 teacher 重新采样轨迹。
9. 使用 `response_mask` 划分 assistant steps，计算每个 step 的 `d_k` 和 `w_k`。
10. 合并 GRPO task advantage 与加权 k1 OPD 信号，执行 student 反向传播和 optimizer step。
11. 把新 student 权重同步到 3 个 vLLM rollout replica。
12. 按频率执行验证、保存 checkpoint，并把指标写入 W&B `sod_ascend` project。

## 8. 为昇腾芯片完成的修改

### 8.1 依赖构建与版本锁定

- 固定 PyTorch 2.9.0 与 torch-npu 2.9.0.post2，避免通用 vLLM 构建依赖把 torch 替换为
  与当前 CANN 不匹配的版本。
- 从 vLLM 0.18.0 与 vLLM-Ascend `releases/v0.18.0` 源码安装；通用 vLLM 使用
  `VLLM_TARGET_DEVICE=empty`，NPU kernel 由 vLLM-Ascend 插件提供。
- 使用 `COMPILE_CUSTOM_KERNELS=1` 和 `SOC_VERSION=ascend910_9362` 编译昇腾自定义算子。
- 禁用 build isolation，显式安装非 torch 构建依赖，防止 pip 静默改写 torch/torch-npu。
- 把源码依赖放入非隐藏目录 `external/`；CANN 9 AscendC packer 的递归 glob 会跳过隐藏路径，
  否则可能误报找不到 object file。
- 增加 Python 3.10 的 `StrEnum` 兼容实现，使当前系统 Python 可以加载新版 verl tokenizer。

对应文件：

- [`scripts/install_sod_ascend.sh`](../scripts/install_sod_ascend.sh)
- [`verl/utils/tokenizer/continuous_token_wiring.py`](../verl/utils/tokenizer/continuous_token_wiring.py)

### 8.2 NPU 设备与 HCCL

- 所有 trainer 显式设置 `trainer.device=npu`。
- 启动时加载 CANN toolkit 和 ATB 环境脚本。
- 使用 `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` 和对应
  `ASCEND_VISIBLE_DEVICES`。
- 设置独立 HCCL host/NPU socket 端口范围与 1500 秒连接超时，减少 Ray 多 worker 启动时
  的通信冲突和误超时。
- 设置 `RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1`，避免 Ray 重写已经规划好的
  A3 设备可见性。
- 修复 verl 的 NPU 版本探测：先读取 `npu-smi info -m` 的 board mapping，再尝试 board ID，
  兼容 A3 上 runtime ID、board ID、physical ID 不一致的问题。
- 新增 A3 board mapping 单元测试以及 8 卡 HCCL all-reduce 检查脚本。

对应文件：

- [`verl/utils/device.py`](../verl/utils/device.py)
- [`tests/utils/test_check_ipc_version_support_on_npu.py`](../tests/utils/test_check_ipc_version_support_on_npu.py)
- [`scripts/check_npu_allreduce.py`](../scripts/check_npu_allreduce.py)
- [`scripts/check_sod_ascend_env.sh`](../scripts/check_sod_ascend_env.sh)

### 8.3 训练与推理资源规划

- SFT 使用 8 卡 FSDP2 + SP=2；SOD 采用 6 卡 student、2 卡 teacher 的异构资源布局。
- actor、student rollout、teacher 都留在 NPU，关闭 CPU optimizer/model offload。
- student 的 6 卡按 vLLM TP=2 划成 3 个 replica，提高 rollout 并发；teacher 4B 模型使用
  2 卡 TP=2。
- 基于单卡 64 GiB HBM，将 rollout/teacher 显存比例设为 0.78/0.82，并关闭 torch compile、
  chunked prefill、prefix caching 和 NZ layout，优先保证当前版本组合稳定。
- 开启 remove padding、dynamic batch 和 gradient checkpointing，降低长序列训练的无效计算及
  峰值显存。
- 论文环境为 8×H20 96 GiB，本机单卡仅 64 GiB；正式配置保留论文的 20480 response 上限，
  但需要在沙箱就绪后通过真实长轨迹确认最终容量边界。

### 8.4 SOD 算子的 NPU 友好实现

- step 边界、step ID、divergence 聚合和 token 权重全部使用设备端 tensor 算子。
- 避免在 token 循环中调用 `.item()`，减少 NPU 与 host 的同步停顿。
- divergence 在 float32 中聚合，提高长 step 下的数值稳定性。
- 使用 mask + `scatter_add_` 批量处理不同数量的 reasoning steps。
- teacher/student log-prob 与权重保持在同一设备，权重 detach 后再参与 k1 loss 加权。
- 加入论文附录 stable、error、recovery 三类权重模式测试，验证工具 observation 不污染 step。

### 8.5 数据、工具与安全门禁

- 新增 Open-AgentRL parquet/JSON 数据适配器，统一 math、science、code 和 eval schema。
- 新增 verl function-tool 格式的 `code_interpreter`，工具执行通过 HTTP 发往 SandboxFusion，
  不在训练主机通过 `subprocess` 执行模型生成代码。
- 正式启动前强制检查 SandboxFusion，避免把大量 `SandboxError` 轨迹训练进模型。
- 合并 `NO_PROXY`/`no_proxy`，支持位于 Docker 宿主机或内网服务器的 sandbox 绕过机器级
  HTTP 代理。
- 加入 student/teacher HF shard 完整性检查，避免 8 卡 worker 启动后才发现模型缺片。

对应文件：

- [`examples/SOD/sod_data.py`](../examples/SOD/sod_data.py)
- [`examples/SOD/sandbox_fusion_tool.py`](../examples/SOD/sandbox_fusion_tool.py)
- [`scripts/check_hf_model.py`](../scripts/check_hf_model.py)
- [`tests/examples/sod/test_sod_data_on_cpu.py`](../tests/examples/sod/test_sod_data_on_cpu.py)

### 8.6 日志、检查点与可恢复性

- SFT/SOD 同时写 console 和 W&B，默认 project 为 `sod_ascend`。
- SFT checkpoint 同时保存 FSDP 模型、optimizer、extra state 和合并后的 HF model。
- 启用 `resume_mode=auto`，支持从最后一个完整 checkpoint 恢复。
- 正式 SOD 默认每 10 steps 保存和验证，只保留最近 2 个 actor checkpoint。
- 已按实际磁盘占用清理历史 SFT checkpoint，仅保留最终 student。

## 9. 已完成实验与 W&B

| 实验 | W&B | 结果摘要 |
|---|---|---|
| SFT smoke | [gmv2fh2r](https://wandb.ai/693623649-/sod_ascend/runs/gmv2fh2r) | 1 step，HF checkpoint 可加载 |
| 早期 SOD smoke | [ofwiugv4](https://wandb.ai/693623649-/sod_ascend/runs/ofwiugv4) | 6 student + 2 teacher 链路通过 |
| 正式 SFT | [a7zag7jn](https://wandb.ai/693623649-/sod_ascend/runs/a7zag7jn) | 465 steps，最终 loss 0.12154 |
| 最终 student + 官方 teacher smoke | [2zi5jqhv](https://wandb.ai/693623649-/sod_ascend/runs/2zi5jqhv) | 1 个真实 SOD 更新 step |

最后一次 SOD smoke 的主要指标：

| 指标 | 数值 |
|---|---:|
| `training/global_step` | 1 |
| `actor/distillation/sod_divergence` | 0.48836 |
| `actor/distillation/sod_weight` | 0.99889 |
| `actor/distillation/sod_steps` | 1.08333 |
| `actor/distillation/abs_loss` | 0.51703 |
| `actor/distillation/loss` | 0.61359 |
| `actor/loss` | 0.62098 |
| `actor/grad_norm` | 19.48022 |
| rollout/actor probability correlation | 0.98979 |
| tokens / step | 15,947 |
| step time | 78.97 s |
| reported throughput | 25.24 tokens/s |

该 smoke 中 response 长度平均 965.25，75% 的 response 达到 1024-token smoke 上限；正式
response 上限提高到 20480 后应重点监控长度分布、HBM 和生成耗时。

## 10. SandboxFusion 前置条件

正式 SOD 的 TIR 轨迹必须有隔离代码执行环境。当前训练任务本身运行在受限 Docker 容器内：

- 没有 Docker/Podman、Docker socket 或 sudo；
- `unshare` 和 `bwrap` 均无权创建 namespace；
- 本机 `127.0.0.1:8080/run_code` 当前无服务。

因此 SandboxFusion 应部署在 Docker 宿主机或独立 CPU 服务器，训练容器只通过 HTTP 调用。
建议不挂载模型、训练数据、W&B 凭据或 Docker socket，并把端口限制在训练容器可访问的内网。

服务就绪后，从训练容器验证：

```bash
curl --noproxy '*' http://172.17.0.1:8080/run_code \
  -H 'Content-Type: application/json' \
  --data '{"code":"print(6 * 7)","language":"python"}'
```

响应必须包含 `status=Success` 和 `stdout="42\n"`。

## 11. 正式训练启动命令

SandboxFusion 就绪后：

```bash
cd /home/wxq/project/SOD-Ascend
source .venv/bin/activate

unset SOD_SMOKE SOD_EXCLUDE_CODE REQUIRE_SANDBOX_SMOKE

NO_PROXY=127.0.0.1,localhost,172.17.0.1 \
SOD_SANDBOX_URL=http://172.17.0.1:8080/run_code \
REQUIRE_SANDBOX=1 \
STUDENT_MODEL=/home/wxq/project/SOD-Ascend/checkpoints/sod_ascend/qwen3_1p7b_sft/global_step_465/huggingface \
TEACHER_MODEL=/home/wxq/project/model/SOD-GRPO_teacher-4B \
WANDB_MODE=online \
EXPERIMENT_NAME=qwen3_1p7b_sod_a3_full \
bash examples/SOD/run_sod_ascend.sh
```

也可以先只执行门禁：

```bash
NO_PROXY=127.0.0.1,localhost,172.17.0.1 \
SOD_SANDBOX_URL=http://172.17.0.1:8080/run_code \
CHECK_SANDBOX=1 \
bash scripts/check_sod_ascend_env.sh
```

## 12. 正式长训监控重点

正式 SOD 开始后应重点观察：

1. `SandboxError` 比例必须接近 0；否则应停止训练并检查 sandbox，而不是继续消费轨迹。
2. `response_length/clip_ratio`：长期过高意味着 20480 上限仍截断推理。
3. `sod_divergence` 与 `sod_weight_min/max`：检查 teacher/student 差异和权重是否退化。
4. `rollout_actor_probs_pearson_corr` 与 log-prob diff：监控 vLLM rollout 和 actor 实现偏差。
5. actor/teacher HBM、AICore、生成时间：确认 6+2 分配是否被 CPU sandbox 吞吐拖慢。
6. `grad_norm`、task reward 和 distillation loss：确认联合目标没有被单一信号主导。
7. checkpoint 磁盘占用：正式 SOD 默认仅保留最近 2 个 actor checkpoint。

若发生 OOM，按以下顺序调整：

1. 下调 `MAX_RESPONSE_LENGTH`；
2. 下调 `ROLLOUT_N` 和 `TRAIN_BATCH_SIZE`，同时保持 batch 可被 actor DP=3 整除；
3. 下调 `GPU_MEMORY_UTILIZATION` 或 `TEACHER_MEMORY_UTILIZATION`；
4. 最后再降低 `MAX_NUM_SEQS`，避免过早牺牲 rollout 并发。

## 13. 主要文件索引

| 文件 | 作用 |
|---|---|
| [`examples/SOD/run_pipeline_ascend.sh`](../examples/SOD/run_pipeline_ascend.sh) | SFT → SOD 串联入口 |
| [`examples/SOD/run_sft_ascend.sh`](../examples/SOD/run_sft_ascend.sh) | 8 卡 cold-start SFT |
| [`examples/SOD/run_sod_ascend.sh`](../examples/SOD/run_sod_ascend.sh) | 6+2 卡正式 SOD |
| [`examples/SOD/sod_data.py`](../examples/SOD/sod_data.py) | 数据标准化与 outcome reward |
| [`examples/SOD/sandbox_fusion_tool.py`](../examples/SOD/sandbox_fusion_tool.py) | 多轮 Python 工具 |
| [`verl/trainer/distillation/losses.py`](../verl/trainer/distillation/losses.py) | step-wise OPD 算法 |
| [`verl/workers/config/distillation.py`](../verl/workers/config/distillation.py) | SOD 配置与约束检查 |
| [`scripts/install_sod_ascend.sh`](../scripts/install_sod_ascend.sh) | 昇腾环境构建 |
| [`scripts/check_sod_ascend_env.sh`](../scripts/check_sod_ascend_env.sh) | 8 卡、依赖和 sandbox 门禁 |
| [`scripts/check_npu_allreduce.py`](../scripts/check_npu_allreduce.py) | HCCL all-reduce 验证 |
| [`scripts/check_hf_model.py`](../scripts/check_hf_model.py) | HF 模型 shard 完整性检查 |
| [`examples/SOD/README.md`](../examples/SOD/README.md) | 快速使用说明 |
