# EAGLE-3/4 非 LM Head 优化调研与仓库适配建议

> 调研日期：2026-12-06  
> 范围：排除 LM Head 分解、词表裁剪及其变体，只讨论能够叠加到 EAGLE-3/4 的建树、注意力、KV、draft 架构和系统调度优化。  
> 目标仓库：`spec-decoding-main`，重点为 `spec_decoding/eagle3_sgl`。

## 1. 当前仓库状态

当前 `eagle3_sgl` 主包是单请求、greedy、仅推理实现，已经具备：

- EAGLE-3 多层 target hidden 特征融合；
- EAGLE-2 风格累计分建树与剪枝；
- target tree verify；
- `skip_replay`，由 verify 顺带提交接受路径的 target KV 和 feature；
- target/draft CUDA Graph；
- Triton tree verify attention。

与本次调研相关的缺口是：

1. `topk`、`num_steps`、`max_tree_nodes` 在一次生成中全轮固定，没有按 confidence、近期接受率、上下文长度或实测成本动态调整。
2. draft attention 保留并读取完整历史 KV，没有 EAGLE-4 风格的滑窗 attention、paged KV 和接受路径 compaction。
3. draft graph 外仍有 D2H 同步和 Python 树处理。
4. target graph 会把实际树 padding 到固定节点数，仅减少 draft 节点不一定减少 target verify 成本。
5. 当前 draft 架构仍是旧版 EAGLE-3，缺少 EAGLE-3.1 的 `fc_norm` 和 post-norm hidden feedback。
6. 仓库没有训练 pipeline；需要新权重或联合训练的方案只能先实现推理兼容层。

## 2. 不换现有 draft 权重就能做的优化

### 2.1 EAGLE-Harness：成本感知动态树

EAGLE-Harness 在生成过程中联合考虑：

- draft confidence；
- draft 与 target verify 的实测延迟；
- batch、上下文长度和候选数量；
- 继续增加深度或宽度所带来的期望接受收益。

它逐层决定是否继续 draft，并在每轮选择实际送交 target 验证的节点数量。与固定树不同，其目标是最大化单位 draft/verify 成本所换来的有效输出长度，而不是单纯最大化接受长度。[2][3]

**与当前仓库的兼容性：高。**

- 不需要改变现有 EAGLE-3 权重。
- 不需要改变严格 greedy verifier。
- 可以在现有 `TreeLayout` 和 target verify 之上实现。
- 可以先做 heuristic 版本，再逐步加入离线 cost table。

主要接入点：

- `spec_decoding/eagle3_sgl/config.py:25-32`：当前固定树参数。
- `spec_decoding/eagle3_sgl/runner.py:135-178`：每轮 `_build_tree()`，适合选择本轮树形。
- `spec_decoding/eagle3_sgl/tree_draft.py:142-247`：按层 batch 建树，可加入逐层停止条件。
- `spec_decoding/eagle3_sgl/runner.py:577-610`、`764-794`：可收集近期接受长度和成本反馈。

### 2.2 TALON：固定预算内的置信度门控扩展

TALON 是 training-free、budget-driven 的动态树方案：

- 根层使用固定 Top-K 初始化，降低根节点错误造成的影响；
- 后续层使用 confidence-gated expansion；
- 在固定总节点预算内，根据上下文置信度分配深度和宽度；
- 高置信度路径倾向于形成深而窄的树，不确定路径倾向于形成浅而宽的树。[4]

**与当前仓库的兼容性：高。**

它适合作为 Harness 的第一版原型，因为不必先构建完整成本模型，只需在现有累计分建树中增加节点保留和扩展规则。

局限是它主要重新分配固定节点预算，不一定会减少本轮总 draft/verify 工作量。

### 2.3 AdaptiveSpec Dynamic-only：同时改变树形和总预算

AdaptiveSpec 的 Dynamic-only 部分使用：

- draft top-1 confidence；
- rolling acceptance rate；

共同选择每轮的：

- `num_steps`；
- `topk`；
- `max_tree_nodes`。

与 TALON 不同，它不仅重新分配固定节点数，还允许不同轮次使用不同总计算预算。[5]

**与当前仓库的兼容性：高。**

建议只采用 Dynamic-only，保留当前严格 target argmax 验证。不要同时引入论文中的 margin-based lossy verification，否则会改变当前仓库的严格 greedy 语义。

### 2.4 GPU 常驻建树、接受和 KV 提交

EAGLE-4 官方实现将以下操作放入 GPU kernel：

- `tree_step`：候选分数、下一层 frontier、ancestor 和成本模型工作增量；
- `accept_tail`：树路径遍历、接受长度、bonus token、KV slot 和 compaction；
- 部分 Serving 路径由 GPU 在不同深度的 CUDA Graph 之间继续调度，避免 host 在每层等待。[6][7]

**与当前仓库的兼容性：高，而且应当与动态树配套实施。**

当前主要开销证据：

- `spec_decoding/eagle3_sgl/draft_graph.py:306-312`：每轮对 token、parent、score 调用三次 `.tolist()`，然后在 CPU 上 compact。
- `spec_decoding/eagle3_sgl/tree_verify_full.py:113-192`：target 结果取回 CPU 后进行接受路径选择。
- `spec_decoding/eagle3_sgl/target_graph.py:273-288`：接受路径选择、KV commit 和 feature 选择仍在 graph 外。
- `spec_decoding/eagle3_sgl/draft_graph.py:145-164`、`209-219`：draft KV 存在整段复制和 frontier 重排。

建议优先实现：

1. GPU 上完成 tree compact，保持固定最大 buffer，同时输出有效节点数。
2. GPU 上完成接受路径、append token 和 accepted node indices。
3. 将 accepted KV slot 和 feature indices 一并生成，减少逐层 Python commit。
4. 预分配 token/feature buffer，避免逐轮 `torch.cat`。
5. 只复制有效 KV 范围，不复制固定容量的无效尾部。

EAGLE-4 的 B300 draft megakernel 不是当前 RTX 4090 的直接落地目标；应先实现通用 Triton 和 CUDA Graph 路径。

### 2.5 Draft/Target Graph 联合分桶

动态树不能直接通过每轮修改 `cfg` 实现，因为当前 graph 在捕获时固定了 beam、深度和节点数。

此外，`spec_decoding/eagle3_sgl/target_graph.py:255-272` 会把真实树 padding 到 `capture_tree_nodes`。因此，只缩小 draft 树而不同步调整 target graph，target verify 仍按最大形状计算。

建议预捕获少量分桶，例如：

- `(beam, depth, verify_nodes)`；
- 每个桶同时对应一个 draft graph 和一个 target graph；
- 每轮由策略选择桶；
- 桶内仍保持固定形状和 CUDA Graph 兼容。

原型阶段可以先走 eager 验证策略有效性，但最终性能版本应使用联合分桶和 GPU 常驻树处理。

### 2.6 ValuSpec：verify 前二次候选过滤

ValuSpec 位于：

```text
candidate tree 建成 → ValuSpec 过滤 → target verify
```

它使用 target 贪心轨迹校准过滤阈值，论文设定不需要额外参数训练；过滤后的树仍由原始 target 按严格 greedy 规则验证。[8]

**与当前仓库的兼容性：中。**

优点：

- 可以插入现有 `TreeLayout → verify` 之间；
- 不改变 target 接受规则；
- 可以与动态建树串联。

注意事项：

- 当前仓库已经有累计分剪枝，二者功能部分重叠；
- 必须实测额外 valuation 成本；
- 只有实际减少 target verify shape 时，减少节点才可能转化为速度收益。

优先级低于 Harness 和 GPU 常驻树处理。

## 3. 需要匹配的新 draft 权重

### 3.1 EAGLE-3.1：归一化 draft

EAGLE-3.1 引入两个架构变化：[1]

1. `fc_norm`：每路 target hidden 在拼接和 `fc` 前分别做 RMSNorm。
2. `norm_output`：下一 draft step 使用 post-norm hidden 回传。

目标是缓解深层投机时的 attention drift，提高长上下文、不同 chat template 和 system prompt 下的稳定性。EAGLE-4 也以 EAGLE-3.1 的归一化 draft 为基础。

当前仓库差异：

- `spec_decoding/eagle3_sgl/draft_model.py:366-379`：没有 `fc_norm`。
- `spec_decoding/eagle3_sgl/draft_model.py:439-450`：step 回传未归一化的 `h`。
- prefill 和 extend 也采用相同的未归一化 hidden 回传约定。

**适配建议：**

- 增加 config 驱动的 `fc_norm` 和 `norm_output`；
- 旧 EAGLE-3 checkpoint 继续走原路径；
- EAGLE-3.1/4 checkpoint 按权重配置走新路径；
- 不能在旧权重上直接打开开关，因为归一化参数和 hidden 回传分布都属于训练约定。

这是正式兼容 EAGLE-4 权重的基础工作。

### 3.2 EAGLE-4：滑窗 draft attention 与 KV 管理

EAGLE-4 使用滑窗 draft attention，使 draft attention 的计算和 KV 读取范围不随完整上下文持续增长。官方路径包括：

- 限制每个 draft query 可见的近期上下文；
- append-only KV 更新；
- paged KV 支持；
- verify 后接受路径 compaction。[2][7]

滑窗和 KV 驱逐不是同一件事：滑窗限制读取范围，不必然意味着立即删除所有旧 KV。

当前仓库的 prefill、extend、step 和 step_static 都使用全历史 causal attention：

- `spec_decoding/eagle3_sgl/draft_model.py:157-263`；
- `spec_decoding/eagle3_sgl/draft_model.py:265-297`。

接入时需要同步修改：

1. 四个 draft attention 接口的可见范围；
2. graph 内有效位置 mask；
3. 逻辑 RoPE position 与物理 KV slot 的分离；
4. 接受路径后的 KV compaction；
5. 如需降低显存，再增加 ring 或 paged KV 管理。

对现有全历史 EAGLE-3 权重强行加窗口可能降低接受率。要复现 EAGLE-4 效果，应使用滑窗训练一致的 checkpoint。

### 3.3 NarrowSpec：缩小整个 draft residual width

NarrowSpec 将 draft residual stream 缩到 target hidden width 的 1/2 或 1/4，从而同时缩小：

- attention 输入输出投影；
- MLP；
- target feature 融合层；
- draft 自有输出投影的输入宽度。

其 head 数和 head dimension 可以保持不变，因此 attention 本身和 KV 尺寸不一定同比下降。窄 draft 需要在自己的宽度下从头训练。[9]

**与当前仓库的兼容性：中低。**

需要修改：

- draft 构造和 config；
- target feature 到窄 hidden 的投影；
- token embedding adapter；
- midlayer 的 QKV/MLP 形状；
- checkpoint 加载。

它与动态树和 EAGLE-3.1 归一化在设计上不冲突，但没有直接证据表明所有组合都能保留各自论文收益。

### 3.4 P-EAGLE：单次 forward 并行生成 K 个 draft token

P-EAGLE 使用可学习的 mask token embedding 和 shared hidden placeholder，使 K 个 draft 位置在同一次 forward 中并行预测，消除传统 EAGLE 每个深度一次 draft forward 的串行成本。[10]

官方已经提供 vLLM 实现和若干 GPT-OSS、Qwen3-Coder 权重，但现成权重不覆盖当前默认 Llama-3.1-8B。

**与当前仓库的兼容性：低，属于大型架构改造。**

需要新增：

- 并行 drafter；
- mask 位置和 hidden placeholder；
- draft 输入布局及 metadata 构造；
- 对应训练流程；
- 与 tree verify 之间的候选组织方式。

不能作为现有 EAGLE-3 runner 的简单开关。

### 3.5 Parallel Reconsideration：不确定位置的选择性重算

Parallel Reconsideration 根据 draft 自身不确定性，对部分位置增加额外计算，并将这些重算与普通 draft 并行执行。修正后的候选作为额外分支接回原 draft tree，target verifier 保持不变。[11]

**与当前仓库的兼容性：中低。**

优点：

- 与树验证语义兼容；
- 只增加部分位置的 draft 计算；
- 不需要放松 target 接受条件。

限制：

- 需要配套训练，使重算分支真正学习修正错误；
- 当前仓库没有训练设施；
- 本次检索未找到官方代码。

适合作为后续研究分支，不适合作为第一步工程优化。

## 4. 推荐实施顺序

### 路线 A：继续使用当前 Llama-3.1 EAGLE-3 权重

1. 用 TALON 或 AdaptiveSpec Dynamic-only 做动态树原型。
2. 记录不同 confidence、接受率和上下文长度下的最优树形。
3. 加入基于实测 draft/verify 延迟的 Harness-lite cost table。
4. 实现 GPU 常驻 compact、accept 和 KV/feature indices。
5. 建立少量 draft/target graph 联合分桶。
6. 最后再评估 ValuSpec 是否能在现有累计分剪枝之上带来额外收益。

### 路线 B：正式支持 EAGLE-3.1/4 权重

1. 增加 `fc_norm`、`norm_output` 和对应 config/loader。
2. 加入滑窗 draft attention。
3. 分离逻辑 RoPE position 和物理 KV slot。
4. 加入 append-only/paged KV 与接受路径 compaction。
5. 在路线 A 的动态树和 GPU/Graph 基础上运行完整 EAGLE-4。

### 路线 C：允许训练新的 draft

1. 优先评估 NarrowSpec，因为它保留自回归 EAGLE 的基本执行方式。
2. 如果主要瓶颈是逐层 draft forward，再评估 P-EAGLE。
3. 如果主要目标是提高接受长度且可以承担联合训练，再研究 Parallel Reconsideration。

## 5. 验收指标

不要只比较 draft 或 LM Head 的单次 kernel 时间。每组改动至少同时记录：

- mean acceptance length；
- 每轮实际 draft 深度和宽度；
- 每轮真实 verify 节点数及 padding 后节点数；
- draft、verify、draft extend、accept/commit 的分阶段耗时；
- TPOT 和端到端吞吐；
- greedy 输出对照；
- 长上下文下的接受长度和 KV 显存；
- 动态策略本身的 host/device 开销。

动态树尤其需要同时报告接受长度与 TPOT：更大的树可能提高接受长度，但不一定提高端到端速度。

## 6. 结论

当前已有 Llama-3.1 权重，最实际的组合是：

```text
AdaptiveSpec/TALON 原型
→ EAGLE-Harness 成本模型
→ GPU 常驻 tree/accept
→ draft/target graph 联合分桶
```

如果准备正式支持 EAGLE-4 权重，则先补 EAGLE-3.1 的 `fc_norm/norm_output`，再加入滑窗 attention、paged KV 和接受路径 compaction。

NarrowSpec、P-EAGLE 和 Parallel Reconsideration 都有研究价值，但分别需要窄 draft、并行 draft 或重算分支的配套训练，不应当被视为现有脚本的直接开关。

## 参考资料

1. [EAGLE 3.1：FC Normalization 与 Post-norm Feedback](https://vllm-project.github.io/2026/05/26/eagle-3-1.html)
2. [EAGLE-4 官方介绍：Harness 与长上下文缓存](https://blog.eagle.ai/blog/introducing-eagle-4)
3. [EAGLE-4 Technical Deepdive：成本表与动态树策略](https://blog.fal.ai/eagle-4-technical-deepdive/)
4. [TALON: Confidence-Aware Speculative Decoding with Adaptive Token Trees](https://arxiv.org/html/2601.07353)
5. [AdaptiveSpec / Margins, Not Windows](https://arxiv.org/html/2609.02897v2)
6. [EAGLE-4 Kernels：tree_step、accept_tail 与 Draft Megakernel](https://github.com/eagle-hq/EAGLE-4/blob/main/docs/kernels.md)
7. [EAGLE-4 Training and Serving：GPU 决策、Graph 串联、滑窗与 KV Compaction](https://lightseek.org/blog/eagle-4)
8. [ValuSpec: Plug-and-Play Candidate Valuation before Target Verification](https://arxiv.org/html/2610.31338v2)
9. [NarrowSpec: Draft Hidden Width Need Not Match the Target](https://arxiv.org/html/2611.23835v1)
10. [P-EAGLE：Parallel Drafting 与 vLLM 实现](https://vllm.ai/blog/2026-03-13-p-eagle)
11. [Parallel Reconsideration for Speculative Decoding](https://arxiv.org/html/2611.05724)
