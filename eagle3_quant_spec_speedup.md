# EAGLE-3 量化 + 投机解码加速估算（8B / 4B / 2B）

## 口径与前提

- 带宽 150GB/s，decode 阶段每步权重读取主导（memory-bound），ViT 只在 prefill 参与，不计入每步成本。
- 树配置：`topk=8`、`num_steps=8`、`max_tree_nodes=64`。
- **draft 每轮要跑 8 步自回归，权重读 8 遍**；target verify 每轮 1 次前向，64 个树节点不增加权重读取。
- 折损按两条计入：
  - AWQ dequant kernel 比 fp16 GEMM 慢，target 量化部分耗时 ×1.25。
  - eager 路径 kernel launch 固定开销：draft 8 步 × 10 + verify 层数 × 15，按 6μs/次，8B/4B 约 3.7ms/轮，2B 约 3.0ms/轮。

## draft 权重构成（8B 实测，fp16 共 799MB）

| 模块 | 形状 | 参数量 | fp16 |
|---|---|---|---|
| `fc` | [4096, 12288] | 50.3M | 100.6MB |
| `qkv_proj` | [6144, 8192] | 50.3M | 100.6MB |
| `o_proj` | [4096, 4096] | 16.8M | 33.6MB |
| `gate_up_proj` | [24576, 4096] | 100.7M | 201.3MB |
| `down_proj` | [4096, 12288] | 50.3M | 100.6MB |
| `lm_head` | [32000, 4096] | 131.1M | 262.1MB |

### 优化后 draft（8B 共 257.4MB，3.10×）

- QKVO + Gate/Up/Down 走 W4 packed int32：218.1M × 0.5B = 109.1MB，`scales` fp16 3.4MB，`qzeros` int32 6.8MB，合计 119.3MB
- `fc` 保持 fp16：100.6MB
- `lm_head` SVD rank 512：`A[32000,512]` + `B[512,4096]` = 18.5M → 37.0MB，召回只读 64 行原始权重 0.5MB

### 各档 draft 规模（按 H、I 等比缩放）

| | draft 原始 fp16 | draft 优化后 | draft 自身加速 | ×8 步原始 | ×8 步优化 |
|---|---|---|---|---|---|
| 8B (H=4096, I=12288) | 799MB | 257MB | 3.10× | 6.39GB | 2.06GB |
| 4B (H=2560, I=9728) | 405MB | 131MB | 3.10× | 3.24GB | 1.05GB |
| 2B (H=2048, I=6144) | 265MB | 90MB | 2.93× | 2.12GB | 0.72GB |

2B 略低是因为 SVD 的 `A[32000,512]` 固定 16.4M，不随 H 缩小。

### target 每步权重

| | 可量化部分 | embedding + lm_head（fp16） | 原始 fp16 | AWQ W4 |
|---|---|---|---|---|
| 8B (36L) | 6.95B | 2.49GB | 16.4GB | 6.29GB |
| 4B (36L) | 3.28B | 1.56GB | 8.12GB | 3.35GB |
| 2B (28L) | 1.41B | 1.24GB | 4.06GB | 2.01GB |

## 8B（H=4096, 36L, I=12288）

| | 每轮权重 | 每轮耗时 | 每 token | 加速 |
|---|---|---|---|---|
| ① fp16 无投机 | 16.4GB | 109.8ms | 109.8ms | 1.0× |
| ② AWQ 无投机 | 6.29GB | 52.9ms | 52.9ms | 2.08× |
| ③ fp16 + 投机 + 原 draft | 22.8GB | 155.6ms | 42.3ms | 2.60× |
| ④ AWQ + 投机 + 原 draft | 12.7GB | 99.9ms | 27.4ms | 4.01× |
| ⑤ AWQ + 投机 + 优化 draft | 8.35GB | 69.8ms | 19.5ms | **5.63×** |

## 4B（H=2560, 36L, I=9728）

| | 每轮权重 | 每轮耗时 | 每 token | 加速 |
|---|---|---|---|---|
| ① fp16 无投机 | 8.12GB | 54.6ms | 54.6ms | 1.0× |
| ② AWQ 无投机 | 3.35GB | 28.4ms | 28.4ms | 1.92× |
| ③ fp16 + 投机 + 原 draft | 11.4GB | 79.4ms | 21.6ms | 2.53× |
| ④ AWQ + 投机 + 原 draft | 6.59GB | 53.2ms | 14.6ms | 3.74× |
| ⑤ AWQ + 投机 + 优化 draft | 4.40GB | 38.6ms | 10.8ms | **5.06×** |

## 2B（H=2048, 28L, I=6144）

| | 每轮权重 | 每轮耗时 | 每 token | 加速 |
|---|---|---|---|---|
| ① fp16 无投机 | 4.06GB | 27.6ms | 27.6ms | 1.0× |
| ② AWQ 无投机 | 2.01GB | 17.3ms | 17.3ms | 1.60× |
| ③ fp16 + 投机 + 原 draft | 6.18GB | 44.2ms | 12.0ms | 2.30× |
| ④ AWQ + 投机 + 原 draft | 4.13GB | 33.9ms | 9.3ms | 2.97× |
| ⑤ AWQ + 投机 + 优化 draft | 2.73GB | 24.6ms | 6.9ms | **4.02×** |

③④ 用 accept 3.68，④ 用 3.64，⑤ 用 3.58。

## 实测接受长度（ChartQA_TEST，10 样本，130 new tokens，fp16）

| 组 | accept/round | 相对基准 | lossless |
|---|---|---|---|
| 原始 target + 原始 draft | 3.68 | — | True |
| 量化 target + 原始 draft | 3.72 | +1.1% | False |
| 原始 target + AWQ draft | 3.64 | -1.1% | True |
| 原始 draft + SVD head (rank 512, C=128) | 3.59 | -2.4% | True |
| AWQ draft + SVD head | 3.58 | -2.7% | True |

SVD 侧指标：`energy=0.5510`、`recon_error=0.6711`。rank 512 只保留 55% 谱能量、重构相对误差 67%，但粗排 + 128 候选精确重打分后接受长度只掉 2.4%。两个优化叠加基本是掉点相加。

## 结论

- ⑤ 相对 ① 的总加速：8B **5.63×** / 4B **5.06×** / 2B **4.02×**。
- fp16 target 下原 draft 的 8 步成本（6.39GB）已达 target 单次前向（16.4GB）的 39%，所以 ③ 只有 2.60×；target 量化后（6.29GB）原 draft 的 8 步成本反超 target，draft 优化从 ④ 到 ⑤ 贡献 1.40×，是这套组合里收益最大的一环。
- 规模越小加速越低：launch 固定开销占比从 5% 升到 12%，且 2B 上 draft 8 步成本（2.12GB）已超过 target 量化后单次前向（2.01GB）。
- 量化后新瓶颈是 embedding + lm_head（8B 上占 6.29GB 的 40%），不量化它们则 target 量化收益封顶在 2.6×。
- target 量化组实测 `lossless=False`，输出不再逐 token 严格等价；draft 量化与 SVD head 两组均保持 lossless。
- 以上为带宽上限估算，未包含动态量化的 activation 量化开销、树 attention 的额外访存与 CUDA Graph 未覆盖的路径。
