# 开发者 B 任务书：CUDA kernel 侧

**职责**：修改 Flash Attention v3 kernel，支持 tree mask 的 forward 和 backward。

**FA v3 仓库位置**：`/mnt/yhuai/flash-attention`（从 `https://github.com/Dao-AILab/flash-attention` clone）

**必读文档**（按优先级）：
1. `shared_prefix_mask_design.md` — **核心参考**，§3-§6 有完整的 kernel 修改方案，含 C++ 代码
2. `tree_topology_spec.md` — TreeTopology 接口契约，§1-§2 定义了 kernel 要消费的输入格式
3. `current_state.md` — 已完成的工作和整体计划

---

## 任务一：Phase 2b — CUDA forward kernel ✅

### 已完成的修改

#### 1. `flash.h`: 扩展 `Flash_fwd_params` ✅
- 新增字段：`node_ranges`、`node_num_ranges`、`token_to_node`、`block_mask`、`q_block_n_range`、`max_depth`、`num_nodes`、`num_k_blocks`、`is_tree`
- 所有字段在 `set_params_fprop` 中默认初始化为 nullptr / 0 / false

#### 2. `tree_mask.h`: 新增文件，TreeMask 结构体 ✅
- `NodeRanges` 寄存器缓存（`kMaxTreeDepth=32`）
- `load_node_ranges()`: 按 node_id 加载可见区间到寄存器，带 `cached_node_id` 去重
- `is_visible()`: 判断 k_pos 是否在缓存区间内
- `get_block_mask_value()`: 读取 block-level mask（0/1/2）
- `apply()`: element-level masking，签名与 `Mask::apply` 对齐，支持因果性+树结构可见性

#### 3. `block.h`: 扩展 `get_n_block_min_max` ✅
- 新增 `q_block_n_range` 参数（默认 nullptr）
- **运行时检测**（非编译期模板参数）：`q_block_n_range != nullptr` 时直接读预计算范围

#### 4. `mainloop_fwd_sm90_tma_gmma_ws.hpp`: 集成 tree mask 路径 ✅
- 构造 `TreeMask` 对象（`[[maybe_unused]]`，仅 `params.is_tree` 时生效）
- IntraWGOverlap 和 non-IntraWGOverlap **两条路径**都增加了 `params.is_tree` 运行时分支
- 按 `block_mask` 值做三路分发：skip(0, 设 -inf) / element_mask(1) / no_mask(2)
- 三处 `get_n_block_min_max` 调用均传入 `params.q_block_n_range`
- `Arguments` 和 `Params` 两个结构体的 tree 字段，`to_underlying_arguments` 透传

#### 5. `flash_api_stable.cpp`: Python → C++ 参数传递 ✅
- **重要**：本项目使用 torch 2.9.1+，走 `flash_api_stable.cpp`（stable ABI），**不是** `flash_api.cpp`
- `mha_fwd_tree()` + boxed wrapper + schema/impl 注册
- `params.pack_gqa = false`

#### 6. `hopper/flash_attn_interface.py`: 新增 Python API ✅
- `get_tile_size_fwd_sm90()`: 复制 `tile_size.h` 的 tile size 逻辑到 Python 侧
- `compute_node_attn_ranges()` / `compute_token_to_node()` / `compute_block_mask()`: host 端预计算
- `flash_attn_tree_func()`: Python 入口

#### 7. `hopper/flash_fwd_launch_template.h`: scheduler 分发 + cluster 禁用 ✅
- `params.is_tree` 时强制 `SingleTileScheduler` + `ClusterM=1`

#### 8. Forward 正确性测试 ✅ 15/15 bf16 全部通过
- Ground truth：float32 dense mask 手算 `QK^T → mask → softmax → V`
- 参数化：`(S=128, 512, 2048)` × `(single_node, binary, deep_chain, wide_fanout)` × `bf16`
- 额外测试：single_node vs causal、MQA、hdim64
- 所有测试 max_diff ≤ 0.016

---

## 任务二：Phase 3 — CUDA backward kernel ✅

### 已完成的修改

#### 1. `tree_mask.h`: 添加 SwapAB 模板参数 ✅
- backward 的 score GEMM 使用 `SdP_swapAB=true`，accumulator 布局是转置的
- 新增 `SwapAB_` 模板参数（默认 false，forward 兼容）

#### 2. `flash.h`: 新增 backward tree mask 字段 ✅
- `n_block_m_range`：per K-block 的 Q-block 范围 `[num_k_blocks, 2]`
- `num_m_blocks`：Q-block 总数

#### 3. `mainloop_bwd_sm90_tma_gmma_ws.hpp`: 集成 tree mask ✅
- `load()`: `params.is_tree` 时从 `n_block_m_range` 读取 m_block 范围
- `mma()`: block_mask 三路分发（同 forward）
- `store_dq()`: 同 `load()`，tree 时用 `n_block_m_range`

#### 4. `flash_api_stable.cpp`: 新增 `mha_bwd_tree` ✅
- `window_size_left/right = -1`（避免 `is_local` 误触发），`pack_gqa = false`

#### 5. `flash_attn_interface.py`: 新增 backward Python API ✅
- `get_tile_size_bwd_sm90()` + `compute_n_block_m_range()` + `flash_attn_tree_bwd_func()`

#### 6. Backward 正确性测试 ✅ 9/9 bf16 全部通过

```
test_flash_attn_tree_backward[128-single_node-dtype0]  dq=0.0078 dk=0.0156 dv=0.0312  PASSED
test_flash_attn_tree_backward[128-binary-dtype0]       dq=0.0078 dk=0.0156 dv=0.0312  PASSED
test_flash_attn_tree_backward[128-deep_chain-dtype0]   dq=0.0156 dk=0.0156 dv=0.0312  PASSED
test_flash_attn_tree_backward[128-wide_fanout-dtype0]  dq=0.0078 dk=0.0156 dv=0.0312  PASSED
test_flash_attn_tree_backward[512-single_node-dtype0]  dq=0.0156 dk=0.0156 dv=0.0312  PASSED
test_flash_attn_tree_backward[512-binary-dtype0]       dq=0.0156 dk=0.0156 dv=0.0312  PASSED
test_flash_attn_tree_backward[512-deep_chain-dtype0]   dq=0.0078 dk=0.0156 dv=0.0312  PASSED
test_flash_attn_tree_backward[512-wide_fanout-dtype0]  dq=0.0078 dk=0.0156 dv=0.0312  PASSED
test_flash_attn_tree_backward_hdim64[dtype0]           dq=0.0078 dk=0.0156 dv=0.0312  PASSED
```

精度与 FA3 causal backward 完全一致（`debug_bwd_precision.py` 对照实验验证，direct diff ≈ 0）。dv 看起来较大是因为 causal masking 本身导致比 non-causal 高 3~10x，非 tree attention 引入。

### Forward vs Backward 关键区别

| 方面 | Forward | Backward |
|------|---------|----------|
| 外循环 / 内循环 | m_block / n_block | n_block / m_block |
| block 范围优化 | `q_block_n_range[m_block]` | `n_block_m_range[n_block]` |
| TreeMask SwapAB | `false` | `SdP_swapAB`（通常 `true`） |

---

## 任务三：Phase 5 — 性能优化 ✅

#### 1. Producer 端 K-block TMA 跳过 ✅
- `block_mask[m_block, n_block] == 0` 时跳过 K TMA copy，用 `complete_transaction()` 手动完成 pipeline 事务
- 仅跳过 K 加载；V 加载保留（跳过 V 会导致 smem 残留 NaN，`0 * NaN = NaN` 污染累加器）

#### 2. Q-block 同 node 快速路径 ✅
- Q-block 首末行 node_id 相同时（常见场景），预加载一次 node_ranges，跳过逐行 `token_to_node_ptr` 全局内存访问

#### 3. Persistent scheduler / ClusterM=2 评估 ✅ 保持现状
- Persistent scheduler：QueryEmpty NamedBarrier 在空 tile 下有状态不一致风险，且 tree attention batch_size=1 收益有限
- ClusterM=2：两个 CTA 的 block_mask 值不同导致执行路径分歧，cross-CTA barrier 死锁，架构性约束无法简单修复

---

## 任务四：Phase 6 — Varlen 等价性测试 & Benchmark ✅

### 背景

Tree attention 的实际替代方案是 `flash_attn_varlen_func(causal=True)`（Megatron-LM 中每个 branch 作为独立序列、shared prefix 复制到每个 branch）。Benchmark 应使用此 baseline。

### Varlen 等价性测试 ✅ 16/16 全部通过

**Forward**（8 cases: 4 topologies × 2 seqlens × bf16）：
- max diff ≤ 0.004，single_node S=128 完全精确匹配（diff=0）

**Backward**（8 cases，同参数）：
- dq ≤ 0.006, dk ≤ 0.014, dv ≤ 0.029
- 精度在 bf16 范围内：小于等于 FA3 自身 vs fp32 reference 的 diff

Backward 等价性的关键：prefix 的 dOut 只分配给第一个 branch（其他 branch prefix 位置 dOut=0），梯度通过 `index_add_`（float32）按原始 token 位置累加。

### Benchmark 结果（vs varlen baseline）

**Forward** — H=16, D=128, bf16:

```
     S       Topology Branches  Expand   Tree(ms)  Varlen(ms)  Speedup  Skip%  Elem%  Full%
   512    single_node        1   1.00x      0.587       0.155    0.26x  25.0%  50.0%  25.0%
   512         binary        2   1.50x      0.602       0.144    0.24x  25.0%  58.3%  16.7%
   512     deep_chain        1   1.00x      0.603       0.158    0.26x  25.0%  50.0%  25.0%
   512    wide_fanout        4   1.60x      0.797       0.130    0.16x  25.0%  75.0%   0.0%
  1024    single_node        1   1.00x      1.352       0.284    0.21x  37.5%  27.1%  35.4%
  1024         binary        2   1.50x      1.337       0.257    0.19x  41.7%  33.3%  25.0%
  1024     deep_chain        1   1.00x      1.288       0.258    0.20x  37.5%  27.1%  35.4%
  1024    wide_fanout        4   1.60x      1.506       0.262    0.17x  45.8%  41.7%  12.5%
  2048    single_node        1   1.00x      4.185       0.605    0.14x  44.8%  13.5%  41.7%
  2048         binary        2   1.50x      3.897       0.710    0.18x  49.0%  17.2%  33.9%
  2048     deep_chain        1   1.00x      3.848       0.609    0.16x  44.8%  13.5%  41.7%
  2048    wide_fanout        4   1.60x      3.794       0.530    0.14x  60.4%  24.5%  15.1%
  4096    single_node        1   1.00x     14.098       2.054    0.15x  48.0%   6.9%  45.1%
  4096         binary        2   1.50x     12.712       2.301    0.18x  53.3%   8.9%  37.9%
  4096     deep_chain        1   1.00x     12.781       2.034    0.16x  48.0%   6.9%  45.1%
  4096    wide_fanout        4   1.60x     11.383       1.451    0.13x  68.1%  13.0%  18.9%
```

**Backward** — 同配置:

```
     S       Topology  TreeBwd(ms)  VarlenBwd(ms)  Speedup
   512    single_node        1.232          0.218    0.18x
   512         binary        1.303          0.220    0.17x
   512     deep_chain        1.316          0.237    0.18x
   512    wide_fanout        1.558          0.221    0.14x
  1024    single_node        3.021          0.498    0.16x
  1024         binary        3.022          0.429    0.14x
  1024     deep_chain        3.040          0.497    0.16x
  1024    wide_fanout        3.312          0.333    0.10x
  2048    single_node       10.209          1.092    0.11x
  2048         binary        9.700          1.292    0.13x
  2048     deep_chain        9.880          1.112    0.11x
  2048    wide_fanout        9.434          0.868    0.09x
```

### 性能分析

Tree attention 当前比 varlen baseline 慢约 4-11x，主要开销来自结构性因素：

1. **非 causal kernel 路径**（~2x）：tree attention 使用 `is_causal=false`，tile size 和执行策略不同
2. **SingleTileScheduler**（~1.5x）：禁用 persistent scheduler
3. **ClusterM=1**（~1.2x）：禁用 cluster 多播 TMA
4. **运行时 block_mask 检查 + element-level masking 开销**

Block skip ratio 随序列长度增加（25% → 68% for wide_fanout），TMA skip 优化在长序列场景下收益更大。

### 已完成的优化（Phase 7）

#### 1. Consumer 端 compute skip ✅
- IntraWGOverlap 路径：`fwd_step_tree_skip` lambda 跳过 QK GEMM（直接填 -inf）+ 条件跳过 PV GEMM（当 `prev_p_is_zero=true`）
- 非 IntraWGOverlap 路径：`fwd_step_tree_skip_nonoverlap` 跳过 QK 和 PV GEMM
- Producer 端 K TMA skip：`tree_skip_block(n_block)` 检查 `block_mask==0` 时跳过 K TMA（`complete_transaction` 代替）
- V TMA skip 已尝试但回退：`complete_transaction` 在 IntraWGOverlap 管线下导致同步问题（原因待定）

#### 1b. PV GEMM skip for visible blocks ✅（新增）
- `fwd_step` 新增 `skip_pv` 参数：当 `prev_p_is_zero=true` 时跳过 PV GEMM（避免 0*V 的无效矩阵乘）
- `warpgroup_wait` 修复：`skip_pv=true` 时使用 `warpgroup_wait<0>()`（仅 QK GEMM 1 个 outstanding），`skip_pv=false` 时保持 `warpgroup_wait<1>()`（QK+PV 2 个 outstanding）
- Final PV guard：循环后 `tree_last_p_is_zero=true` 时跳过最终 PV GEMM
- 三路分发传递 `skip_pv=prev_p_is_zero`：bm==2 和 bm==1 路径均传入

#### 2. `compute_block_mask` 优化 ✅（主要性能提升源）
- 原始实现使用 Python 集合操作 `common_visible` 逐 token 遍历（O(S) per Q-block），S=2048 时耗时 3ms
- 优化为 interval intersection：用排序区间列表的 O(depth) 交集替代 O(S) 集合操作，耗时降至 ~1.2ms
- 新增 `precompute_tree_metadata()` API：一次性预计算 block_mask 等 metadata 并缓存到 GPU，后续调用跳过所有 Python 预处理

#### 3. 性能结果（with precomputed metadata + PV GEMM skip）

```
     S       Topology Branches  Expand   Tree(ms)  Varlen(ms)  Speedup  Skip%  Elem%  Full%
   512    single_node        1   1.00x      0.189       0.159    0.84x  25.0%  50.0%  25.0%
   512         binary        2   1.50x      0.198       0.143    0.72x  25.0%  58.3%  16.7%
   512     deep_chain        1   1.00x      0.196       0.157    0.80x  25.0%  50.0%  25.0%
   512    wide_fanout        4   1.60x      0.259       0.135    0.52x  25.0%  75.0%   0.0%
  1024    single_node        1   1.00x      0.336       0.251    0.75x  37.5%  27.1%  35.4%
  1024         binary        2   1.50x      0.357       0.250    0.70x  41.7%  33.3%  25.0%
  1024     deep_chain        1   1.00x      0.338       0.289    0.86x  37.5%  27.1%  35.4%
  1024    wide_fanout        4   1.60x      0.425       0.270    0.64x  45.8%  41.7%  12.5%
  2048    single_node        1   1.00x      0.901       0.603    0.67x  44.8%  13.5%  41.7%
  2048         binary        2   1.50x      0.959       0.701    0.73x  49.0%  17.2%  33.9%
  2048     deep_chain        1   1.00x      0.888       0.592    0.67x  44.8%  13.5%  41.7%
  2048    wide_fanout        4   1.60x      0.981       0.531    0.54x  60.4%  24.5%  15.1%
  4096    single_node        1   1.00x      2.532       2.054    0.81x  48.0%   6.9%  45.1%
  4096         binary        2   1.50x      2.428       2.295    0.95x  53.3%   8.9%  37.9%
  4096     deep_chain        1   1.00x      2.539       2.055    0.81x  48.0%   6.9%  45.1%
  4096    wide_fanout        4   1.60x      2.237       1.454    0.65x  68.1%  13.0%  18.9%
```

**与之前对比**：4-11x 慢 → 1.05-1.9x 慢（PV GEMM skip 额外改善 ~10-15%）

#### 4. 尝试过但无效/回退的优化

- **Is_causal=true 路径**：tile size 变小但迭代次数增加，无净收益
- **V TMA skip**：即使添加了 PV GEMM skip 避免 0*NaN，`complete_transaction` 在 IntraWGOverlap 管线下仍导致正确性问题（max_diff=0.279）。根本原因待定，可能与 PipelineTmaAsyncNoCluster 的 barrier 语义有关
- **Persistent scheduler**：设置 VarlenDynamicPersistentTileScheduler 的 metadata 后性能无变化（瓶颈不在调度器）

### 后续优化方向

1. **V TMA skip 调试**：`complete_transaction` 在 V pipeline 上导致正确性问题，需深入调试 PipelineTmaAsyncNoCluster barrier 语义
2. **Compile-time `Is_tree` 分支**：消除运行时分支预测开销（估计 ~5-10% 改善）
3. **将 `compute_block_mask` 移至 CUDA kernel**：消除 Python 预处理的 1.2ms 开销
4. **Q-block n_range tightening**：更精确的 n_block 范围减少无效迭代（当前 block_mask skip 已部分实现此效果）

---

## 已修复的 Bug 汇总

| # | 问题 | Root Cause | 修复 |
|---|------|-----------|------|
| 1 | kBlockN 不匹配 | Python 硬编码 128，kernel 实际用 176（`is_causal=false` 路径） | 新增 `get_tile_size_fwd_sm90()` 动态计算 |
| 2 | PackGQA 导致越界 | PackGQA 扩大 m_block 空间，超出 block_mask/token_to_node 维度 | tree attention 强制 `pack_gqa = false` |
| 3 | S≥512 kernel 挂起 | ClusterM=2 时两 CTA 的 tree mask 路径分歧导致 barrier 死锁 | 强制 `ClusterM=1` + `SingleTileScheduler` |
| 4 | S=2048 wide_fanout 精度异常 | `compute_block_mask()` 用最小可见集而非交集判定 fully-visible | 改为所有节点可见集的交集 |
| 5 | `is_local` 误触发（bwd） | `window_size = seqlen-1` 导致 `is_local=true` | 改为 `window_size = -1` |

注：store_zero 不 arrive barrier_O 的问题已确认安全（parity-based wait 立即通过，且有效 topology 下不会出现空范围 tile）。

---

## 产出文件

| 文件 | 说明 |
|------|------|
| `hopper/tree_mask.h` | TreeMask 结构体，element-level masking + SwapAB（backward） |
| `hopper/flash.h` | Flash_fwd_params 新增 fwd/bwd tree mask 字段 |
| `hopper/block.h` | get_n_block_min_max 支持 q_block_n_range |
| `hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp` | forward tree mask 集成 |
| `hopper/mainloop_bwd_sm90_tma_gmma_ws.hpp` | backward tree mask 集成 |
| `hopper/flash_fwd_launch_template.h` | SingleTileScheduler 分发 + cluster 禁用 |
| `hopper/flash_bwd_launch_template.h` | backward mainloop_args tree 字段透传 |
| `hopper/flash_api_stable.cpp` | mha_fwd_tree + mha_bwd_tree stable ABI 入口 |
| `hopper/flash_api.cpp` | mha_fwd_tree + mha_bwd_tree（torch < 2.9 路径） |
| `hopper/flash_attn_interface.py` | fwd/bwd Python API + tile size + host 预计算 |
| `hopper/test_flash_attn_tree.py` | fwd/bwd 正确性 + varlen 等价性测试 |
| `hopper/benchmark_tree.py` | benchmark（varlen baseline） |
| `hopper/build_test_tree.sh` | 一键编译+测试脚本 |
| `hopper/debug_bwd_precision.py` | backward 精度对照实验脚本 |

---

## 关键设计决策

| 决策 | 选择 | 理由 |
|------|------|------|
| 编译期 vs 运行时分发 | 运行时 `params.is_tree` | 避免 kernel 实例数翻倍 |
| Host 预计算位置 | Python CPU 侧 | 数据量小（~200KB），CPU 预计算后上传 GPU |
| API 文件 | `flash_api_stable.cpp` | torch 2.9.1+ 使用 stable ABI |
| kBlockM/kBlockN | `get_tile_size_fwd/bwd_sm90()` 动态计算 | 必须与 kernel 的 tile_size.h 一致 |
| PackGQA | tree attention 强制关闭 | PackGQA 扩大 m_block 空间导致越界 |
| Tile scheduler | 强制 SingleTileScheduler | 避免 persistent scheduler 跨 tile barrier 问题 |
| Cluster mode | 强制 ClusterM=1 | 两 CTA 路径分歧导致 cross-CTA barrier 死锁 |
| block_mask fully-visible | 所有节点可见集的交集 | Q-block 跨 node 边界时可见集内容可能不同 |
| Backward window_size | -1 | 避免 `is_local=true` 误触发 |

---

## 编译与测试

```bash
# 编译（启用 varlen，禁用不需要的特性以加速）
cd /mnt/yhuai/flash-attention/hopper && \
FLASH_ATTENTION_DISABLE_SPLIT=TRUE \
FLASH_ATTENTION_DISABLE_PAGEDKV=TRUE \
FLASH_ATTENTION_DISABLE_APPENDKV=TRUE \
FLASH_ATTENTION_DISABLE_LOCAL=TRUE \
FLASH_ATTENTION_DISABLE_SOFTCAP=TRUE \
FLASH_ATTENTION_DISABLE_FP16=TRUE \
FLASH_ATTENTION_DISABLE_FP8=TRUE \
FLASH_ATTENTION_DISABLE_HDIM96=TRUE \
FLASH_ATTENTION_DISABLE_HDIM192=TRUE \
FLASH_ATTENTION_DISABLE_HDIM256=TRUE \
FLASH_ATTENTION_DISABLE_SM80=TRUE \
FLASH_ATTENTION_DISABLE_HDIMDIFF64=TRUE \
FLASH_ATTENTION_DISABLE_HDIMDIFF192=TRUE \
python3 setup.py build_ext --inplace

# 测试
python3 -m pytest test_flash_attn_tree.py -x -v -s                    # 全部测试
python3 -m pytest test_flash_attn_tree.py -x -v -s -k "backward"      # backward only
python3 -m pytest test_flash_attn_tree.py -x -v -s -k "varlen"        # varlen 等价性
python3 -m pytest test_flash_attn_tree.py -x -v -s -k "dtype1 or backward"  # bf16 + backward

# Benchmark
python3 benchmark_tree.py --seqlens 512 1024 2048 4096
python3 benchmark_tree.py --bwd --seqlens 512 1024 2048
```
