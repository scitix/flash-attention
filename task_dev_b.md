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

### Benchmark 结果（优化前 baseline，vs varlen）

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

### 后续优化方向（已在任务五中实施）

见下方任务五。

---

## 任务五：Phase 7 — Forward 性能优化（第二轮）

### 目标

从初始 4-11x 慢于 varlen 优化到接近 varlen 性能。

### 优化 1：Consumer 端 compute skip（bm==0 最小路径）✅

**问题**：初始实现对 `block_mask==0` 的块仍然执行完整的 softmax、P 类型转换等，只是把 scores 设为 -inf。

**方案**：对 bm==0 块实施最小 skip 路径 `fwd_step_tree_skip`，仅执行必要的 pipeline sync（consumer_wait/release）和 warp scheduler barrier 操作，跳过 QK GEMM、softmax、P 转换。

**关键难点**：
- Pipeline sync（consumer_wait/release 对 K 和 V）必须始终执行，否则 producer 端死锁
- Warp scheduler barrier（sync/arrive）必须保持平衡
- `warpgroup_wait` 计数必须正确（skip 时用 `<0>` 而非 `<1>`）
- `scores_scale` 必须设为 1.0f（否则影响 RescaleOBeforeGemm 路径的后续迭代）

**PV GEMM skip**：通过 `prev_p_is_zero` 标记追踪上一个块是否被跳过。如果上一个块产出全零的 P（bm==0 →  scores 全 -inf → softmax 后 P 全零），则当前块也可以跳过 PV GEMM（因为 `0 * V = 0`）。

**效果**：4-11x → 1.2-2.2x vs varlen

### 优化 2：`is_visible()` 排序区间早退 ✅

**问题**：`is_visible()` 遍历所有 `num_ranges` 个区间，即使已经确定不可能匹配。

**方案**：利用区间按 start 排序的性质，当 `k_pos < ranges[r].x` 时立即返回 false（后续区间的 start 更大，不可能包含 k_pos）。

**代码**：
```cpp
CUTLASS_DEVICE
bool is_visible(int k_pos) const {
    #pragma unroll
    for (int r = 0; r < kMaxTreeDepth; ++r) {
        if (r >= cached_ranges.num_ranges) break;
        if (k_pos < cached_ranges.ranges[r].x) return false;  // sorted early exit
        if (k_pos < cached_ranges.ranges[r].y) return true;
    }
    return false;
}
```

### 优化 3：bm==3 Causal-only mask 分类 ✅

**问题**：很多 block_mask==1 的块实际上所有 K token 都在可见区间内，只需要因果性检查（`col > row`）。但仍然执行昂贵的 `is_visible()` + node range 加载。

**方案**：
1. Python 侧 `compute_block_mask()` 新增 bm==3 分类：当 K-block 内所有 token 都被所有 Q-block 内的 node 共同可见（`inter_full[kb]`），但存在因果性边界（`k_block_ends[kb] > q_start + 1`）时，标记为 bm==3
2. Kernel 侧 `tree_mask.h` 新增 `apply_causal_only()` 方法：只做 `col > row` 检查，无 `is_visible()` 或 node range 加载

**`apply_causal_only()` 关键区别**：
- 不调用 `load_node_ranges()`（节省全局内存访问）
- 不调用 `is_visible()`（节省 kMaxTreeDepth 次比较）
- 只做简单的 `col_global > row_global` 因果检查

**效果**：对 single_node topology，100% 的 element-mask 块转化为 causal-only（Caus% 列）

### 优化 4：合并 3-branch dispatch ✅

**问题**：最初将 bm==1 和 bm==3 作为独立分支（4-branch dispatch），导致 `fwd_step` lambda 多实例化一份，增大指令缓存压力，S=4096 出现性能回退。

**方案**：合并 bm==1 和 bm==3 为一个 `tree_any_mask_fn`，内部按运行时 bm 值选择 `apply_causal_only()` 或 `apply()`。最终 3-branch dispatch：

```cpp
if (bm == 0) {
    fwd_step_tree_skip(n_block, prev_p_is_zero);
    prev_p_is_zero = true;
} else if (bm == 2) {
    fwd_step(n_block, tree_no_mask_fn, cute::false_type{}, prev_p_is_zero);
    prev_p_is_zero = false;
} else {  // bm == 1 or 3
    fwd_step(n_block, tree_any_mask_fn, cute::true_type{}, prev_p_is_zero);
    prev_p_is_zero = false;
}
```

**效果**：修复 S=4096 回退，保持其他尺寸性能

### 失败尝试：`#pragma unroll 4`（已回退）❌

**假设**：`kMaxTreeDepth=32` 的 `#pragma unroll` 在 `is_visible()` 和 `load_node_ranges()` 中生成大量指令（32 次展开），占用指令缓存。减少到 `#pragma unroll 4`（覆盖 depth ≤ 4 的常见场景）+ 动态循环应可减轻。

**结果**：wide_fanout 略有改善，但 single_node 和 deep_chain 严重恶化（S=2048 single_node: 0.807→1.121ms）。推测 GPU 编译器在完全展开时能做更好的寄存器分配和分支消除。

**决策**：回退到 `#pragma unroll`（完全展开）。

### 新增 Benchmark topology：long_prefix ✅

**场景**：80% 共享前缀 + 4 条短分支（典型 agentic/multi-turn 场景），是 tree attention 最佳适用场景。

**特点**：大部分 K-block 可被 skip 或标记 fully-visible，tree attention 跳过大量冗余计算，而 varlen 需要为每个 branch 复制前缀。

### 最终 Benchmark 结果（优化后）

**Forward** — B=1, H=16, D=128, bf16, H100:

```
     S       Topology   Tree(ms)  Varlen(ms)  Speedup  Skip%  Elem%  Caus%  Full%
   512    single_node     0.151       0.158    1.05x   25.0%   0.0%  50.0%  25.0%
   512         binary     0.196       0.157    0.80x   25.0%  33.3%  25.0%  16.7%
   512     deep_chain     0.175       0.156    0.90x   25.0%  25.0%  25.0%  25.0%
   512    wide_fanout     0.237       0.141    0.60x   25.0%  75.0%   0.0%   0.0%
   512    long_prefix     0.176       0.269    1.53x   25.0%  16.7%  33.3%  25.0%
  1024    single_node     0.275       0.265    0.97x   37.5%   0.0%  27.1%  35.4%
  1024         binary     0.297       0.257    0.86x   41.7%  14.6%  18.8%  25.0%
  1024     deep_chain     0.276       0.262    0.95x   37.5%   8.3%  18.8%  35.4%
  1024    wide_fanout     0.368       0.269    0.73x   45.8%  33.3%   8.3%  12.5%
  1024    long_prefix     0.306       0.529    1.73x   37.5%  10.4%  18.8%  33.3%
  2048    single_node     0.807       0.594    0.74x   44.8%   0.0%  13.5%  41.7%
  2048         binary     0.831       0.701    0.84x   49.0%   5.7%  11.5%  33.9%
  2048     deep_chain     0.806       0.591    0.73x   44.8%   2.6%  10.9%  41.7%
  2048    wide_fanout     0.840       0.527    0.63x   60.4%  16.7%   7.8%  15.1%
  2048    long_prefix     0.880       1.646    1.87x   44.8%   4.2%  10.4%  40.6%
  4096    single_node     2.385       2.045    0.86x   48.0%   0.0%   6.9%  45.1%
  4096         binary     2.240       2.305    1.03x   53.3%   2.3%   6.5%  37.9%
  4096     deep_chain     2.385       2.046    0.86x   48.0%   0.5%   6.4%  45.1%
  4096    wide_fanout     1.928       1.446    0.75x   68.1%   7.8%   5.2%  18.9%
  4096    long_prefix     2.481       5.838    2.35x   48.7%   2.3%   5.6%  43.4%
```

**列说明**：
- Skip%: bm==0（完全跳过），Elem%: bm==1（完整树 mask），Caus%: bm==3（causal-only mask），Full%: bm==2（完全可见）

### 性能总结

| 场景 | 优化前 | 优化后 | 改进 |
|------|--------|--------|------|
| 整体 vs varlen | 4-11x 慢 | 0.6-2.4x | 5-15x 改进 |
| long_prefix（最佳场景） | N/A | 1.5-2.4x 快于 varlen | tree attention 显著优势 |
| single_node/deep_chain | ~7x 慢 | 0.7-1.05x | 接近 varlen |
| wide_fanout（最差场景） | ~7x 慢 | 0.6-0.75x | 仍慢但差距大幅缩小 |

**关键结论**：
1. long_prefix（80% 共享前缀）是 tree attention 的最佳场景，比 varlen 快 1.5-2.4x
2. 低分支拓扑（single_node, deep_chain）接近 varlen 性能
3. wide_fanout（75% element mask 块）是最差场景，element-level masking 开销仍然显著
4. 随序列长度增加，skip% 提高，tree attention 相对优势增大

### 剩余优化方向

1. ~~**Causal kernel 路径集成**~~：已在任务六中实施（forward）
2. ~~**V TMA skip (forward)**~~：已在 commit 4e1c27e 中实施。Backward 不适用（V 每个 n_block 只加载一次，`n_block_m_range` 已排除全零情况）
3. ~~**Backward 优化**~~：已在任务七中实施
4. ~~**PackGQA 支持**~~：已实施。Python 侧扩展 block_mask/q_block_n_range 到 packed 空间，kernel 侧 `to_seq_pos()` 转换

---

## 任务六：Phase 8 — Forward Causal Tile Size 优化 ✅

### 问题

Forward tree attention 使用 `is_causal=false`，导致 kBlockN=176（hdim=128）。改为 `is_causal=true` 可使 kBlockN=128，获得更优的 tile size。

**关键发现**：tree mask 路径（`if params.is_tree`）和 causal 路径（`else if constexpr Is_causal`）在运行时互斥，且 `q_block_n_range` 检查在 `block.h` 中优先于 causal range 计算。因此设置 `is_causal=true` 是安全的。

### 修改

1. **`flash_api_stable.cpp`** `mha_fwd_tree()`：`params.is_causal = true`，`window_size_right = 0`
2. **`flash_attn_interface.py`**：`precompute_tree_metadata()` 和 `flash_attn_tree_func()` 中 `get_tile_size_fwd_sm90(..., is_causal=True)`

### Grid Benchmark — Forward

**测试维度**：S_varlen=[64k, 128k, 256k], compression=[50%, 65%, 80%], depth=[2, 4, 6, 8, 10]

```
                                                    --- Forward ---
S_varlen  Comp%  Depth   Br  S_tree    Tree(ms)  Varlen(ms)  Speedup
   65536    50%    2-10    3   32768     100-102     142         1.40x
   65536    65%    2-10    4   22937      53-54      107         2.00x
   65536    80%    2-10    6   13107      19-20       73         3.70x
  131072    50%    2-10    3   65536     398         564         1.42x
  131072    65%    2-10    4   45875     209-210     422         2.01x
  131072    80%    2-10    6   26214      74-75      284         3.80x
  262144    50%    2-10    3  131072    1592        2241         1.41x
  262144    65%    2-10    4   91750     833        1681         2.02x
  262144    80%    2-10    6   52428     294-295    1127         3.82x
```

**Forward 性能总结**：

| Compression | Speedup vs Varlen |
|------------|-------------------|
| 50% | **1.40-1.42x** |
| 65% | **2.00-2.02x** |
| 80% | **3.70-3.82x** |

Depth 对性能无影响（block mask 分布一致）。Speedup 随序列长度略微增加。

---

## 任务七：Phase 9 — Backward 性能优化 ✅

### 问题

Backward kernel 存在两个性能瓶颈：
1. **bm==0 块无 compute skip**：执行完整 `bwd_step`（5 个 GEMM）+ scores=-inf，开销巨大
2. **无 bm==3 causal-only 快速路径**：所有非 fully-visible 块都走完整 element-level tree mask
3. **Python 侧元数据重复计算**：每次 backward 调用都重新计算 block_mask 和 n_block_m_range

**注意**：backward 不使用 `is_causal=true`，因为 causal tile size（kBlockM=64）小于非 causal（kBlockM=80），会增加迭代次数。

### 优化 1：bm==0 Compute Skip ✅

**Consumer 侧**（`mma()` 函数）：
- bm==0 时跳过全部 5 个 GEMM（QK, dP, dV, dQ, dK）
- 仅执行 pipeline consume/release（Q 和 dO）和 dQ TMA barrier handshake

**关键难点**：`dQacc_use_TMA` 路径下，WG0 producer 每个 m_block 都期望收到 `dQFullWG1` 信号。skip 时必须：
- Consumer: sync `dQEmptyWG1` → arrive `dQFullWG1`（不写 sdQ 数据）
- WG0 producer: sync `dQFullWG1` → 跳过 TMA reduce-add → arrive `dQEmptyWG1`

**WG0 Producer 侧**（`store_dq()` 函数）：
- 读取 `params.block_mask[m_block * num_k_blocks + n_block]`
- bm==0 时只做 barrier handshake，不执行 `SM90_BULK_REDUCE_ADD::copy`

**PdS barrier 安全性**：bwd_step 内的 `NamedBarrier::sync(PdS)` 是自包含的 rendezvous（arrive+wait+reset），跳过整个 step 不影响后续 step。

### 优化 2：bm==3 Causal-only 快速路径 ✅

- Forward 已有的 `apply_causal_only()`（`tree_mask.h`）直接复用
- 仅做 `col > row` 检查，省去 `load_node_ranges()` 全局内存访问和 `is_visible()` 多区间遍历

### 优化 3：Backward 元数据预计算 ✅

- `precompute_tree_metadata()` 新增 backward block_mask 和 n_block_m_range 计算
- `flash_attn_tree_bwd_func()` 新增 `tree_metadata` 参数，避免每次调用重复计算
- Benchmark 更新为使用预计算元数据

### Grid Benchmark — Backward

```
                                                    --- Backward ---
S_varlen  Comp%  Depth   Br  S_tree  TreeBwd(ms)  VarlenBwd(ms)  Speedup
   65536    50%    2-10    3   32768      216          318         1.47x
   65536    65%    2-10    4   22937      114-115      238         2.08x
   65536    80%    2-10    6   13107       41-42       161         3.85x
  131072    50%    2-10    3   65536      847-849     1257         1.48x
  131072    65%    2-10    4   45875      447-448      944         2.11x
  131072    80%    2-10    6   26214      160          635         3.97x
  262144    50%    2-10    3  131072     3362-3363    5012         1.49x
  262144    65%    2-10    4   91750     1771-1773    3758         2.12x
  262144    80%    2-10    6   52428      626-628     2513         4.01x
```

**Backward 性能总结**：

| Compression | Speedup vs Varlen |
|------------|-------------------|
| 50% | **1.47-1.49x** |
| 65% | **2.08-2.12x** |
| 80% | **3.85-4.01x** |

Forward 与 Backward 的 speedup 高度一致，均随 compression ratio 线性增长。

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
| `run_tree.sh` | 一键 build/test/bench 辅助脚本 |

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

统一使用 `run_tree.sh` 脚本（位于 `/mnt/yhuai/flash-attention/run_tree.sh`）：

```bash
# 查看 GPU 状态
/mnt/yhuai/flash-attention/run_tree.sh gpu

# 编译
/mnt/yhuai/flash-attention/run_tree.sh build

# 测试
/mnt/yhuai/flash-attention/run_tree.sh test-all                       # 全部测试
/mnt/yhuai/flash-attention/run_tree.sh test -k "backward"             # backward only
/mnt/yhuai/flash-attention/run_tree.sh test -k "varlen"               # varlen 等价性
/mnt/yhuai/flash-attention/run_tree.sh test -k "forward"              # forward only

# 编译 + 测试（一步到位）
/mnt/yhuai/flash-attention/run_tree.sh build-test                     # 编译 + 全部测试
/mnt/yhuai/flash-attention/run_tree.sh build-test-fwd                 # 编译 + forward 测试
/mnt/yhuai/flash-attention/run_tree.sh build-test-bwd                 # 编译 + backward 测试

# Benchmark（短序列，用于快速验证）
/mnt/yhuai/flash-attention/run_tree.sh bench --seqlens 512 1024 2048 4096
/mnt/yhuai/flash-attention/run_tree.sh bench --bwd --seqlens 512 1024 2048

# Grid Benchmark（三维度性能评估：序列长度 × 压缩比 × 树深度）
/mnt/yhuai/flash-attention/run_tree.sh bench-grid                          # forward 全网格
/mnt/yhuai/flash-attention/run_tree.sh bench-grid --bwd                    # backward 全网格
/mnt/yhuai/flash-attention/run_tree.sh bench-grid --grid-seqlens 65536 --grid-compressions 0.5 0.8 --grid-depths 2 6  # 快速子集
```
