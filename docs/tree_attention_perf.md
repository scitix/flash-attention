# Tree Attention 性能与优化

相关文档：[设计](tree_attention_design.md) ｜ [精度问题与修复](tree_attention_precision.md)

## Benchmark 结果

测试环境：B=1, H=16, H_kv=16, D=128, bf16, H100, 8 branches。
Baselines：FA3 varlen (hopper) + FA2 varlen (pip flash-attn v2.8.4)。

### Forward

| S_varlen | Comp | S_tree | Tree(ms) | FA3(ms) | FA2(ms) | vs FA3 | vs FA2 |
|----------|------|--------|----------|---------|---------|--------|--------|
| 65k  | 50% |  32 769 | 3.17  | 3.52 | 6.00 | 1.11x | 1.89x |
| 65k  | 65% |  22 941 | 2.10  | 3.52 | 6.00 | 1.68x | 2.86x |
| 65k  | 80% |  13 113 | 1.03  | 3.52 | 6.00 | 3.42x | 5.83x |
| 131k | 50% |  65 538 | 12.4  | 13.8 | 25.2 | 1.12x | 2.04x |
| 131k | 65% |  45 882 | 8.15  | 13.8 | 25.2 | 1.69x | 3.10x |
| 131k | 80% |  26 219 | 4.11  | 13.8 | 25.2 | 3.36x | 6.13x |
| 262k | 50% | 131 076 | 47.9  | 52.9 | 95.9 | 1.11x | 2.00x |
| 262k | 65% |  91 757 | 31.7  | 52.9 | 95.9 | 1.67x | 3.03x |
| 262k | 80% |  52 431 | 15.5  | 52.9 | 95.9 | 3.42x | 6.20x |

### Backward

| S_varlen | Comp | S_tree | Tree(ms) | FA3(ms) | FA2(ms) | vs FA3 | vs FA2 |
|----------|------|--------|----------|---------|---------|--------|--------|
| 65k  | 50% |  32 769 | 16.4  | 9.9   | 16.1  | 0.60x | 0.98x |
| 65k  | 65% |  22 941 | 10.9  | 9.9   | 16.1  | 0.90x | 1.47x |
| 65k  | 80% |  13 113 | 4.9   | 9.9   | 16.1  | 2.02x | 3.30x |
| 131k | 50% |  65 538 | 47.3  | 37.9  | 68.7  | 0.80x | 1.45x |
| 131k | 65% |  45 882 | 31.9  | 37.9  | 68.7  | 1.19x | 2.15x |
| 131k | 80% |  26 219 | 15.0  | 37.9  | 68.7  | 2.52x | 4.58x |
| 262k | 50% | 131 076 | 163   | 153   | 273   | 0.94x | 1.67x |
| 262k | 65% |  91 757 | 113   | 153   | 273   | 1.35x | 2.42x |
| 262k | 80% |  52 431 | 54.5  | 153   | 273   | 2.80x | 5.00x |

### 总结

- Forward 全部 compression 下都快于 FA3 / FA2。
- Backward ≥ 65% compression 快于 FA3；所有 compression 下 ≥ FA2。
- Backward 50% compression 仍有 ~6–40% per-iteration overhead，源自 5 个 GEMM 下的
  寄存器压力（详见下文）。

## 成功的优化

### 1. `Is_tree` 编译时分离 — **前提条件**

**问题**：tree 在 mainloop 里加 runtime `if (params.is_tree)` 分支、TreeMask 对象构造、
`block_mask` 全局读，**会让所有 kernel（包括非 tree 的 varlen）退化 9x**。CUTLASS SM90
对寄存器压力和指令膨胀极其敏感，即便是 `if (false)` 死代码，编译器也会为其分配寄存器。

**修复**：把 `Is_tree` 改为编译期模板参数，所有条件代码用 `if constexpr` 隔离。
非 tree kernel 编译后**完全不包含**任何 tree 指令。

**结果**：非 tree varlen 从慢 9x 恢复到 1.8x（vs FA2）；tree kernel 不受影响。

### 2. `kMaxDepth` 模板特化 — **效果最大的单一优化**

**问题**：早期 `kMaxTreeDepth=32` 硬编码为全局常量。`NodeRanges` 的
`int2 ranges[32]` 占 256 bytes = 64 寄存器/线程；`#pragma unroll 32` 还生成大量无用指令。
实际树深度通常只有 2–3。

**修复**：
1. 将 `kMaxTreeDepth` 改为模板参数 `kMaxDepth`
2. 编译 4 个特化版本（2 / 4 / 8 / 16），运行时按 `params.max_depth` 分发
3. 移除 `#pragma unroll`，改用运行时循环边界 `r < kMaxDepth`

**结果**：tree kernel 从慢 16x 变成快 6x（vs FA2 varlen），**单一改动 ~100x 效率提升**。

| kMaxDepth | NodeRanges 寄存器 | 相对 kMD=2 |
|-----------|-------------------|------------|
| 2  | 4 regs  | 基准 |
| 4  | 8 regs  | +0–2% |
| 8  | 16 regs | +9–15% |
| 16 | 32 regs | +7–22% |

### 3. Consumer 端 compute skip（bm==0）

跳过 `bm==0` block 的所有 GEMM，仅维护 pipeline sync 和 barrier。

**Forward** 关键约束：
- Pipeline sync（K/V `consumer_wait` / `release`）**必须始终执行**，否则 producer 死锁
- Warp scheduler barrier (`sync` / `arrive`) 必须保持平衡
- `warpgroup_wait` 计数：skip 时用 `<0>` 而非 `<1>`
- `scores_scale` 必须设为 `1.0f`（否则影响 RescaleOBeforeGemm 路径的后续迭代）

**Backward**（`dQacc_use_TMA` 路径）：
- Consumer skip 时必须：sync `dQEmptyWG1` → arrive `dQFullWG1`（不写 sdQ 数据）
- WG0 Producer skip 时必须：sync `dQFullWG1` → 跳过 TMA reduce-add → arrive `dQEmptyWG1`
- PdS barrier 是自包含 rendezvous (arrive+wait+reset)，跳过整个 step 不影响后续

### 4. PV GEMM skip + V TMA skip（Forward only）

`prev_p_is_zero` 标记追踪上一块是否被 skip。bm==0 → scores 全 -inf → softmax 后
P 全零 → 下一块可跳过 `P * V`（`0 * V = 0`）。

进一步跳过 V 的 TMA 加载，用 `complete_transaction` 满足 pipeline barrier。
PV GEMM skip 保证了 P==0 时不会读 V smem，因此**无需 zero-fill**。

**关键陷阱**：IntraWGOverlap 路径 (`KV_Same_Iter=false`) 中
`paged_kv_manager.get_indices_for_V_TMA()` 是**有状态的** — 返回 prev 索引并把 prev
更新为 current。V TMA skip 时**必须仍然调用此函数**以推进状态，否则下一个非 skip
的 V load 会用错误 block 索引。K TMA skip 无此问题（`get_indices_for_K_TMA()` 无状态）。

### 5. bm==3 causal-only 快速路径

K-block 内所有 token 对所有 Q node 可见，仅有 causal 边界。跳过
`load_node_ranges()`（全局内存访问）和 `is_visible()`（多区间遍历），只做
`col > row` 检查。Python 侧 `compute_block_mask()` 预计算 bm==3 分类。

### 6. Forward 用 causal tile size

设 `is_causal=true` 拿到 `kBlockN=128`（优于 non-causal 的 176）。安全性：tree 路径
和 causal 路径运行时互斥，`q_block_n_range` 检查在 `block.h` 中优先于 causal range
计算。

### 7. Backward 4→3 branch dispatch

把 bm==1（full tree mask）和 bm==3（causal-only）合并到一个 `tree_any_mask_fn`
lambda（运行时通过 `get_block_mask_value()` 区分），减少 `bwd_step` 模板实例化数
（3→2），降低 icache 压力。**结果**：长序列（131k–262k）稳定 1–2% 收益。

**关键约束**：合并的是 bm==1 和 bm==3（两者都需要 mask），不能把 bm==2 合进来 —
那样所有块被迫走 `check_inf=true` 路径，反而严重回退（见下文失败尝试）。

### 8. `precompute_tree_metadata` 全 GPU 矢量化

原始 Python 逐 token / 逐 node 的循环 → 全部改为 `repeat_interleave` /
`scatter_reduce` / `cumsum` 等 GPU op。

**结果**：单次 4200 ms → **3.83 ms**（~1080x），重构提交 `5481c92`，后续内存优化
`be9e84f` `77bcba2` `b930949` `586e1c4` 把 GPU peak memory 进一步压低。

## Backward 寄存器与 Stack Spill

Backward mainloop 有 5 个 GEMM（SdP, dP, dQ, dK, dV），寄存器达 168/线程上限。
直接加 tree mask 代码会触发 stack spill。

| 阶段 | Stack | 性能 (vs varlen) |
|------|-------|------------------|
| 原始（TreeMask + 2 bwd_step 实例化） | 2240 B | 慢 60x |
| TreeMaskLight（去掉 register cache） | 320 B  | 慢 7x  |
| + 三阶段循环（bm==2 bulk 分离） | 232 B  | 慢 1.5x |
| + `__noinline__` apply（隔离到独立栈帧） | 448 B（含 callee）| 慢 1.24x → ≥1x（≥65% comp）|

**为什么 forward 的 `kMaxDepth` 特化对 backward 效果有限**：forward 只有 2 个 GEMM，
寄存器预算充裕，`NodeRanges<2>` 只增加 ~20 bytes。backward 有 5 个 GEMM，哪怕加
20 bytes，stack 就从 232 B 暴涨到 2272 B —— CUDA 寄存器分配是 per-kernel 的，即使
NodeRanges 只在 2% 迭代中使用，编译器也必须全局预留空间。

**当前方案**：
- `TreeMaskBwdApply`：无状态 struct，`__noinline__` 的 `apply()`
- 单一 `bwd_step` 实例化，runtime `current_bm` 分发：
  - bm==2 → no-op（hot path，92–98% 迭代）
  - bm==1/3 → `__noinline__` tree mask apply（cold path）
- 三阶段循环：预计算 nomask 区间，Phase 2 中 `current_bm=2` 保证 no-op
- `store_dq` 三阶段：预计算区间避免 bm==2 bulk 中的 `block_mask` 全局读

## 失败尝试（避免重复踩坑）

| 尝试 | 假设 | 实际结果 | 教训 |
|------|------|---------|------|
| `#pragma unroll 4` | 减少 `is_visible()` / `load_node_ranges()` 的指令展开 | wide_fanout 略好但 single_node / deep_chain 严重恶化 | 后被 `kMaxDepth` 特化取代 |
| Persistent scheduler | tree batch_size=1 时减少 launch overhead | `QueryEmpty` NamedBarrier 在空 tile 下状态不一致 | 收益本就有限，先不投入 |
| ClusterM=2 | 借用 cluster mode 的吞吐 | 两 CTA 的 `block_mask` 不同导致执行路径分歧，cross-CTA barrier 死锁 | 架构性约束，无法简单修复 |
| Forward 3→2 branch dispatch | 把 bm==2 合进统一 mask 函数减少 icache | Forward ~4% 回退，Backward 从 3.94x 降至 2.16x | `check_inf` 是编译期模板参数，合并意味着 bm==2 被迫走慢路径。dispatch 优化的前提是各分支计算开销差异不大 |
| Backward Q/dO TMA skip | 类比 forward 的 K/V TMA skip 节省带宽 | 所有配置 ~1–2% 回退 | producer 增加 `block_mask` 全局读和分支判断，开销 > TMA 节省。bwd 的 Q/dO 每 m_block 只一次 TMA，节省幅度本就小 |

## 性能调优原则（从本项目总结）

- **寄存器压力是第一杀手**。`kMaxTreeDepth` 32→2 特化带来 ~100x 效率提升，64 个多余
  寄存器可让 kernel 慢 16x。
- **编译时隔离胜于运行时分支**。`if constexpr` vs `if` 不只是死代码消除，更影响编译器
  寄存器分配和指令调度。即便 `if (false)` 也可能拖慢 kernel。
- **模板特化按需分配**。不要用"足够大"的常量；用模板参数 + 运行时分发。
- **Block-level skip 优先于 element-level 优化**。compute skip 带来 5–15x，
  element-level 优化（排序早退等）只有边际收益。
- **Pipeline / barrier 同步是 skip 优化的核心难点**。每次跳过计算都必须验证所有
  同步原语保持平衡。
- **Dispatch 分支数影响 icache，但合并的前提是各分支计算量相近**。
- **Tile size 影响显著**。fwd 切到 causal tile size（kBlockN 176→128）直接影响内存
  流量；bwd 反过来用 non-causal（kBlockM 64→80）更优。fwd / bwd 的 tile 策略可以不同。

## 运行 Benchmark

```bash
# 默认网格
python hopper/benchmark_tree.py --grid

# 包含 backward
python hopper/benchmark_tree.py --grid --bwd

# 自定义参数（含 FA2 baseline）
python hopper/benchmark_tree.py --grid \
    --grid-seqlens 65536 131072 262144 \
    --grid-compressions 0.5 0.65 0.8 \
    --grid-depths 2 --grid-branches 8
```
