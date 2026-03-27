# Tree Attention 优化经验与教训

后续性能优化时参考本文档，避免重复踩坑。

## 成功的优化

### 1. Consumer 端 compute skip（bm==0）— 效果最大

**Forward**：对 bm==0 块跳过 QK GEMM、softmax、P 转换，仅维护 pipeline sync。

关键约束：
- Pipeline sync（consumer_wait/release 对 K 和 V）**必须始终执行**，否则 producer 端死锁
- Warp scheduler barrier（sync/arrive）必须保持平衡
- `warpgroup_wait` 计数：skip 时用 `<0>` 而非 `<1>`
- `scores_scale` 必须设为 1.0f（否则影响 RescaleOBeforeGemm 路径的后续迭代）

**Backward**：跳过全部 5 个 GEMM（QK, dP, dV, dQ, dK）。

关键约束（`dQacc_use_TMA` 路径）：
- Consumer skip 时必须：sync `dQEmptyWG1` → arrive `dQFullWG1`（不写 sdQ 数据）
- WG0 Producer skip 时必须：sync `dQFullWG1` → 跳过 TMA reduce-add → arrive `dQEmptyWG1`
- PdS barrier 是自包含的 rendezvous（arrive+wait+reset），跳过整个 step 不影响后续

### 2. PV GEMM skip（Forward only）

通过 `prev_p_is_zero` 标记追踪上一块是否被跳过。bm==0 → scores 全 -inf → softmax 后 P 全零 → 下一块可跳过 `P * V` GEMM（`0 * V = 0`）。

结合 V TMA skip（见下）后，PV GEMM skip 确保了 smem 中残留的旧数据永远不会被读取。

### 2b. V TMA skip（Forward only）

bm==0 时跳过 V 的 TMA 加载，通过 `complete_transaction` 满足 pipeline barrier。由于 PV GEMM skip 保证 P==0 时不会读取 V smem，无需 zero-fill。

关键陷阱：IntraWGOverlap 路径（`KV_Same_Iter=false`）中 `paged_kv_manager.get_indices_for_V_TMA()` 是**有状态的**——它返回 prev 索引并将 prev 更新为 current。V TMA skip 时**必须仍然调用此函数**以推进状态，否则下一个非 skip 的 V load 会使用错误的 block 索引。K TMA skip 无此问题，因为 `get_indices_for_K_TMA()` 是无状态的。

### 3. bm==3 causal-only 快速路径

当 K-block 内所有 token 对所有 Q node 可见（仅有 causal 边界）时，跳过 `load_node_ranges()`（全局内存访问）和 `is_visible()`（多区间遍历），只做 `col > row` 检查。

Python 侧 `compute_block_mask()` 预计算 bm==3 分类。

### 4. `is_visible()` 排序区间早退

区间按 start 排序，`k_pos < range.start` 时立即返回 false。

### 5. Forward 使用 causal tile size

设 `is_causal=true` 获得 kBlockN=128（优于 non-causal 的 176）。安全性：tree mask 路径（`if params.is_tree`）和 causal 路径运行时互斥，`q_block_n_range` 检查在 `block.h` 中优先于 causal range 计算。

### 6. Backward 元数据预计算

`precompute_tree_metadata()` 一次计算 fwd+bwd 的 block_mask 和 range 数据，避免每次 backward 调用重复计算。

### 7. Backward 4→3 branch dispatch

将 bm==1（full tree mask）和 bm==3（causal-only）合并到一个 `tree_any_mask_fn` lambda 中，运行时通过 `get_block_mask_value()` 区分。减少 `bwd_step` 模板实例化数（3→2），降低 icache 压力。

与 Forward 已有的做法一致（Forward 也将 bm==1 和 bm==3 合并为 `tree_any_mask_fn`）。

**结果**：长序列（131k-262k）稳定 1-2% 收益（262k 80%: 3.42x→3.46x），短序列持平。

**关键区别**：这里合并的是 bm==1 和 bm==3（两者都需要 mask，只是 mask 复杂度不同），不影响 `check_inf` 模板参数。之前失败的 3→2 branch 是将 bm==2（no mask, `check_inf=false`）合并进来，导致所有块走 `check_inf=true` 路径。

## 失败的尝试

### `#pragma unroll 4`（已回退）

**假设**：`kMaxTreeDepth=32` 完全展开在 `is_visible()` 和 `load_node_ranges()` 中生成大量指令，占用指令缓存。减少到 `unroll 4` + 动态循环应可改善。

**结果**：wide_fanout 略有改善，但 single_node 和 deep_chain 严重恶化（S=2048 single_node: 0.807→1.121ms）。

**教训**：GPU 编译器在完全展开时能做更好的寄存器分配和分支消除。不要轻易限制展开因子。

### Persistent scheduler

QueryEmpty NamedBarrier 在空 tile 下有状态不一致风险，且 tree attention batch_size=1 收益有限。

### ClusterM=2

两个 CTA 的 block_mask 值不同导致执行路径分歧，cross-CTA barrier 死锁。这是架构性约束，无法简单修复。

### Forward 3→2 branch dispatch（已回退）

**假设**：将 bm==2（fully visible）合并到统一的 mask 函数中，减少 `fwd_step`/`bwd_step` 模板实例化数，降低 icache 压力。

**结果**：Forward 约 4% 回退，Backward 从 3.94x 降至 2.16x。原因是合并后 bm==2 块被迫使用 `check_inf=true` 的 softmax 路径，额外的 inf 检查开销远大于 icache 节省。

**教训**：`check_inf` 是编译期分支（模板参数），合并意味着所有块都走最慢路径。dispatch 分支数优化的前提是各分支的计算开销差异不大。

### Backward Q/dO TMA skip（已回退）

**假设**：bm==0 时 consumer 跳过所有 GEMM，Q/dO/LSE/dPsum 数据不被读取，可用 `complete_transaction` 满足 barrier 而跳过实际 TMA 加载（类似 forward 的 K/V TMA skip）。

**结果**：所有配置约 1-2% 回退（65536 80%: 3.12x→3.07x，131072 80%: 3.35x→3.32x）。

**教训**：backward producer warp 中增加的 `block_mask` 全局内存读取和分支判断开销大于节省的 TMA 带宽。与 forward 不同，backward 的 Q/dO 每个 m_block 迭代各只有一次 TMA（forward 的 K/V 也是，但 forward producer 是独立的且计算量更轻）。TMA skip 优化的前提是节省的带宽显著大于引入的控制流开销。

## 未实施的优化方向

1. ~~V TMA skip + zero-fill~~ — **已实施**（无需 zero-fill，PV GEMM skip 足以保证正确性）
2. ~~PackGQA 支持~~ — **已实施**
3. ~~3-branch → 2-branch dispatch~~ — **已验证不可行**（check_inf 开销）
4. ~~Backward Q/dO TMA skip~~ — **已验证不可行**（producer 分支开销 > TMA 带宽节省）

## 性能调优原则（从本项目总结）

- **Block-level skip 优先于 element-level 优化**：compute skip 带来 5-15x 改进，element-level 优化（排序早退等）只有边际收益
- **Pipeline/barrier 同步是 skip 优化的核心难点**：每次跳过计算都必须验证所有同步原语保持平衡
- **Dispatch 分支数影响 icache**：4-branch 导致 S=4096 回退，合并为 3-branch 修复。新增分支前先测长序列
- **Tile size 对性能影响显著**：forward 切换到 causal tile size 后 kBlockN 从 176→128，直接影响内存流量和迭代次数
- **Backward 和 Forward 的 tile size 策略可以不同**：bwd 用 non-causal（kBlockM=80 > causal 的 64）更优
