# 开发者 B 任务书：CUDA kernel 侧

**职责**：修改 Flash Attention v3 kernel，支持 tree mask 的 forward 和 backward。

**FA v3 仓库位置**：`/mnt/yhuai/flash-attention`（从 `https://github.com/Dao-AILab/flash-attention` clone）

**必读文档**（按优先级）：
1. `shared_prefix_mask_design.md` — **核心参考**，§3-§6 有完整的 kernel 修改方案，含 C++ 代码
2. `tree_topology_spec.md` — TreeTopology 接口契约，§1-§2 定义了 kernel 要消费的输入格式
3. `current_state.md` — 已完成的工作和整体计划

---

## 任务一：Phase 2b — CUDA forward kernel ✅ 全部通过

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
- 设计决策：避免 `Is_tree` 模板参数导致 kernel 实例数翻倍

#### 4. `mainloop_fwd_sm90_tma_gmma_ws.hpp`: 集成 tree mask 路径 ✅
- 新增 `#include "tree_mask.h"`
- 构造 `TreeMask` 对象（`[[maybe_unused]]`，仅 `params.is_tree` 时生效）
- IntraWGOverlap 和 non-IntraWGOverlap **两条路径**都增加了 `params.is_tree` 运行时分支
- 按 `block_mask` 值做三路分发：skip(0, 设 -inf) / element_mask(1) / no_mask(2)
- 三处 `get_n_block_min_max` 调用均传入 `params.q_block_n_range`
- 三处 early-return 均增加 `params.is_tree` 运行时检查
- **已提交**：`Arguments` 和 `Params` 两个结构体的 tree 字段，`to_underlying_arguments` 透传

#### 5. `flash_api_stable.cpp`: Python → C++ 参数传递 ✅
- **重要**：本项目使用 torch 2.9.1+，走 `flash_api_stable.cpp`（stable ABI），**不是** `flash_api.cpp`
- `mha_fwd_tree()` + boxed wrapper + schema/impl 注册
- `params.pack_gqa = false`（见下方已修复 bug #2）

#### 6. `hopper/flash_attn_interface.py`: 新增 Python API ✅
- `get_tile_size_fwd_sm90()`: 复制 `tile_size.h` 的 tile size 逻辑到 Python 侧（**bug #1 修复**）
- `compute_node_attn_ranges()`: 预计算每个 node 的可见区间
- `compute_token_to_node()`: 展开 token→node 映射
- `compute_block_mask()`: 计算 block-level mask 和 per-Q-block K-block 范围
- `flash_attn_tree_func()`: Python 入口，调用 `get_tile_size_fwd_sm90` 获取正确 tile size 后做 host 端预计算

#### 7. `hopper/flash_fwd_launch_template.h`: scheduler 分发 + cluster 禁用 ✅
- `mainloop_args` 构造中追加 tree 字段，按 `Arguments` struct 的字段顺序
- 新增 `KernelTag` 结构体和 `AttnKernelSingleTile` 类型，支持运行时 scheduler 分发
- `params.is_tree` 时强制使用 `SingleTileScheduler`（避免 persistent scheduler 同步问题）
- **CLUSTER_SWITCH 条件**增加 `!params.is_tree`，tree attention 强制 ClusterM=1（**bug #3 修复**）

#### 8. Forward 正确性测试 ✅ 15/15 bf16 全部通过
- **测试文件**：`hopper/test_flash_attn_tree.py`
- Ground truth：从 TreeTopology 生成 `[S,S]` dense mask，float32 手算 `QK^T → mask → softmax → V`
- `build_dense_tree_mask` 已优化为向量化实现（不再用 O(S²) Python 循环）
- 参数化：`(S=128, S=512, S=2048)` × `(单节点, 二叉, 深链, 宽扇出)` × `(bf16)`
- 额外测试：single_node vs causal、MQA、hdim64
- 所有测试 max_diff ≤ 0.016，符合 bf16 精度预期

#### 9. 自动化工具 ✅
- `hopper/build_test_tree.sh`: 一键编译+测试脚本（`--test-only`/`--build-only`/`-k` 过滤）
- `.claude/commands/build-test-tree.md`: Claude Code 自定义 slash command
- `.claude/settings.local.json`: 宽松权限配置，覆盖编译-测试循环

### ✅ 已修复的 Bug

#### Bug #1: kBlockN 不匹配（已修复）
- **问题**：Python 侧 `compute_block_mask()` 硬编码 `kBlockM=128, kBlockN=128`，但 kernel 实际 tile size 取决于 `is_causal`/`head_dim`。Tree attention 设 `is_causal=false`，导致 hdim=128 时 kernel 用 kBlockN=176，而 Python 用 128。
- **修复**：在 `flash_attn_interface.py` 新增 `get_tile_size_fwd_sm90()` 函数，复制 `tile_size.h` 逻辑。`flash_attn_tree_func()` 调用此函数获取正确 kBlockM/kBlockN 传给 `compute_block_mask()`。
- **验证**：S=128 bf16 全 topology 通过。

#### Bug #2: PackGQA 导致 CUDA launch failure（已修复）
- **问题**：`params.pack_gqa = num_heads != num_heads_k` 对 GQA 场景开启 PackGQA。PackGQA 将 Q heads 打包进 seqlen 维度，导致 `m_block` 索引空间扩大（= seqlen × heads_per_kv_group / kBlockM），超出 Python 侧计算的 `block_mask` 和 `q_block_n_range` 的维度。`TreeMask::apply()` 中 `token_to_node_ptr[row_global]` 也会越界。
- **修复**：`flash_api_stable.cpp` 中设 `params.pack_gqa = false`。GQA 仍可正确工作，只是不做 head packing 优化。
- **验证**：S=128 bf16 GQA/MQA 测试通过。

#### Bug #3: ClusterM=2 导致 S>=512 kernel 挂起（已修复）
- **问题**：`CLUSTER_SWITCH` 条件 `ceil_div(seqlen_q, kBlockM) % 2 == 0` 在 S=512 时为 true（4 blocks），启用 ClusterM=2。Cluster 模式下两个 CTA 通过 multicast TMA + cross-CTA barrier 协作，tree mask 的运行时分支导致两个 CTA 执行路径不一致，触发 barrier 死锁。S=128 不受影响（1 block，条件为 false）。
- **修复**：`CLUSTER_SWITCH` 条件前增加 `!params.is_tree &&`，tree attention 强制 ClusterM=1。同时强制使用 `SingleTileScheduler` 绕过 persistent scheduler 同步问题。
- **验证**：S=128/512/2048 bf16 全 topology 通过。

#### Bug #4: block_mask fully-visible 判定错误导致 S=2048 wide_fanout 精度异常（已修复）
- **问题**：`compute_block_mask()` 中判定 K-block 是否 "fully visible"（value=2, 免 element mask）时有两个缺陷：
  1. 使用 "最小可见集"（`min_visible`）而非"所有节点可见集的交集"（`common_visible`）。当 Q-block 跨越 node 边界（包含不同 node 的 token）时，两个 node 可能可见集大小相同但内容不同（如 node 1 看到 {0..817}，node 2 看到 {0..408, 818..1226}），导致用 node 1 的可见集错误地将 sibling 区间标为 fully visible。
  2. `elif all_vis and k_start < q_start` 条件过于宽松，只要求 K-block 起始在 Q-block 之前就标为 fully visible，但 K-block 可能延伸超过 Q-block 起始行的 causal 限制。
- **修复**：将 `min_visible` 改为所有节点可见集的**交集** `common_visible`；删除错误的 `elif` 分支，仅保留严格条件 `k_end <= q_start + 1`（即所有 K 列 ≤ Q 首行，无需 causal masking）。
- **验证**：S=2048 wide_fanout bf16 max_diff 从 0.31 降至 0.008，全部 15 测试通过。

### ✅ 已排查确认安全的潜在问题

#### store_zero 未 arrive barrier_O（确认安全）
- **场景**：当 tree attention Q-block 的 K-block 范围为空时，consumer 走 `store_zero()` 路径，不会 arrive `barrier_O`。
- **分析**：`ClusterBarrier` 使用 parity 语义（基于 `mbarrier.try_wait.parity` PTX 指令）。`wait(phase)` 在 `current_parity == phase` 时阻塞，在 `current_parity ≠ phase` 时立即通过。空范围 tile 不推进 `work_idx`，因此 `load_tail()` 中的 `wait((work_idx+1)%2)` 仍能立即通过。K/V pipeline stages 也未被 producer 或 consumer 触碰，`producer_tail()` 看到的是初始状态。
- **结论**：无需修改。且在有效 tree topology 下，每个 Q-block 至少包含自身节点的 token，空范围实际不会发生。

---

## 任务二：Phase 3 — CUDA backward kernel ⏳ 待开始

### 1. 扩展 backward mainloop

- backward 使用与 forward 相同的 `node_ranges` / `block_mask`
- dK/dV 路径需要转置 block_mask：`block_mask_t = block_mask.T.contiguous()`
- 原理见 `shared_prefix_mask_design.md` §5

### 2. Backward 数值正确性测试

- 对 q/k/v 开 `requires_grad`，forward 用 `flash_attn_tree_func`，backward 得到 dq/dk/dv
- 对比 oracle 的 dense mask SDPA backward，`allclose(atol=1e-2 for bf16)`

---

## 任务三：Phase 5 — 性能优化 ⏳ 待开始

1. **Producer 端 block 跳过** — 修改 producer warp 逻辑，`block_mask=0` 时不发起 TMA load
2. **Q-block 同 node 快速路径** — warp 内 `__shfl_sync` 广播 node_id，避免重复 ranges 加载
3. **重新评估 persistent scheduler** — 当前 tree attention 强制 SingleTileScheduler，验证是否可在 persistent scheduler 下安全运行（需仔细处理 barrier_O parity 在跨 tile 间的正确性）
4. **重新评估 ClusterM=2** — 当前强制 ClusterM=1，验证是否可通过同步修复支持 cluster
5. **Benchmark** — 对比 baseline（独立序列 varlen），验证加速比与理论值（`shared_prefix_mask_design.md` §8.3）吻合

---

## 产出文件

| 文件 | 状态 | 说明 |
|------|------|------|
| `hopper/tree_mask.h` | ✅ 新建 (committed) | TreeMask 结构体，element-level masking |
| `hopper/flash.h` | ✅ 修改 (committed) | Flash_fwd_params 新增 9 个 tree mask 字段 |
| `hopper/block.h` | ✅ 修改 (committed) | get_n_block_min_max 支持 q_block_n_range |
| `hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp` | ✅ 修改 (committed) | mma 逻辑 + Arguments/Params struct 字段 |
| `hopper/flash_fwd_launch_template.h` | ✅ 修改 (本次提交) | SingleTileScheduler 分发 + cluster 禁用 |
| `hopper/flash_api.cpp` | ✅ 修改 (committed) | mha_fwd_tree C++ 入口（torch < 2.9 路径） |
| `hopper/flash_api_stable.cpp` | ✅ 修改 (committed) | mha_fwd_tree stable ABI 入口 + pack_gqa=false |
| `hopper/flash_attn_interface.py` | ✅ 修改 (本次提交) | block_mask fully-visible 修复 + get_tile_size_fwd_sm90 |
| `hopper/test_flash_attn_tree.py` | ✅ 新建 (committed) | forward 正确性测试（向量化 reference） |
| `hopper/build_test_tree.sh` | ✅ 新建 (committed) | 一键编译+测试脚本 |
| `hopper/flash_bwd.h` | ⏳ 待修改 | backward params |
| `hopper/mainloop_bwd_sm90_*.hpp` | ⏳ 待修改 | backward tree mask |

## 关键设计决策记录

| 决策 | 选择 | 理由 |
|------|------|------|
| 编译期 vs 运行时分发 | **运行时** (`params.is_tree`) | 避免 `Is_tree` 模板参数导致 kernel 实例数翻倍，减少编译时间 |
| block_mask=0 处理 | **consumer 端设 -inf** | 初版简单可靠；producer 端跳过 TMA load 留给 Phase 5 优化 |
| Host 预计算位置 | **Python CPU 侧** | node_ranges/block_mask 数据量小（~200KB），CPU 预计算后上传 GPU |
| TreeMask 构造 | **始终构造，`[[maybe_unused]]`** | 避免条件编译，运行时 `params.is_tree` 控制是否实际使用 |
| API 文件选择 | **flash_api_stable.cpp** | torch 2.9.1+ 使用 stable ABI，flash_api.cpp 不被链接 |
| kBlockM/kBlockN | **Python 侧 `get_tile_size_fwd_sm90` 动态计算** | 必须与 kernel 的 tile_size.h 一致，不能硬编码 |
| PackGQA | **tree attention 强制关闭** | PackGQA 扩大 m_block 空间导致 block_mask/token_to_node 越界 |
| Tile scheduler | **tree attention 强制 SingleTileScheduler** | 避免 persistent scheduler 跨 tile barrier 同步复杂性 |
| Cluster mode | **tree attention 强制 ClusterM=1** | 两个 CTA 的 tree mask 运行时分支导致 cross-CTA barrier 死锁 |
| block_mask fully-visible | **所有节点可见集的交集** | Q-block 跨 node 边界时，不同 node 可见集可能大小相同但内容不同 |
