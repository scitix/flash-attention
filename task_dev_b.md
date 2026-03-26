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

## 任务二：Phase 3 — CUDA backward kernel ✅ 全部通过

### 整体状态

所有 C++ 和 Python 代码修改已完成，编译通过，**9/9 bf16 backward 测试全部通过**。精度与原始 FA3 causal backward 一致（详见下方精度验证）。

### 已完成的修改

#### 1. `tree_mask.h`: 添加 SwapAB 模板参数 ✅
- backward 的 score GEMM 使用 `SdP_swapAB=true`，accumulator 布局是转置的
- 新增 `SwapAB_` 模板参数（默认 false，forward 兼容）
- `apply()` 方法使用 `Row`/`Col` constexpr 索引和 `convert_layout_acc_rowcol<SwapAB>` 正确处理转置
- 与 `Mask` 类的 SwapAB 处理方式保持一致

#### 2. `flash.h`: 新增 backward tree mask 字段 ✅
- `n_block_m_range`：per K-block 的 Q-block 范围 `[num_k_blocks, 2]`（backward 内循环优化）
- `num_m_blocks`：Q-block 总数
- `flash_api.cpp` 中也添加了默认初始化

#### 3. `mainloop_bwd_sm90_tma_gmma_ws.hpp`: 集成 tree mask ✅
- `#include "tree_mask.h"`
- `Arguments` 和 `Params` 两个 struct 新增 9 个 tree mask 字段
- `to_underlying_arguments` 透传 tree 字段
- **`load()` 方法**：`params.is_tree` 时从 `n_block_m_range` 读取 m_block 范围，替代 `get_m_block_min_max`；early-return 条件改为运行时检查
- **`mma()` 方法**：
  - 构造 `TreeMask<kBlockM, kBlockN, false, TiledMmaSdP, SdP_swapAB>` 对象（`[[maybe_unused]]`）
  - `params.is_tree` 时进入 tree mask 分支，block_mask 三路分发：skip(0, -inf) / element_mask(1) / no_mask(2)
  - 非 tree 路径保持原有 causal/local masking 逻辑不变
- **`store_dq()` 方法**：同 `load()`，tree 时用 `n_block_m_range`

#### 4. `flash_bwd_launch_template.h`: 传递 tree 参数 ✅
- `mainloop_args` 构造末尾追加 9 个 tree mask 字段

#### 5. `flash_api_stable.cpp`: 新增 `mha_bwd_tree` ✅
- `mha_bwd_tree()` 函数：batch=1, non-varlen, non-causal, tree mask 参数
- `boxed_mha_bwd_tree()` wrapper
- schema 注册 `"bwd_tree(...)"`，impl 注册 `&boxed_mha_bwd_tree`
- 关键设计：`window_size_left/right = -1`（避免触发 is_local），`pack_gqa = false`
- 输入：`dout, q, k, v, out, softmax_lse, node_ranges, node_num_ranges, token_to_node, block_mask, n_block_m_range, max_depth, num_nodes, dq?, dk?, dv?, softmax_scale?, softcap, deterministic`
- 输出：`(dq, dk, dv)`

#### 6. `flash_attn_interface.py`: 新增 backward Python API ✅
- `get_tile_size_bwd_sm90()`: 复制 backward tile size 逻辑（从 `flash_bwd_launch_template.h`）
- `compute_n_block_m_range()`: 从 block_mask 计算 per K-block 的 Q-block 范围
- `flash_attn_tree_bwd_func()`: Python 入口，host 端预计算 → GPU 上传 → 调用 `flash_attn_3_gpu.bwd_tree`

#### 7. `test_flash_attn_tree.py`: 新增 backward 测试 ✅
- `attention_bwd_ref_with_mask()`: float32 dense-mask reference backward（支持 GQA head contraction）
- `test_flash_attn_tree_backward`: 参数化 `(S=128,512) × (single_node,binary,deep_chain,wide_fanout) × bf16`
- `test_flash_attn_tree_backward_hdim64`: hdim=64 backward 测试
- 对比 dq/dk/dv，atol=0.05 for bf16（与 FA3 causal backward 精度一致，详见精度验证）

### ✅ 已修复的 Bug

#### Bug #5: `is_local` 误触��（已修复并验证）
- **问题**：`mha_bwd_tree` 中 `set_params_dgrad` 传入 `window_size_left = seqlen - 1, window_size_right = seqlen - 1`，导致 `set_params_fprop` 设 `params.is_local = true`。使用 `FLASH_ATTENTION_DISABLE_LOCAL=TRUE` 编译时触发 assert。
- **修复**：改为 `window_size_left = -1, window_size_right = -1`。`set_params_fprop` 会在内部将负值转为 `seqlen - 1`，且不会设 `is_local = true`。
- **验证**：编译+测试通过，9/9 backward ���试全部 PASSED。

### ✅ Backward 正确性测试结果 — 9/9 bf16 全部通过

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

### ✅ 精度验证：Tree backward vs FA3 原始 backward

通过对照实验（`debug_bwd_precision.py`）验证 tree attention backward 没有引入额外精度损失：

**实验 1：single_node tree vs FA3 causal（语义等价，同一 fp32 reference）**

| S | FA3 causal dq/dk/dv | Tree single_node dq/dk/dv | Direct diff |
|---|---------------------|---------------------------|-------------|
| 128 | 0.0099 / 0.0110 / 0.0167 | 0.0099 / 0.0110 / 0.0167 | 0 / 0 / 0 |
| 256 | 0.0075 / 0.0087 / 0.0155 | 0.0075 / 0.0091 / 0.0155 | 0.004 / 0.016 / 0.0005 |
| 512 | 0.0108 / 0.0099 / 0.0185 | 0.0108 / 0.0099 / 0.0185 | 0.002 / 0.008 / 0.001 |

结论：**Tree kernel 本身无额外精度损失**，与 FA3 causal 完全一致。

**实验 2：FA3 causal vs non-causal（解释为何 tree 看起来误差更大）**

| S | non-causal dv | causal dv | 倍数 |
|---|--------------|-----------|------|
| 128 | 0.004 | 0.017 | 4.0x |
| 256 | 0.003 | 0.018 | 6.9x |
| 512 | 0.002 | 0.019 | 10.3x |

结论：**causal masking 本身导致 3~10x 精度下降**（`-inf` 填充 + softmax 数值行为），这是 FA3 自身的特性，非 tree attention 引入。之前观察到的 "tree 误差比 FA3 大" 是因为错误地拿 non-causal 做对比基准。

### 设计说明：backward 与 forward 的关键区别

| 方面 | Forward | Backward |
|------|---------|----------|
| 外循环 | m_block (Q-block) | n_block (K-block) |
| 内循环 | n_block (K-block) | m_block (Q-block) |
| block 范围优化 | `q_block_n_range[m_block]` | `n_block_m_range[n_block]` |
| block_mask 访问 | `block_mask[m_block * num_k_blocks + n_block]` | 同左（block_mask 不需要转置，只是访问模式不同） |
| TreeMask SwapAB | `false` | `SdP_swapAB`（通常 `true`） |
| TreeMask::apply | 直接 `convert_layout_acc_rowcol` | `convert_layout_acc_rowcol<SwapAB>` + Row/Col 索引 |
| Scheduler | SingleTileScheduler | 复用现有 scheduler（非 tree 时 SingleTileBwdLPTScheduler） |

---

### 编译与测试命令

```bash
# Forward only（快速编译，~3-5min）
cd hopper && bash build_test_tree.sh

# Forward + Backward（去掉 DISABLE_BACKWARD，编译更久）
cd hopper && \
FLASH_ATTENTION_DISABLE_SPLIT=TRUE \
FLASH_ATTENTION_DISABLE_PAGEDKV=TRUE \
FLASH_ATTENTION_DISABLE_APPENDKV=TRUE \
FLASH_ATTENTION_DISABLE_LOCAL=TRUE \
FLASH_ATTENTION_DISABLE_SOFTCAP=TRUE \
FLASH_ATTENTION_DISABLE_FP16=TRUE \
FLASH_ATTENTION_DISABLE_FP8=TRUE \
FLASH_ATTENTION_DISABLE_VARLEN=TRUE \
FLASH_ATTENTION_DISABLE_HDIM96=TRUE \
FLASH_ATTENTION_DISABLE_HDIM192=TRUE \
FLASH_ATTENTION_DISABLE_HDIM256=TRUE \
FLASH_ATTENTION_DISABLE_SM80=TRUE \
FLASH_ATTENTION_DISABLE_HDIMDIFF64=TRUE \
FLASH_ATTENTION_DISABLE_HDIMDIFF192=TRUE \
python3 setup.py build_ext --inplace

# 测试 backward only
python3 -m pytest test_flash_attn_tree.py -x -v -s -k "backward"

# 全部测试（forward bf16 + backward）
python3 -m pytest test_flash_attn_tree.py -x -v -s -k "dtype1 or backward"

# 精度对照实验
python3 debug_bwd_precision.py
```

---

## 任务三：Phase 5 — 性能优化 ✅ 已完成

### 已完成的修改

#### 1. Producer 端 K-block TMA 跳过 ✅
- **修改文件**：`mainloop_fwd_sm90_tma_gmma_ws.hpp`
- 在 `load_K` lambda 中添加 `tree_skip_block(n_block)` 检查
- 当 `block_mask[m_block, n_block] == 0` 时，跳过 TMA copy，改用 `ClusterTransactionBarrier::complete_transaction()` 手动完成 pipeline 事务
- **仅跳过 K 加载，V 加载保留**：跳过 V 加载会导致 smem 中残留 NaN 数据，后续 PV GEMM 计算 `0 * NaN = NaN` 污染累加器
- 验证：24/24 测试通过

#### 2. Q-block 同 node 快速路径 ✅
- **修改文件**：`tree_mask.h`
- 在 `TreeMask::apply()` 方法中，检查 Q-block 首末行的 node_id 是否相同
- 若相同（单 node Q-block，常见场景），预加载一次 node_ranges 并跳过逐行 `token_to_node_ptr` 全局内存访问
- token_to_node 映射单调递增，首末相同保证中间行也相同
- 验证：24/24 测试通过

#### 3. 重新评估 persistent scheduler ✅ 分析完成，保持 SingleTileScheduler
- **barrier_O 安全性**：空 tile 不 arrive barrier_O 且不递增 work_idx，parity-based wait 立即通过，安全
- **QueryEmpty NamedBarrier 风险**：空 tile 跳过 arrive/sync，可能导致后续有效 tile 的 NamedBarrier 状态不一致
- **结论**：理论上 barrier_O 安全，但 QueryEmpty 有风险。tree attention 通常 batch_size=1、tile 数量少，persistent scheduler 收益有限，保持 SingleTileScheduler

#### 4. 重新评估 ClusterM=2 ✅ 分析完成，保持 ClusterM=1
- **根本限制**：Cluster 内两个 CTA 处理不同 m_block，其 block_mask 值不同，导致执行路径分歧
- Cross-CTA barrier（multicast TMA + mbarrier）要求两个 CTA 同步到达，路径分歧导致死锁
- **结论**：这是架构性约束，无法通过简单同步修复解决，保持 ClusterM=1

#### 5. Benchmark ✅
- **新增文件**：`hopper/benchmark_tree.py`
- 对比 tree attention vs FA3 causal attention（forward）
- 支持多种 topology（single_node, binary, deep_chain, wide_fanout）
- 显示 block skip ratio、element mask ratio、fully visible ratio

### Benchmark 结果

```
Tree Attention Benchmark — H=16, H_kv=16, D=128, dtype=bf16

     S       Topology   Tree(ms)  Causal(ms)  Speedup  Skip%  Elem%  Full%   Blocks
------------------------------------------------------------------------------------------
   512    single_node      0.588       0.165    0.28x  25.0%  50.0%  25.0%       12
   512         binary      0.604       0.155    0.26x  25.0%  58.3%  16.7%       12
   512    wide_fanout      0.796       0.162    0.20x  25.0%  75.0%   0.0%       12
  1024    single_node      1.352       0.281    0.21x  37.5%  27.1%  35.4%       48
  1024         binary      1.343       0.243    0.18x  41.7%  33.3%  25.0%       48
  1024    wide_fanout      1.506       0.241    0.16x  45.8%  41.7%  12.5%       48
  2048    single_node      4.202       0.568    0.14x  44.8%  13.5%  41.7%      192
  2048         binary      3.922       0.568    0.14x  49.0%  17.2%  33.9%      192
  2048    wide_fanout      3.805       0.562    0.15x  60.4%  24.5%  15.1%      192
  4096    single_node     14.075       1.894    0.13x  48.0%   6.9%  45.1%      768
  4096         binary     12.637       1.888    0.15x  53.3%   8.9%  37.9%      768
  4096    wide_fanout     11.356       1.888    0.17x  68.1%  13.0%  18.9%      768
```

### 性能分析

Tree attention 当前比 FA3 causal 慢约 4-7x，主要开销来自结构性因素：

1. **非 causal kernel**（~2x）：tree attention 使用 `is_causal=false` 路径，tile size 和执行策略不同
2. **SingleTileScheduler**（~1.5x）：禁用 persistent scheduler 导致更多 kernel launch 开销
3. **ClusterM=1**（~1.2x）：禁用 cluster 多播 TMA
4. **运行时 block_mask 检查**：每个 n_block 多一次全局内存读取
5. **element-level masking**：block_mask=1 的 block 需要逐元素可见性判断

Block skip ratio 随序列长度增加（48% → 68% for wide_fanout），说明 TMA skip 优化在长序列场景下收益更大。

### 后续优化方向

1. **使用 causal kernel 路径**：将 tree mask 集成到 `Is_causal=true` 路径中，复用 causal 的 tile size 和优化
2. **Consumer 端 compute skip**：当 block_mask=0 时跳过 QK GEMM（需重构 fwd_step 以分离 QK 和 PV GEMM 的流水线）
3. **V TMA skip with zero-fill**：跳过 V TMA 时写零到 smem，避免 0*NaN 问题
4. **Compile-time `Is_tree` 分支**：将运行时 `params.is_tree` 改为编译期模板参数，消除分支预测开销

---

## 任务四：Phase 6 — Benchmark 方法论改进 & Varlen 等价性测试 ✅ 代码已完成，待验证

### 背景

原 benchmark 对比的是 tree attention vs `flash_attn_func(causal=True)`，这是不合理的 baseline。Tree attention 的实际替代场景是 Megatron 中的 `flash_attn_varlen_func(causal=True)`，即每个 branch 作为独立序列、shared prefix 被复制到每个 branch 中。Varlen baseline 同时反映了：
1. prefix 共享带来的**计算量节省**
2. tree mask 引入的**结构性开销**

参考 Megatron-LM 的调用方式（`/mnt/yhuai/Megatron-LM/megatron/core/transformer/attention.py`），所有 production 路径的 `flash_attn_varlen_func` 均使用 `causal=True`。

### 已完成的修改

#### 1. Varlen 等价性精度测试 ✅（代码完成，待运行验证）

**修改文件**：`hopper/test_flash_attn_tree.py`

新增辅助函数：
- `get_leaf_branches()`: 从 tree topology 提取每个叶子节点的 root-to-leaf 路径
- `expand_tree_to_varlen()`: 将 tree 输入展开为 varlen packed 格式（prefix 按 branch 复制）
  - 输入: `[1, S, H, D]` tree tensor + topology → 输出: `[total_tokens, H, D]` packed tensor + `cu_seqlens`

新增测试：
- `test_flash_attn_tree_fwd_vs_varlen`: Forward 等价性（4 topologies × 2 seqlens × bf16 = 8 cases）
  - 对比 tree output vs varlen output（逐 branch 位置映射）
- `test_flash_attn_tree_bwd_vs_varlen`: Backward 等价性（同参数 8 cases）

**Backward 等价性的关键推导**：

prefix token 在 varlen 中被复制到每个 branch。dOut 映射规则：
- prefix 的 dOut **只分配给第一个 branch**，其他 branch 的 prefix 位置 dOut=0
- branch 特有 token 的 dOut 正常分配

这保证了：
- `dQ_prefix`: 只有第一个 branch 贡献（与 tree 的单次计算一致）
- `dK/dV_prefix`: 所有 branch 贡献各自的 branch→prefix 部分，加上第一个 branch 的 prefix→prefix 部分。求和后与 tree 一致
- `dQ/dK/dV_branch`: 直接匹配（branch token 只出现在一个 branch 中）

梯度聚合使用 `index_add_`（float32 精度）将 varlen 的逐 branch 梯度按原始 token 位置累加。

#### 2. Benchmark 改用 varlen baseline ✅（代码完成，待运行验证）

**修改文件**：`hopper/benchmark_tree.py`（重写）

改动：
- Baseline 从 `flash_attn_func(causal=True)` 改为 `flash_attn_varlen_func(causal=True)`（prefix 展开）
- 新增指标：`Branches`（叶子数）、`Expand`（varlen token 膨胀比 = total_varlen_tokens / S）
- Backward 计时：通过 (fwd+bwd) - fwd 估算 varlen backward 耗时
- 保留 block mask 统计（Skip%/Elem%/Full%）

### 待后续开发者完成

1. **编译并运行测试**：
   ```bash
   cd hopper && bash build_test_tree.sh
   python3 -m pytest test_flash_attn_tree.py -x -v -s -k "varlen"
   ```

2. **运行 benchmark 并记录结果**：
   ```bash
   cd hopper && python benchmark_tree.py --seqlens 512 1024 2048 4096
   cd hopper && python benchmark_tree.py --bwd --seqlens 512 1024 2048
   ```

3. **根据 benchmark 结果更新上方 "Benchmark 结果" 小节**（当前数据是旧 baseline 的）

4. **验证 varlen backward 的 autograd 路径是否正常工作**：`flash_attn_varlen_func` 走 `FlashAttnVarlenFunc.apply` autograd Function，理论上支持 backward，但未经 tree 场景实测

---

## 产出文件

| 文件 | 状态 | 说明 |
|------|------|------|
| `hopper/tree_mask.h` | ✅ 新建 (committed) | TreeMask 结构体，element-level masking |
| `hopper/flash.h` | ✅ 修改 (committed) | Flash_fwd_params 新增 9 个 tree mask 字段 |
| `hopper/block.h` | ✅ 修改 (committed) | get_n_block_min_max 支持 q_block_n_range |
| `hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp` | ✅ 修改 (committed) | mma 逻辑 + Arguments/Params struct 字段 |
| `hopper/flash_fwd_launch_template.h` | ✅ 修改 (committed) | SingleTileScheduler 分发 + cluster 禁用 |
| `hopper/flash_api.cpp` | ✅ 修改 (committed) | mha_fwd_tree + mha_bwd_tree C++ 入口（torch < 2.9 路径） |
| `hopper/flash_api_stable.cpp` | ✅ 修改 (committed) | mha_fwd_tree + mha_bwd_tree stable ABI 入口 |
| `hopper/flash_attn_interface.py` | ✅ 修改 (committed) | fwd/bwd Python API + tile size + host 预计算 |
| `hopper/test_flash_attn_tree.py` | ✅ 新建 (committed) | forward + backward 正确性测试 |
| `hopper/build_test_tree.sh` | ✅ 新建 (committed) | 一键编译+测试脚本 |
| `hopper/flash.h` | ✅ 修改 (committed) | Flash_fwd_params + backward tree mask 字段 |
| `hopper/tree_mask.h` | ✅ 修改 (committed) | TreeMask + SwapAB 模板参数（backward 支持） |
| `hopper/mainloop_bwd_sm90_tma_gmma_ws.hpp` | ✅ 修改 (committed) | backward tree mask 集成 |
| `hopper/flash_bwd_launch_template.h` | ✅ 修改 (committed) | backward mainloop_args tree 字段透传 |
| `hopper/debug_bwd_precision.py` | ✅ 新建 (committed) | backward 精度对照实验脚本 |
| `hopper/benchmark_tree.py` | ✅ 重写 (uncommitted) | benchmark 改用 varlen baseline |
| `hopper/test_flash_attn_tree.py` | ✅ 修改 (uncommitted) | 新增 varlen 等价性精度测试 |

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
| Backward window_size | **-1（非 seqlen-1）** | 避免 `is_local=true` 误触发，-1 在 `set_params_fprop` 内部被转为 seqlen-1 |
| Backward atol | **0.05（非 0.02）** | 与 FA3 causal backward 精度一致，causal masking 本身导致比 non-causal 高 3~10x |
