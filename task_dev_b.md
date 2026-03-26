# 开发者 B 任务书：CUDA kernel 侧

**职责**：修改 Flash Attention v3 kernel，支持 tree mask 的 forward 和 backward。

**FA v3 仓库位置**：`/mnt/yhuai/flash-attention`（从 `https://github.com/Dao-AILab/flash-attention` clone）

**必读文档**（按优先级）：
1. `shared_prefix_mask_design.md` — **核心参考**，§3-§6 有完整的 kernel 修改方案，含 C++ 代码
2. `tree_topology_spec.md` — TreeTopology 接口契约，§1-§2 定义了 kernel 要消费的输入格式
3. `current_state.md` — 已完成的工作和整体计划

---

## 任务一：Phase 2b — CUDA forward kernel 🔧 S=128 bf16 全 topology 通过，S>=512 挂起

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

#### 7. `hopper/flash_fwd_launch_template.h`: 传递 tree 字段 ✅
- `mainloop_args` 构造中追加 tree 字段，按 `Arguments` struct 的字段顺序

#### 8. Forward 正确性测试 🔧 S=128 通过，S>=512 挂起
- **测试文件**：`hopper/test_flash_attn_tree.py`
- Ground truth：从 TreeTopology 生成 `[S,S]` dense mask，float32 手算 `QK^T → mask → softmax → V`
- `build_dense_tree_mask` 已优化为向量化实现（不再用 O(S²) Python 循环）
- 参数化：`(S=128, S=512, S=2048)` × `(单节点, 二叉, 深链, 宽扇出)` × `(fp16, bf16)`
- S=128 bf16 全部 4 个 topology **PASSED**（max_diff ~0.008，符合预期）
- S=512+ 全部 topology **挂起**（kernel hang，见下方当前阻塞）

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

### ❌ 当前阻塞：S >= 512 kernel 挂起

**现象**：S=128（1 个 Q-block, 1 个 K-block）所有 topology 和 dtype 均通过。S=512（4 个 Q-block, 3 个 K-block）kernel 挂起，进程 100% CPU 占用，不返回。

**已排查**：
- 不是 Python 参考实现慢（`build_dense_tree_mask` 已向量化），挂起发生在 kernel 侧
- 不是 tree mask 跳过 tile 导致的 producer/consumer 不同步：对于 single_node S=512，所有 Q-block 都有 n_block_max > n_block_min，没有 tile 被跳过
- Producer 的 `load()` 和 consumer 的 `mma()` 对 tree mask 空范围的 early return 是对称的（都检查 `params.is_tree && n_block_max <= n_block_min`）
- Consumer for 循环的增量表达式是空的（line 378-379），`get_next_work` 仅在循环体内调用一次，producer/consumer tile 遍历顺序一致

**可能的根因方向**（未完全验证）：
1. **StaticPersistentTileScheduler + tree mask 交互问题**：non-causal + non-local 路径使用 `StaticPersistentTileScheduler`。多 SM 上 tree mask 的运行时分支可能导致某些 barrier 同步错配。建议用 `CUDA_LAUNCH_BLOCKING=1` + `compute-sanitizer --tool=racecheck` 定位。
2. **QueryEmpty barrier 未到达**：tree path 的某些分支可能跳过了 `cutlass::arch::NamedBarrier::arrive(QueryEmpty)` 导致 producer 在下一 tile 的 Q 加载时死等。重点检查 IntraWGOverlap path line 1298 的 arrive 是否在所有 tree 分支路径上都能到达。
3. **warp_scheduler_barrier 问题**：`UseSchedulerBarrier = IntraWGOverlap && ...`，IntraWGOverlap=true 时启用。tree path 内的 `warp_scheduler_barrier_sync/arrive` 调用可能与标准路径不对齐。

**建议修复方向**：
- **方向 A（推荐）**：强制 tree attention 使用 `SingleTileScheduler` 而非 `StaticPersistentTileScheduler`，绕过 persistent scheduler 的同步复杂性。可在 `flash_fwd_launch_template.h` 中加条件：`params.is_tree` 时选 `SchedulerSingleTile`。但这需要修改编译期模板分发逻辑（可能需要新的 `Is_tree` 模板参数或运行时 if-else）。
- **方向 B**：在 kernel 中添加 `cute::printf` 调试（参考 `AI/DEBUG_2CTA.md`），用线程保护（`tidx % 128 == 0 && elect_one()`）逐步二分定位挂起点。先在 producer `load()` 入口/出口和 consumer `mma()` 入口/出口打印 `m_block, n_block_min, n_block_max`，确认双方是否一致推进。
- **方向 C**：改为 `is_causal=true` + tree mask 叠加。`is_causal=true` 使用 `DynamicPersistentTileScheduler`（需分配 `tile_count_semaphore`），但之前尝试发现 causal mask 与 tree mask 叠加有冲突（max_diff=2.55）。如走此路需要在 `TreeMask::apply` 中移除冗余的 causal 判断（`col_global > row_global`），因为 FA3 原生 causal mask 已处理了因果性。

### 编译指南

FA3 编译非常慢（全量 >30 分钟）。测试 tree attention 时可用以下最小化编译，约 3-5 分钟：

```bash
cd /mnt/yhuai/flash-attention/hopper
bash build_test_tree.sh           # 编译 + 测试 bf16
bash build_test_tree.sh --test-only  # 仅测试（Python 改动后用）
bash build_test_tree.sh --build-only # 仅编译
bash build_test_tree.sh -k "128-single_node-dtype1"  # 指定测试用例
```

或手动：
```bash
cd /mnt/yhuai/flash-attention/hopper

FLASH_ATTENTION_DISABLE_BACKWARD=TRUE \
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
```

如果只改 `.cpp` 文件（不改 `.h`/`.hpp`），增量编译仅需 ~10 秒。
FP16 被禁用，测试时用 `-k "dtype1"` 只跑 bf16：
```bash
python3 -m pytest test_flash_attn_tree.py -x -v -k "dtype1"
```

### 排除的假设

| 假设 | 结论 | 验证方式 |
|------|------|---------|
| Cluster (ClusterM=2) 导致错误 | ❌ 排除 | `FLASH_ATTENTION_DISABLE_CLUSTER=TRUE` 编译后仍有同样错误 |
| `is_causal=true` 可绕过 | ❌ 排除 | 设 `is_causal=true` 后需要 semaphore 且与 tree mask 冲突，实测 max_diff=2.55 |
| Test reference 代码有误 | ❌ 排除 | reference 使用 dense mask + float32 手算，已修复 GQA repeat 和 mask 设备问题 |
| Block mask 预计算逻辑有误 | ❌ 排除 | Python 侧 block_mask 值（0/1/2）经 print 验证正确（在正确 kBlockN 下） |
| kBlockN 不匹配 | ✅ 已修复 | `tile_size.h` 显示 `is_causal=false` + hdim=128 → kBlockN=176，Python 硬编码 128。新增 `get_tile_size_fwd_sm90()` |
| PackGQA 导致越界 | ✅ 已修复 | PackGQA 扩大 m_block 空间，导致 block_mask/token_to_node 越界。设 `pack_gqa=false` |
| Producer/consumer tile 遍历不一致 | ❌ 排除 | Consumer for 循环增量为空，`get_next_work` 仅调用一次，与 producer 一致 |
| Tree mask 跳过 tile 导致 pipeline 不同步 | ❌ 排除（对 single_node） | single_node S=512 所有 Q-block 有效，无 tile 跳过 |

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
3. **Benchmark** — 对比 baseline（独立序列 varlen），验证加速比与理论值（`shared_prefix_mask_design.md` §8.3）吻合

---

## 产出文件

| 文件 | 状态 | 说明 |
|------|------|------|
| `hopper/tree_mask.h` | ✅ 新建 (committed) | TreeMask 结构体，element-level masking |
| `hopper/flash.h` | ✅ 修改 (committed) | Flash_fwd_params 新增 9 个 tree mask 字段 |
| `hopper/block.h` | ✅ 修改 (committed) | get_n_block_min_max 支持 q_block_n_range |
| `hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp` | ✅ 修改 (本次提交) | mma 逻辑 + Arguments/Params struct 字段 |
| `hopper/flash_fwd_launch_template.h` | ✅ 修改 (本次提交) | mainloop_args 传递 tree 字段 |
| `hopper/flash_api.cpp` | ✅ 修改 (committed) | mha_fwd_tree C++ 入口（torch < 2.9 路径） |
| `hopper/flash_api_stable.cpp` | ✅ 修改 (本次提交) | mha_fwd_tree stable ABI 入口 + pack_gqa=false |
| `hopper/flash_attn_interface.py` | ✅ 修改 (本次提交) | get_tile_size_fwd_sm90 + 正确 tile size 传递 |
| `hopper/test_flash_attn_tree.py` | ✅ 新建 (本次提交) | forward 正确性测试（向量化 reference） |
| `hopper/build_test_tree.sh` | ✅ 新建 (本次提交) | 一键编译+测试脚本 |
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
