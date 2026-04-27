# Tree Attention 设计文档

相关文档：[性能与优化](tree_attention_perf.md) ｜ [精度问题与修复](tree_attention_precision.md)

## 概述

在 FlashAttention v3 (Hopper / SM90) 上实现 tree mask 的 forward 和 backward kernel，
为 speculative decoding / tree search / shared-prefix RL rollout 等场景提供一次完成
共享前缀 + 多叶子的 attention 计算，省去 varlen 路径下需要把每个叶子重复展开
"prefix + self" 带来的 K/V 复制开销。

代码全部在 `hopper/` 目录，Python API 入口：

- `flash_attn_tree_func()` — forward
- `flash_attn_tree_bwd_func()` — backward
- `precompute_tree_metadata()` — 一次性预计算 fwd/bwd 都需要的 block_mask/range/page_table，
  在多层 transformer 之间复用

均位于 `hopper/flash_attn_interface.py`。

## 关键设计决策

| 决策 | 选择 | 理由 |
|------|------|------|
| 编译期 vs 运行时分发 | 编译时 `Is_tree` 模板参数 + 运行时 `max_depth` 分发 | `if constexpr (Is_tree)` 保证非 tree kernel **零开销**；`kMaxDepth` 特化 (2/4/8/16) 按实际深度选择最优寄存器分配 |
| Host 预计算位置 | Python 侧 + GPU 矢量化 | 数据量小 (~200 KB)；refactor 后 fully-on-device，单次 4200 ms → 3.83 ms |
| API 文件 | `flash_api_stable.cpp` | torch ≥ 2.9.1 走 stable ABI，老路径在 `flash_api.cpp` 兜底 |
| Tile size | `get_tile_size_fwd/bwd_sm90()` 动态计算 | 必须与 kernel 内 `tile_size.h` 完全一致 |
| PackGQA | GQA 时启用 | Python 侧把 `block_mask`/`q_block_n_range` 扩展到 packed 空间，kernel 侧 `to_seq_pos()` 转回 sequence position |
| Tile scheduler | `SingleTileScheduler` (tree)，`PersistentScheduler` (非 tree) | tree mainloop 假设 CTA-tile 1:1 映射，persistent scheduler 在空 tile 下的 NamedBarrier 状态不一致 |
| Cluster mode | `ClusterM=1` (tree)，正常 cluster (非 tree) | 两 CTA 的 `block_mask` 不同会导致 cross-CTA barrier 死锁 |
| Forward `is_causal` | true | tree 路径与 causal 路径运行时互斥，可借用 causal tile size (`kBlockN=128` 优于 non-causal 的 176) |
| Backward `is_causal` | false | non-causal `kBlockM=80` > causal `kBlockM=64`，迭代次数更少 |
| Backward `window_size` | `-1` | 避免 `is_local=true` 误触发 |
| `block_mask` fully-visible 判定 | 取所有节点可见集的**交集** | Q-block 跨 node 边界时，每个节点的可见集可能不同 |

## Forward vs Backward 关键区别

| 方面 | Forward | Backward |
|------|---------|----------|
| 外循环 / 内循环 | m_block / n_block | n_block / m_block |
| block 范围优化 | `q_block_n_range[m_block]` | `n_block_m_range[n_block]` |
| TreeMask SwapAB | `false` | `SdP_swapAB`（通常 `true`）|
| 寄存器 / Stack | 充裕（2 个 GEMM）| 紧张（5 个 GEMM，168 reg 上限）|

Backward 寄存器极度紧张直接决定了它的实现路径（无状态 `__noinline__` apply、单一
`bwd_step` 实例化、三阶段循环），详见 [perf 文档](tree_attention_perf.md#backward-寄存器与-stack-spill)。

## Block Mask 分类（bm 值）

`compute_block_mask()` 把每个 (q_block, k_block) 对预计算为 0/1/2/3 之一，kernel
按值走不同分支：

| bm | 含义 | Kernel 行为 |
|----|------|-------------|
| 0 | 完全不可见 | **skip**：跳过所有 GEMM，仅维护 pipeline sync 和 barrier |
| 1 | 部分可见（需 element-level tree mask） | `apply()`：`load_node_ranges()` + `is_visible()` + causal 检查 |
| 2 | 完全可见 | 无 mask，直接计算（hot path，92–98% 迭代落在此处）|
| 3 | 所有 K token 对所有 Q node 可见，但有 causal 边界 | `apply_causal_only()`：仅 `col > row` 检查，省去 node range 加载 |

Forward 和 Backward 都用 3-branch dispatch：bm==0 / bm==2 / bm==1or3。bm==1 与
bm==3 合并到同一个 lambda 但保留 `check_inf` 一致，避免 bm==2 被迫走 `check_inf=true`
慢路径（这是一个失败尝试的教训，详见 perf 文档）。

## 文件清单

| 文件 | 说明 |
|------|------|
| `hopper/tree_mask.h` | TreeMask 结构体；element-level mask + SwapAB（bwd）+ PackGQA；`kMaxDepth` 模板参数控制 NodeRanges 寄存器数 |
| `hopper/flash.h` | `Flash_fwd_params` 新增 fwd/bwd tree mask 字段 |
| `hopper/block.h` | `get_n_block_min_max` 支持 `q_block_n_range` |
| `hopper/seqlen.h` | varlen + paged KV 路径的 `offset_k` 修复（精度 fix 必需）|
| `hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp` | forward tree mask 集成 + 三段循环 + PV/V-TMA skip |
| `hopper/mainloop_bwd_sm90_tma_gmma_ws.hpp` | backward tree mask 集成 + 三段循环 + 单一 bwd_step 实例化 |
| `hopper/flash_fwd_launch_template.h` | `Is_tree` 编译时分离 + `kMaxDepth` 运行时分发 + SingleTileScheduler |
| `hopper/flash_bwd_launch_template.h` | bwd `Is_tree` 分离 + `kMaxDepth` 分发 + tree mainloop_args 构建 |
| `hopper/flash_fwd_kernel_sm90.h` | 把 `paged_kv` 标志透传到 `SeqlenInfoQKNewK` |
| `hopper/flash_api_stable.cpp` | `mha_fwd_tree` + `mha_bwd_tree` stable ABI 入口 |
| `hopper/flash_api.cpp` | 同上 (torch < 2.9 路径) |
| `hopper/flash_attn_interface.py` | fwd/bwd Python API + `precompute_tree_metadata` + tile size 计算 |
| `hopper/test_flash_attn_tree.py` | fwd/bwd 正确性 + varlen 等价性 + downstream regression 测试 |
| `hopper/tree_test_utils.py` | 测试共享：topology factory / reference impl / `DOWNSTREAM_FIXTURE_INDEX` |
| `hopper/tree_precision_bounds.py` | 测试共享：`vs_varlen` / `vs_fp32_ref` 的精度容差 |
| `hopper/benchmark_tree.py` | benchmark（vs FA3 varlen + FA2 baseline）|

## 编译与测试

编译使用与 `hopper/setup.py` 同一组 `FLASH_ATTENTION_DISABLE_*` 环境变量，
**必须**启用 `VARLEN`、`PAGEDKV`、`PACKGQA`（精度 fix 走 varlen + paged KV gather 路径）。

```bash
cd hopper && python setup.py build_ext --inplace

# 全部测试
pytest hopper/test_flash_attn_tree.py -v

# 按 marker 筛选
pytest hopper/test_flash_attn_tree.py -m downstream_regression   # 带 .pt fixture 的回归
pytest hopper/test_flash_attn_tree.py -m fuzz                    # 随机拓扑 fuzz
pytest hopper/test_flash_attn_tree.py -k "backward"
pytest hopper/test_flash_attn_tree.py -k "varlen"

# Benchmark
python hopper/benchmark_tree.py --seqlens 512 1024 2048 4096
python hopper/benchmark_tree.py --bwd --seqlens 512 1024 2048
```

`downstream_regression` 套件需要 `hopper/upstream_repro/dumps/` 下的 `.pt` 文件
（来自 slime-trainer 的真实 dump，已 gitignore，缺失时测试 `pytest.skip`）。
fixture 注册见 `hopper/tree_test_utils.py::DOWNSTREAM_FIXTURE_INDEX`，每条记录都
关联到具体的 bug / 修复 commit；详见 [precision 文档](tree_attention_precision.md#downstream-fixture-注册表)。
