# Tree Attention 设计文档

相关文档：[性能基准](tree_attention_perf.md) | [优化经验](tree_attention_optimization_lessons.md) | [文件清单](tree_attention_files.md)

## 概述

在 Flash Attention v3 (Hopper/SM90) 上实现 tree mask 的 forward 和 backward kernel，支持 speculative decoding / tree search 等场景。

代码位于 `hopper/` 目录，Python API 入口为 `flash_attn_tree_func()` 和 `flash_attn_tree_bwd_func()`（`hopper/flash_attn_interface.py`）。

## 关键设计决策

| 决策 | 选择 | 理由 |
|------|------|------|
| 编译期 vs 运行时分发 | 编译时 `Is_tree` 模板参数 + 运行时 `max_depth` 分发 | `if constexpr (Is_tree)` 保证非 tree kernel 零开销；`kMaxDepth` 特化（2/4/8/16）按实际深度选择最优寄存器分配 |
| Host 预计算位置 | Python CPU 侧 | 数据量小（~200KB），CPU 预计算后上传 GPU |
| API 文件 | `flash_api_stable.cpp` | torch 2.9.1+ 使用 stable ABI |
| Tile size | `get_tile_size_fwd/bwd_sm90()` 动态计算 | 必须与 kernel 的 tile_size.h 一致 |
| PackGQA | GQA 时启用 | Python 侧扩展 block_mask/q_block_n_range 到 packed 空间，kernel 侧 `to_seq_pos()` 转换 |
| Tile scheduler | SingleTileScheduler（tree），PersistentScheduler（非 tree） | tree mainloop 假设 CTA-tile 1:1 映射，persistent scheduler 需要更深入审计 |
| Cluster mode | ClusterM=1（tree），正常 cluster（非 tree） | 两 CTA block_mask 不同导致 cross-CTA barrier 死锁；非 tree 路径不受影响 |
| Forward `is_causal` | true | tree mask 路径与 causal 路径运行时互斥，可安全借用 causal tile size（kBlockN=128 优于 176） |
| Backward `is_causal` | false | causal tile size (kBlockM=64) 小于非 causal (kBlockM=80)，会增加迭代次数 |
| Backward `window_size` | -1 | 避免 `is_local=true` 误触发 |
| block_mask fully-visible 判定 | 所有节点可见集的交集 | Q-block 跨 node 边界时可见集内容可能不同 |

## Forward vs Backward 关键区别

| 方面 | Forward | Backward |
|------|---------|----------|
| 外循环 / 内循环 | m_block / n_block | n_block / m_block |
| block 范围优化 | `q_block_n_range[m_block]` | `n_block_m_range[n_block]` |
| TreeMask SwapAB | `false` | `SdP_swapAB`（通常 `true`） |

## Block Mask 分类（bm 值）

| bm | 含义 | Kernel 行为 |
|----|------|-------------|
| 0 | 完全不可见 | skip：跳过所有 GEMM，仅维护 pipeline sync 和 barrier |
| 1 | 部分可见（需 element-level tree mask） | `apply()`：`load_node_ranges()` + `is_visible()` + causal 检查 |
| 2 | 完全可见 | 无 mask，直接计算 |
| 3 | 所有 K token 对所有 Q node 可见，但有 causal 边界 | `apply_causal_only()`：仅 `col > row` 检查，省去 node range 加载 |

Forward 使用 3-branch dispatch（bm==0 / bm==2 / bm==1or3），backward 同理。

## 已修复的关键 Bug

| # | 问题 | 修复 |
|---|------|------|
| 1 | kBlockN Python/kernel 不匹配 | 新增 `get_tile_size_fwd_sm90()` 动态计算 |
| 2 | PackGQA 导致越界 | 已修复：Python 侧扩展元数据到 packed 空间 + kernel 侧 `to_seq_pos()` 转换 |
| 3 | S>=512 kernel 挂起（ClusterM=2 barrier 死锁） | 强制 ClusterM=1 + SingleTileScheduler |
| 4 | wide_fanout 精度异常（fully-visible 判定错误） | 改为所有节点可见集的交集 |
| 5 | `is_local` 误触发（bwd） | `window_size = -1` |

## 优化要点

- **Compute skip（bm==0）**：跳过全部 GEMM，仅维护 pipeline/barrier 同步。Forward 额外通过 `prev_p_is_zero` 跳过下一块的 PV GEMM
- **V TMA skip（bm==0）**：跳过 V 的 TMA 加载（`complete_transaction` 满足 barrier），结合 PV GEMM skip 保证正确性
- **Causal-only 快速路径（bm==3）**：省去全局内存访问（node_ranges）和多区间遍历（is_visible）
- **`is_visible()` 排序早退**：利用区间按 start 排序，`k_pos < range.start` 时立即返回
- **PackGQA 支持**：GQA 时启用 PackGQA，Python 侧扩展 `block_mask`/`q_block_n_range` 到 packed 空间，kernel 侧 `to_seq_pos()` 将 packed row 转回 sequence position
- **Backward 4→3 branch dispatch**：将 bm==1（full tree mask）和 bm==3（causal-only）合并到一个 lambda，减少 `bwd_step` 模板实例化数（3→2），降低 icache 压力。长序列（131k-262k）有 1-2% 收益
- **失败尝试**：`#pragma unroll 4`（减少指令展开）导致回退；Forward 3→2 branch dispatch（check_inf 开销）导致回退；Backward Q/dO TMA skip（producer 分支开销 > TMA 带宽节省）导致回退
