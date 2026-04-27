# Tree Attention 性能基准

## 最新结果（2026-03-30，backward 优化后）

测试环境：B=1, H=16, H_kv=16, D=128, bf16, H100, 8 branches。
Baselines: FA3 varlen (hopper) + FA2 varlen (pip flash-attn v2.8.4)。

### Forward

| S_varlen | Comp | S_tree | Tree(ms) | FA3(ms) | FA2(ms) | vs FA3 | vs FA2 |
|----------|------|--------|----------|---------|---------|--------|--------|
| 65k | 50% | 32769 | 3.17 | 3.52 | 6.00 | 1.11x | 1.89x |
| 65k | 65% | 22941 | 2.10 | 3.52 | 6.00 | 1.68x | 2.86x |
| 65k | 80% | 13113 | 1.03 | 3.52 | 6.00 | 3.42x | 5.83x |
| 131k | 50% | 65538 | 12.4 | 13.8 | 25.2 | 1.12x | 2.04x |
| 131k | 65% | 45882 | 8.15 | 13.8 | 25.2 | 1.69x | 3.10x |
| 131k | 80% | 26219 | 4.11 | 13.8 | 25.2 | 3.36x | 6.13x |
| 262k | 50% | 131076 | 47.9 | 52.9 | 95.9 | 1.11x | 2.00x |
| 262k | 65% | 91757 | 31.7 | 52.9 | 95.9 | 1.67x | 3.03x |
| 262k | 80% | 52431 | 15.5 | 52.9 | 95.9 | 3.42x | 6.20x |

### Backward

| S_varlen | Comp | S_tree | Tree(ms) | FA3(ms) | FA2(ms) | vs FA3 | vs FA2 |
|----------|------|--------|----------|---------|---------|--------|--------|
| 65k | 50% | 32769 | 16.4 | 9.9 | 16.1 | 0.60x | 0.98x |
| 65k | 65% | 22941 | 10.9 | 9.9 | 16.1 | 0.90x | 1.47x |
| 65k | 80% | 13113 | 4.9 | 9.9 | 16.1 | 2.02x | 3.30x |
| 131k | 50% | 65538 | 47.3 | 37.9 | 68.7 | 0.80x | 1.45x |
| 131k | 65% | 45882 | 31.9 | 37.9 | 68.7 | 1.19x | 2.15x |
| 131k | 80% | 26219 | 15.0 | 37.9 | 68.7 | 2.52x | 4.58x |
| 262k | 50% | 131076 | 163 | 153 | 273 | 0.94x | 1.67x |
| 262k | 65% | 91757 | 113 | 153 | 273 | 1.35x | 2.42x |
| 262k | 80% | 52431 | 54.5 | 153 | 273 | 2.80x | 5.00x |

### 性能总结

| Compression | Forward vs FA3 | Forward vs FA2 | Backward vs FA3 | Backward vs FA2 |
|------------|----------------|----------------|-----------------|-----------------|
| 50% | 1.11x | 1.89-2.04x | 0.60-0.94x | 0.98-1.67x |
| 65% | 1.67-1.69x | 2.86-3.10x | 0.90-1.35x | 1.47-2.42x |
| 80% | 3.36-3.42x | 5.83-6.20x | 2.02-2.80x | 3.30-5.00x |

- Forward：所有 compression 下均快于 FA3 和 FA2
- Backward：65% 以上 compression 快于 FA3；所有 compression 下快于或持平 FA2
- Backward 50% compression 有 ~6-40% per-iteration overhead（取决于序列长度），原因见下文

---

## Backward 优化历程

### 问题根因

Backward mainloop 有 5 个 GEMM（SdP, dP, dQ, dK, dV），寄存器已达 168 reg 上限。
tree mask 代码导致 stack spill：

| 阶段 | Stack | 性能 |
|------|-------|------|
| 原始（TreeMask + 2 bwd_step 实例化） | 2240B | 慢 60x |
| TreeMaskLight（去掉 register cache） | 320B | 慢 7x |
| +三阶段循环（bm==2 bulk 分离） | 232B | 慢 1.5x |
| +`__noinline__` apply（tree 变量隔离到独立栈帧） | 448B（含 callee） | 慢 1.24x |

### 为什么 forward 的 kMaxDepth 特化对 backward 无效

Forward 只有 2 个 GEMM（QK, PV），寄存器预算充裕。`NodeRanges<kMaxDepth=2>` 只增加
~20 bytes 寄存器，stack 从 24B→112B。Backward 有 5 个 GEMM，哪怕加 20 bytes 的
NodeRanges，stack 就从 232B 暴涨到 2272B — CUDA 寄存器分配是 per-kernel 的，
即使 NodeRanges 只在 2% 的迭代中使用，编译器也必须全局预留空间。

### Stack floor 实验

去掉所有 tree 代码只保留 no_mask_fn 循环时：tree kernel stack = 16B，non-tree = 8B。
说明 232B 中的 216B（93%）来自 tree_mask_fn + skip_block + 三阶段控制流。
`__noinline__` apply 将 tree 变量移到独立栈帧，使 caller hot path 接近 16B。

### 当前方案

- **TreeMaskBwdApply**: 无状态 struct，`__noinline__` 的 `apply()` 方法
- **单一 bwd_step 实例化**: unified_mask_fn 通过 runtime `current_bm` 判断
  - bm==2 → no-op（hot path，92-98% 迭代）
  - bm==1/3 → `__noinline__` tree mask apply（cold path）
- **三阶段循环**: 预计算 nomask 区间，Phase 2 中 `current_bm=2` 保证 no-op
- **store_dq 三阶段**: 预计算区间避免 bm==2 bulk 中的 block_mask 全局读

## 运行 Benchmark

```bash
# Forward 全网格
python hopper/benchmark_tree.py --grid

# Forward + Backward
python hopper/benchmark_tree.py --grid --bwd

# 自定义参数（含 FA2 baseline）
python hopper/benchmark_tree.py --grid \
    --grid-seqlens 65536 131072 262144 \
    --grid-compressions 0.5 0.65 0.8 \
    --grid-depths 2 --grid-branches 8
```
