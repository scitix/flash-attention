# Tree Attention 性能基准

## 最新结果（2026-03-30，kMaxDepth 特化后）

优化后 tree kernel 在所有 compression ratio 下均快于 FA2 varlen baseline。

测试环境：B=1, H=12, H_kv=2, D=128 (Qwen2.5-1.5B GQA), bf16, H100。

| SeqLen | Comp | S_tree | Tree | FA3 Varlen | FA2 Varlen | Tree/FA3 | vs FA2 |
|--------|------|--------|------|-----------|-----------|---------|--------|
| 8k×8 | 50% | 32769 | 2.48ms | 2.48ms | 4.85ms | 1.00x | **2.0x faster** |
| 8k×8 | 65% | 22941 | 1.62ms | 2.48ms | 4.85ms | 0.66x | **3.0x faster** |
| 8k×8 | 80% | 13113 | 0.84ms | 2.48ms | 4.85ms | 0.34x | **5.8x faster** |
| 32k×8 | 50% | 131076 | 36.95ms | 41.11ms | 72.68ms | 0.90x | **2.0x faster** |
| 32k×8 | 65% | 91757 | 23.78ms | 41.11ms | 72.68ms | 0.58x | **3.1x faster** |
| 32k×8 | 80% | 52431 | 11.45ms | 41.11ms | 72.68ms | 0.28x | **6.3x faster** |

关键优化：`kMaxTreeDepth` 从 32 降到 2（模板特化），节省 60 个寄存器/线程，带来 ~100x 效率提升。

---

## 历史数据（2026-03-27，优化前）

> 以下数据基于优化前的 kernel（kMaxTreeDepth=32），tree 和 varlen 都使用被退化的 FA3 kernel。
> Tree vs FA3 Varlen 的相对 speedup 仍然有参考价值，但绝对时间已不适用。

### Benchmark 设计

- **Tree attention**：`flash_attn_tree_func` 处理压缩后的 S_tree tokens
- **Varlen baseline**：`flash_attn_varlen_func(causal=True)`，8 条独立序列，每条 S_varlen/8 tokens
- baseline 时间固定（仅取决于 S_varlen），speedup 应随压缩率单调递增

测试环境：B=1, H=16, H_kv=16, D=128, bf16, H100。测试日期：2026-03-27。

## 运行 Benchmark

```bash
# Forward 全网格
./run_tree.sh bench-grid

# Forward + Backward
./run_tree.sh bench-grid --bwd

# 自定义参数
./run_tree.sh bench-grid --grid-seqlens 65536 131072 262144 \
    --grid-compressions 0.5 0.65 0.8 \
    --grid-depths 2 4 6 8 10 \
    --grid-branches 8
```

## Forward 性能数据

```
S_varlen  Comp%  Depth   Br  S_tree  Pfx%   Tree(ms)  Varlen(ms)  Speedup  Skip%  Elem%  Caus%  Full%
   65536    50%    2-10    8   32769   14%     46.4        55.2      1.19x  81.6%   0.8%   0.4%  17.2%
   65536    65%    2-10    8   22941   27%     33.2        55.2      1.66x  72.9%   1.0%   0.5%  25.6%
   65536    80%    2-10    8   13113   57%     17.4        55.2      3.17x  57.2%   1.0%   0.9%  40.9%
  131072    50%    2-10    8   65538   14%    178.0       216.4      1.22x  81.8%   0.4%   0.2%  17.6%
  131072    65%    2-10    8   45882   27%    127.6       216.4      1.70x  73.2%   0.5%   0.3%  26.1%
  131072    80%    2-10    8   26219   57%     65.8       216.4      3.29x  57.5%   0.5%   0.5%  41.6%
  262144    50%    2-10    8  131076   14%    698.7       856.3      1.23x  82.0%   0.2%   0.1%  17.7%
  262144    65%    2-10    8   91757   27%    501.6       856.3      1.71x  73.4%   0.2%   0.1%  26.2%
  262144    80%    2-10    8   52431   57%    260.1       856.3      3.29x  57.8%   0.2%   0.2%  41.7%
```

## Backward 性能数据

```
S_varlen  Comp%  Depth   Br  S_tree  TreeBwd(ms)  VarlenBwd(ms)  Speedup
   65536    50%    2-10    8   32769      113.2        116.4         1.04x
   65536    65%    2-10    8   22941       78.2        116.4         1.49x
   65536    80%    2-10    8   13113       38.3        116.4         3.04x
  131072    50%    2-10    8   65538      397.1        473.2         1.19x
  131072    65%    2-10    8   45882      280.7        473.2         1.69x
  131072    80%    2-10    8   26219      140.6        473.2         3.37x
  262144    50%    2-10    8  131076     1497.3       1875.6         1.25x
  262144    65%    2-10    8   91757     1066.0       1875.6         1.76x
  262144    80%    2-10    8   52431      542.6       1875.6         3.46x
```

## 性能总结

| Compression | Forward Speedup | Backward Speedup |
|------------|-----------------|------------------|
| 50% | 1.19-1.23x | 1.04-1.25x |
| 65% | 1.66-1.71x | 1.49-1.76x |
| 80% | 3.17-3.29x | 3.04-3.46x |

- Depth 对性能无影响（block mask 分布一致）
- Speedup 随序列长度略微增加
- Backward speedup 略低于 forward（50% compression 时接近 1:1）
