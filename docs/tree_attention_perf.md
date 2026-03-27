# Tree Attention 性能基准

**注意：本文档的性能数据待重新测量。** 此前的 benchmark baseline 设计有误（varlen baseline 的分支数随压缩率变化，导致 baseline 本身不固定），已修复为固定 8 条等长序列。

## Benchmark 设计

- **Tree attention**：`flash_attn_tree_func` 处理压缩后的 S_tree tokens
- **Varlen baseline**：`flash_attn_varlen_func(causal=True)`，8 条独立序列，每条 S_varlen/8 tokens
- baseline 时间固定（仅取决于 S_varlen），speedup 应随压缩率单调递增

测试环境：B=1, H=16, D=128, bf16, H100。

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

## 性能数据

待补充。运行上述命令获取最新数据。
