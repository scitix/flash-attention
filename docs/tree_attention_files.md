# Tree Attention 文件清单与使用指南

## 产出文件

| 文件 | 说明 |
|------|------|
| `hopper/tree_mask.h` | TreeMask 结构体，element-level masking + SwapAB（backward）+ PackGQA 支持。`kMaxDepth` 模板参数控制寄存器分配（2/4/8/16 特化） |
| `hopper/flash.h` | Flash_fwd_params 新增 fwd/bwd tree mask 字段 |
| `hopper/block.h` | get_n_block_min_max 支持 q_block_n_range |
| `hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp` | forward tree mask 集成 |
| `hopper/mainloop_bwd_sm90_tma_gmma_ws.hpp` | backward tree mask 集成 |
| `hopper/flash_fwd_launch_template.h` | Is_tree 编译时分离 + kMaxDepth 运行时分发（2/4/8/16 特化）+ SingleTileScheduler |
| `hopper/flash_bwd_launch_template.h` | backward Is_tree 分离 + kMaxDepth 分发 + tree mainloop_args 构建 |
| `hopper/flash_api_stable.cpp` | mha_fwd_tree + mha_bwd_tree stable ABI 入口 |
| `hopper/flash_api.cpp` | mha_fwd_tree + mha_bwd_tree（torch < 2.9 路径） |
| `hopper/flash_attn_interface.py` | fwd/bwd Python API + tile size + host 预计算 |
| `hopper/test_flash_attn_tree.py` | fwd/bwd 正确性 + varlen 等价性测试 |
| `hopper/tree_test_utils.py` | 测试共享：topology factories / reference impl / fixture registry |
| `hopper/tree_precision_bounds.py` | 测试共享：vs_varlen / vs_fp32_ref 的精度容差 |
| `hopper/benchmark_tree.py` | benchmark（varlen baseline） |

## 编译与测试

编译使用与 `hopper/setup.py` 同一组 `FLASH_ATTENTION_DISABLE_*` 环境变量，
启用 `VARLEN`、`PAGEDKV`、`PACKGQA`，关闭无关 head dim 与 fp16/fp8。

```bash
cd hopper && python setup.py build_ext --inplace

# 全部测试
pytest hopper/test_flash_attn_tree.py -v

# 按 marker / 关键字筛选
pytest hopper/test_flash_attn_tree.py -m downstream_regression
pytest hopper/test_flash_attn_tree.py -k "backward"
pytest hopper/test_flash_attn_tree.py -k "varlen"

# Benchmark
python hopper/benchmark_tree.py --seqlens 512 1024 2048 4096
python hopper/benchmark_tree.py --bwd --seqlens 512 1024 2048
```
