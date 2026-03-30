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
| `hopper/benchmark_tree.py` | benchmark（varlen baseline） |
| `hopper/build_test_tree.sh` | 一键编译+测试脚本 |
| `run_tree.sh` | 一键 build/test/bench 辅助脚本 |

## 编译与测试

统一使用 `run_tree.sh`：

```bash
# 查看 GPU 状态
./run_tree.sh gpu

# 编译
./run_tree.sh build

# 测试
./run_tree.sh test-all                       # 全部测试
./run_tree.sh test -k "backward"             # backward only
./run_tree.sh test -k "varlen"               # varlen 等价性
./run_tree.sh test -k "forward"              # forward only

# 编译 + 测试
./run_tree.sh build-test                     # 编译 + 全部测试
./run_tree.sh build-test-fwd                 # 编译 + forward 测试
./run_tree.sh build-test-bwd                 # 编译 + backward 测试

# Benchmark
./run_tree.sh bench --seqlens 512 1024 2048 4096
./run_tree.sh bench --bwd --seqlens 512 1024 2048

# Grid Benchmark（序列长度 x 压缩比 x 树深度）
./run_tree.sh bench-grid                     # forward 全网格
./run_tree.sh bench-grid --bwd               # backward 全网格
./run_tree.sh bench-grid --grid-seqlens 65536 --grid-compressions 0.5 0.8 --grid-depths 2 6
```
