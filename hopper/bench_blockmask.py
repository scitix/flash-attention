"""Benchmark compute_block_mask at various sequence lengths."""
import time
import torch
from flash_attn_interface import (
    compute_node_attn_ranges, compute_token_to_node, compute_block_mask,
    get_tile_size_fwd_sm90, get_tile_size_bwd_sm90,
)
from test_flash_attn_tree import make_binary_tree


def bench_one(S, headdim=128, n_runs=3):
    cu_node_lens, node_parent = make_binary_tree(S)
    actual_S = cu_node_lens[-1].item()
    N = len(node_parent)

    node_ranges, node_num_ranges, max_depth = compute_node_attn_ranges(cu_node_lens, node_parent)
    token_to_node = compute_token_to_node(cu_node_lens)

    kBlockM, kBlockN = get_tile_size_fwd_sm90(headdim, headdim, is_causal=True)
    num_q = (actual_S + kBlockM - 1) // kBlockM
    num_k = (actual_S + kBlockN - 1) // kBlockN

    # Warmup
    compute_block_mask(cu_node_lens, node_parent, node_ranges, node_num_ranges, token_to_node,
                       kBlockM=kBlockM, kBlockN=kBlockN)

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        compute_block_mask(cu_node_lens, node_parent, node_ranges, node_num_ranges, token_to_node,
                           kBlockM=kBlockM, kBlockN=kBlockN)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    ms = sorted(times)[len(times) // 2]

    # Also bench backward tile sizes
    kBlockM_b, kBlockN_b = get_tile_size_bwd_sm90(headdim, headdim)
    times_bwd = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        compute_block_mask(cu_node_lens, node_parent, node_ranges, node_num_ranges, token_to_node,
                           kBlockM=kBlockM_b, kBlockN=kBlockN_b)
        t1 = time.perf_counter()
        times_bwd.append((t1 - t0) * 1000)

    ms_bwd = sorted(times_bwd)[len(times_bwd) // 2]

    print(f"  S={actual_S:>7d}  nodes={N:>3d}  "
          f"qblocks={num_q:>5d}  kblocks={num_k:>5d}  "
          f"fwd={ms:>8.1f} ms  bwd={ms_bwd:>8.1f} ms")


if __name__ == "__main__":
    print("compute_block_mask benchmark (binary tree, headdim=128)")
    print("=" * 80)
    for S in [512, 2048, 8192, 32768, 65536, 131072, 262144]:
        bench_one(S)
    print("=" * 80)
