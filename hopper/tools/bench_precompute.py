"""Microbench: precompute_tree_metadata single-call wall time.

Measures the per-call wall time of `precompute_tree_metadata` under a handful
of realistic tree topologies that approximate slime-trainer's production
workload (pg1 / pg4-intra / pg8-intra).

Usage (in GPU pod):
    python3 hopper/tools/bench_precompute.py

Prints a markdown-style table per topology: mean/min/p50/p95/max over N runs.
Also prints the pre-refactor baseline numbers from TREE_NATIVE_PERF_RESULTS.md
alongside for reference (4.15-4.23 s/call).
"""
import os
import sys
import time
import random

# After moving to hopper/tools/, reach the FA3 flash_attn_interface module
# at hopper/ — one level up.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from flash_attn_interface import precompute_tree_metadata  # noqa: E402


def assert_cuda():
    if not torch.cuda.is_available():
        print("FATAL: no CUDA device available; microbench requires a GPU.")
        sys.exit(2)


def make_shared_prefix(prefix_len, leaf_lens):
    cu = [0, prefix_len]
    par = [-1]
    for L in leaf_lens:
        cu.append(cu[-1] + L)
        par.append(0)
    return (torch.tensor(cu, dtype=torch.int32),
            torch.tensor(par, dtype=torch.int32))


def make_multi_trie(num_tries, prefix_per, leaves_per, leaf_len):
    """Pack `num_tries` independent shared-prefix tries back-to-back.

    Mirrors the slime-trainer per-rank packing: 6 tries/rank × ~34 K tokens/trie,
    each trie a root-prefix of `prefix_per` + `leaves_per` siblings of `leaf_len`.
    """
    cu = [0]
    par = []
    node_id = 0
    for t in range(num_tries):
        # root prefix at node_id
        cu.append(cu[-1] + prefix_per)
        par.append(-1)
        root = node_id
        node_id += 1
        for _ in range(leaves_per):
            cu.append(cu[-1] + leaf_len)
            par.append(root)
            node_id += 1
    return (torch.tensor(cu, dtype=torch.int32),
            torch.tensor(par, dtype=torch.int32))


def bench(name, cu, par, headdim=128, n_iters=20, warmup=3):
    device = torch.device("cuda")
    cu = cu.to(device)
    par = par.to(device)
    # Warmup (triggers first-call autotune / JIT if any).
    for _ in range(warmup):
        _ = precompute_tree_metadata(cu, par, headdim=headdim, device=device)
    torch.cuda.synchronize()

    ts = []
    for _ in range(n_iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = precompute_tree_metadata(cu, par, headdim=headdim, device=device)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)

    ts.sort()
    mean = sum(ts) / len(ts)
    p50 = ts[len(ts) // 2]
    p95 = ts[int(len(ts) * 0.95)]
    N = int(par.shape[0])
    S = int(cu[-1].item())
    print(f"| {name} | N={N} S={S} | {ts[0]:7.2f} | {p50:7.2f} | "
          f"{mean:7.2f} | {p95:7.2f} | {ts[-1]:7.2f} |")
    return ts


def main():
    assert_cuda()
    device = torch.device("cuda")
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    print(f"# bench_precompute — device {torch.cuda.get_device_name(0)} "
          f"({props.major}.{props.minor}, {props.total_memory // (1<<30)} GB)")
    print(f"# torch={torch.__version__}")
    print()
    print("Per-call wall time in milliseconds (`precompute_tree_metadata`, "
          "20 iters after 3 warmup):")
    print()
    print("| config | shape | min | p50 | mean | p95 | max |")
    print("|---|---|---|---|---|---|---|")

    # "Small" topologies — sanity.
    bench("single-128",  *make_shared_prefix(64, [32, 32]))
    bench("shared-prefix-64x8",  *make_shared_prefix(64, [24] * 8))

    # Approximate slime-trainer per-rank shape: 6 tries, each with 128-token
    # prefix + ~50 leaves × ~50 tokens → ~34 K tokens / trie. Pg1-ish.
    bench("pg1-like (6 tries × 37 leaves×128)",
          *make_multi_trie(num_tries=6, prefix_per=128, leaves_per=37, leaf_len=128))

    # Slightly larger — approximates pg4-intra (same trie skeleton, more leaves).
    bench("pg4-like (6 tries × 100 leaves×64)",
          *make_multi_trie(num_tries=6, prefix_per=128, leaves_per=100, leaf_len=64))

    # pg8-intra worst case: 6 tries × ~200 leaves × ~32 tokens.
    bench("pg8-like (6 tries × 200 leaves×32)",
          *make_multi_trie(num_tries=6, prefix_per=128, leaves_per=200, leaf_len=32))

    # Deep chain stress — tests parent-scan path (2048 nodes in a single chain).
    random.seed(0)
    N_chain = 2048
    cu = [0]
    par = []
    for i in range(N_chain):
        cu.append(cu[-1] + random.randint(4, 16))
        par.append(-1 if i == 0 else i - 1)
    bench("deep-chain-2048", torch.tensor(cu, dtype=torch.int32),
          torch.tensor(par, dtype=torch.int32))

    print()
    print("Reference (from TREE_NATIVE_PERF_RESULTS.md, pre-refactor):")
    print("  slime-trainer pg1/pg4-intra/pg8-intra: 4.15 – 4.23 s per call "
          "(~4200 ms, 99.99 % CPU-bound tensor-op dispatch)")


if __name__ == "__main__":
    main()
