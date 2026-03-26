"""Benchmark tree attention vs varlen baseline (expanded prefix).

The correct baseline for tree attention is flash_attn_varlen_func with causal=True,
where each leaf branch is an independent sequence with the shared prefix duplicated.
This captures both the compute savings from prefix sharing and the overhead tree attention
introduces.

Usage:
    cd hopper && python benchmark_tree.py [--seqlens 1024 2048 4096] [--warmup 5] [--iters 20]
    cd hopper && python benchmark_tree.py --bwd  # include backward
"""

import argparse
import math
import time
import torch
import torch.cuda

from flash_attn_interface import (
    flash_attn_tree_func, flash_attn_tree_bwd_func,
    flash_attn_varlen_func,
    precompute_tree_metadata,
)


# ---------------------------------------------------------------------------
# Topology generators
# ---------------------------------------------------------------------------

def make_single_node(S: int):
    cu_node_lens = torch.tensor([0, S], dtype=torch.int32)
    node_parent = torch.tensor([-1], dtype=torch.int32)
    return cu_node_lens, node_parent


def make_binary_tree(S: int):
    root_len = S // 2
    remaining = S - root_len
    child1_len = remaining // 2
    child2_len = remaining - child1_len
    cu_node_lens = torch.tensor(
        [0, root_len, root_len + child1_len, root_len + child1_len + child2_len],
        dtype=torch.int32,
    )
    node_parent = torch.tensor([-1, 0, 0], dtype=torch.int32)
    return cu_node_lens, node_parent


def make_wide_fanout(S: int, fan: int = 4):
    root_len = max(S // (fan + 1), 1)
    remaining = S - root_len
    base = remaining // fan
    lengths = [root_len]
    for i in range(fan):
        l = base if i < fan - 1 else remaining - base * (fan - 1)
        lengths.append(l)
    cu = [0]
    for l in lengths:
        cu.append(cu[-1] + l)
    cu_node_lens = torch.tensor(cu, dtype=torch.int32)
    node_parent = torch.tensor([-1] + [0] * fan, dtype=torch.int32)
    return cu_node_lens, node_parent


def make_deep_chain(S: int, depth: int = 4):
    base = S // depth
    lengths = [base] * depth
    lengths[-1] += S - base * depth
    cu = [0]
    for l in lengths:
        cu.append(cu[-1] + l)
    cu_node_lens = torch.tensor(cu, dtype=torch.int32)
    node_parent = torch.tensor([-1] + list(range(depth - 1)), dtype=torch.int32)
    return cu_node_lens, node_parent


TOPOLOGIES = {
    "single_node": make_single_node,
    "binary": make_binary_tree,
    "deep_chain": make_deep_chain,
    "wide_fanout": make_wide_fanout,
}


# ---------------------------------------------------------------------------
# Varlen expansion (same as in test_flash_attn_tree.py)
# ---------------------------------------------------------------------------

def get_leaf_branches(cu_node_lens, node_parent):
    cu = cu_node_lens.tolist()
    par = node_parent.tolist()
    N = len(par)

    children = [[] for _ in range(N)]
    for i in range(N):
        if par[i] >= 0:
            children[par[i]].append(i)

    leaves = [i for i in range(N) if not children[i]]

    branches = []
    for leaf in leaves:
        path = []
        cur = leaf
        while cur != -1:
            path.append(cur)
            cur = par[cur]
        path.reverse()
        indices = []
        for node in path:
            indices.extend(range(cu[node], cu[node + 1]))
        branches.append((leaf, indices))
    return branches


def expand_tree_to_varlen(q, k, v, cu_node_lens, node_parent):
    branches = get_leaf_branches(cu_node_lens, node_parent)
    q_2d, k_2d, v_2d = q.squeeze(0), k.squeeze(0), v.squeeze(0)

    q_parts, k_parts, v_parts = [], [], []
    cu = [0]
    for _leaf, indices in branches:
        idx = torch.tensor(indices, dtype=torch.long, device=q.device)
        q_parts.append(q_2d[idx])
        k_parts.append(k_2d[idx])
        v_parts.append(v_2d[idx])
        cu.append(cu[-1] + len(indices))

    q_packed = torch.cat(q_parts, dim=0)
    k_packed = torch.cat(k_parts, dim=0)
    v_packed = torch.cat(v_parts, dim=0)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=q.device)
    max_seqlen = max(len(idx) for _, idx in branches)
    return q_packed, k_packed, v_packed, cu_seqlens, max_seqlen, branches


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

def timed(fn, warmup=5, iters=20):
    """Time a function with CUDA synchronization, return median ms."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    times.sort()
    return times[len(times) // 2]  # median


# ---------------------------------------------------------------------------
# Forward benchmark
# ---------------------------------------------------------------------------

def benchmark_fwd(S, topology_name, topology_fn, H, H_kv, D, dtype, warmup, iters):
    device = torch.device("cuda")
    q = torch.randn(1, S, H, D, device=device, dtype=dtype)
    k = torch.randn(1, S, H_kv, D, device=device, dtype=dtype)
    v = torch.randn(1, S, H_kv, D, device=device, dtype=dtype)

    cu_node_lens, node_parent = topology_fn(S)

    # Precompute tree metadata (one-time cost, not included in timing)
    tree_meta = precompute_tree_metadata(cu_node_lens, node_parent, D, D, device)

    # Tree attention forward (with precomputed metadata)
    tree_ms = timed(
        lambda: flash_attn_tree_func(q, k, v, cu_node_lens, node_parent, tree_metadata=tree_meta),
        warmup=warmup, iters=iters,
    )

    # Varlen baseline: expand prefix per branch
    q_p, k_p, v_p, cu_seqlens, max_seqlen, branches = expand_tree_to_varlen(
        q, k, v, cu_node_lens, node_parent
    )
    varlen_ms = timed(
        lambda: flash_attn_varlen_func(
            q_p, k_p, v_p, cu_seqlens, cu_seqlens,
            max_seqlen, max_seqlen, causal=True,
        ),
        warmup=warmup, iters=iters,
    )

    speedup = varlen_ms / tree_ms if tree_ms > 0 else float("inf")
    total_varlen_tokens = q_p.shape[0]
    expansion = total_varlen_tokens / S
    num_branches = len(branches)

    # Block mask statistics
    from flash_attn_interface import (
        compute_node_attn_ranges, compute_token_to_node,
        compute_block_mask, get_tile_size_fwd_sm90,
    )
    kBlockM, kBlockN = get_tile_size_fwd_sm90(D, D, is_causal=False, is_local=False)
    node_ranges, node_num_ranges, max_depth = compute_node_attn_ranges(cu_node_lens, node_parent)
    token_to_node = compute_token_to_node(cu_node_lens)
    block_mask, _ = compute_block_mask(
        cu_node_lens, node_parent, node_ranges, node_num_ranges, token_to_node,
        kBlockM=kBlockM, kBlockN=kBlockN,
    )
    total_blocks = block_mask.numel()
    skip_pct = (block_mask == 0).sum().item() / total_blocks * 100 if total_blocks else 0
    elem_pct = (block_mask == 1).sum().item() / total_blocks * 100 if total_blocks else 0
    full_pct = (block_mask == 2).sum().item() / total_blocks * 100 if total_blocks else 0

    return {
        "S": S, "topology": topology_name,
        "tree_ms": tree_ms, "varlen_ms": varlen_ms,
        "speedup": speedup, "num_branches": num_branches,
        "expansion": expansion, "varlen_tokens": total_varlen_tokens,
        "skip_pct": skip_pct, "elem_pct": elem_pct, "full_pct": full_pct,
    }


# ---------------------------------------------------------------------------
# Backward benchmark
# ---------------------------------------------------------------------------

def benchmark_bwd(S, topology_name, topology_fn, H, H_kv, D, dtype, warmup, iters):
    device = torch.device("cuda")
    q = torch.randn(1, S, H, D, device=device, dtype=dtype)
    k = torch.randn(1, S, H_kv, D, device=device, dtype=dtype)
    v = torch.randn(1, S, H_kv, D, device=device, dtype=dtype)

    cu_node_lens, node_parent = topology_fn(S)

    # Tree forward (needed for backward)
    out_tree, lse_tree = flash_attn_tree_func(q, k, v, cu_node_lens, node_parent)
    dout = torch.randn_like(out_tree)

    # Tree backward
    tree_bwd_ms = timed(
        lambda: flash_attn_tree_bwd_func(
            dout, q, k, v, out_tree, lse_tree, cu_node_lens, node_parent,
        ),
        warmup=warmup, iters=iters,
    )

    # Varlen: time forward+backward together, then subtract forward-only
    q_p, k_p, v_p, cu_seqlens, max_seqlen, branches = expand_tree_to_varlen(
        q, k, v, cu_node_lens, node_parent
    )

    # Build varlen dout (prefix dout to first branch only)
    # First, figure out total tokens and do a forward to get output shape
    with torch.no_grad():
        result = flash_attn_varlen_func(
            q_p, k_p, v_p, cu_seqlens, cu_seqlens,
            max_seqlen, max_seqlen, causal=True,
        )
    out_vl_shape = (result[0] if isinstance(result, tuple) else result).shape

    dout_vl = torch.zeros(out_vl_shape, device=device, dtype=dtype)
    assigned = torch.zeros(S, dtype=torch.bool)
    for b_idx, (_leaf, indices) in enumerate(branches):
        start = cu_seqlens[b_idx].item()
        for local_pos, global_pos in enumerate(indices):
            if not assigned[global_pos]:
                dout_vl[start + local_pos] = dout[0, global_pos]
                assigned[global_pos] = True

    # Varlen forward-only time
    varlen_fwd_ms = timed(
        lambda: flash_attn_varlen_func(
            q_p.detach().requires_grad_(True), k_p.detach().requires_grad_(True),
            v_p.detach().requires_grad_(True), cu_seqlens, cu_seqlens,
            max_seqlen, max_seqlen, causal=True,
        ),
        warmup=warmup, iters=iters,
    )

    # Varlen forward+backward time
    def run_varlen_fwd_bwd():
        q_tmp = q_p.detach().requires_grad_(True)
        k_tmp = k_p.detach().requires_grad_(True)
        v_tmp = v_p.detach().requires_grad_(True)
        res = flash_attn_varlen_func(
            q_tmp, k_tmp, v_tmp, cu_seqlens, cu_seqlens,
            max_seqlen, max_seqlen, causal=True,
        )
        out = res[0] if isinstance(res, tuple) else res
        out.backward(dout_vl)

    varlen_fwd_bwd_ms = timed(run_varlen_fwd_bwd, warmup=warmup, iters=iters)
    varlen_bwd_ms = max(varlen_fwd_bwd_ms - varlen_fwd_ms, 0.001)

    speedup = varlen_bwd_ms / tree_bwd_ms if tree_bwd_ms > 0 else float("inf")

    return {
        "S": S, "topology": topology_name,
        "tree_bwd_ms": tree_bwd_ms, "varlen_bwd_ms": varlen_bwd_ms,
        "bwd_speedup": speedup,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Benchmark tree attention vs varlen baseline")
    parser.add_argument("--seqlens", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    parser.add_argument("--topologies", type=str, nargs="+", default=list(TOPOLOGIES.keys()))
    parser.add_argument("--headdim", type=int, default=128)
    parser.add_argument("--nheads", type=int, default=16)
    parser.add_argument("--nheads-kv", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--bwd", action="store_true", help="Also benchmark backward")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16"])
    args = parser.parse_args()

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    print(f"{'='*100}")
    print(f"Tree Attention Benchmark — H={args.nheads}, H_kv={args.nheads_kv}, "
          f"D={args.headdim}, dtype={args.dtype}")
    print(f"Baseline: flash_attn_varlen_func(causal=True) with prefix expanded per branch")
    print(f"{'='*100}")

    # Forward benchmark
    print(f"\n{'--- Forward ---':^100}")
    print(f"{'S':>6} {'Topology':>14} {'Branches':>8} {'Expand':>7} "
          f"{'Tree(ms)':>10} {'Varlen(ms)':>11} {'Speedup':>8} "
          f"{'Skip%':>6} {'Elem%':>6} {'Full%':>6}")
    print("-" * 100)

    for S in args.seqlens:
        for topo_name in args.topologies:
            if topo_name not in TOPOLOGIES:
                print(f"  Unknown topology: {topo_name}")
                continue
            try:
                r = benchmark_fwd(
                    S, topo_name, TOPOLOGIES[topo_name],
                    H=args.nheads, H_kv=args.nheads_kv, D=args.headdim,
                    dtype=dtype, warmup=args.warmup, iters=args.iters,
                )
                print(f"{r['S']:>6} {r['topology']:>14} {r['num_branches']:>8} "
                      f"{r['expansion']:>6.2f}x "
                      f"{r['tree_ms']:>10.3f} {r['varlen_ms']:>11.3f} "
                      f"{r['speedup']:>7.2f}x "
                      f"{r['skip_pct']:>5.1f}% {r['elem_pct']:>5.1f}% {r['full_pct']:>5.1f}%")
            except Exception as e:
                print(f"{S:>6} {topo_name:>14} ERROR: {e}")

    # Backward benchmark
    if args.bwd:
        print(f"\n{'--- Backward ---':^100}")
        print(f"{'S':>6} {'Topology':>14} {'TreeBwd(ms)':>12} "
              f"{'VarlenBwd(ms)':>14} {'Speedup':>8}")
        print("-" * 100)

        for S in args.seqlens:
            for topo_name in args.topologies:
                if topo_name not in TOPOLOGIES:
                    continue
                try:
                    r = benchmark_bwd(
                        S, topo_name, TOPOLOGIES[topo_name],
                        H=args.nheads, H_kv=args.nheads_kv, D=args.headdim,
                        dtype=dtype, warmup=args.warmup, iters=args.iters,
                    )
                    print(f"{r['S']:>6} {r['topology']:>14} {r['tree_bwd_ms']:>12.3f} "
                          f"{r['varlen_bwd_ms']:>14.3f} {r['bwd_speedup']:>7.2f}x")
                except Exception as e:
                    print(f"{S:>6} {topo_name:>14} ERROR: {e}")

    print(f"\n{'='*100}")
    print("Done.")


if __name__ == "__main__":
    main()
