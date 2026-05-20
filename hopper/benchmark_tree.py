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

# FA2 (pip-installed flash-attn package) for additional baseline
try:
    from flash_attn import flash_attn_varlen_func as flash_attn_varlen_func_fa2
    HAS_FA2 = True
except ImportError:
    HAS_FA2 = False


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


def make_long_prefix(S: int, fan: int = 4):
    """Long shared prefix (80%) with short branches — typical agentic scenario."""
    root_len = max(int(S * 0.8), 1)
    remaining = S - root_len
    base = max(remaining // fan, 1)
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


TOPOLOGIES = {
    "single_node": make_single_node,
    "binary": make_binary_tree,
    "deep_chain": make_deep_chain,
    "wide_fanout": make_wide_fanout,
    "long_prefix": make_long_prefix,
}


# ---------------------------------------------------------------------------
# Parameterized topology generator for grid benchmark
# ---------------------------------------------------------------------------

def make_parameterized_tree(S_tree, prefix_frac, num_branches, depth):
    """Create a parameterized tree: chain of (depth-1) internal nodes + num_branches leaves.

    Args:
        S_tree: total token count in the tree
        prefix_frac: fraction of tokens in the shared prefix (chain)
        num_branches: number of leaf branches (children of last chain node)
        depth: tree depth (2 = root + leaves, 10 = 9-node chain + leaves)
    """
    chain_len = depth - 1  # number of internal nodes
    chain_tokens = max(int(S_tree * prefix_frac), chain_len)
    leaf_tokens = S_tree - chain_tokens

    # Distribute chain tokens across internal nodes
    chain_per_node = chain_tokens // chain_len
    lengths = [chain_per_node] * chain_len
    lengths[-1] += chain_tokens - chain_per_node * chain_len

    # Distribute leaf tokens across branches
    leaf_per_branch = leaf_tokens // num_branches
    for i in range(num_branches):
        l = leaf_per_branch if i < num_branches - 1 else leaf_tokens - leaf_per_branch * (num_branches - 1)
        lengths.append(l)

    cu = [0]
    for l in lengths:
        cu.append(cu[-1] + l)
    cu_node_lens = torch.tensor(cu, dtype=torch.int32)

    # Parents: chain 0->1->...->chain_len-1, then leaves all child of chain_len-1
    parents = [-1]
    for i in range(1, chain_len):
        parents.append(i - 1)
    for _ in range(num_branches):
        parents.append(chain_len - 1)
    node_parent = torch.tensor(parents, dtype=torch.int32)

    return cu_node_lens, node_parent


def compute_grid_params(compression, S_varlen, num_branches=8):
    """Given compression ratio, varlen token count, and fixed branch count, compute tree params.

    Model: num_branches sequences, each of length S_varlen/num_branches.
    They share a prefix of length P. Tree packing deduplicates the prefix.

    S_tree = P + num_branches * (L - P) = S_varlen - (num_branches - 1) * P
    compression = 1 - S_tree / S_varlen = (num_branches - 1) * P / S_varlen
    => P = compression * S_varlen / (num_branches - 1)
    => prefix_frac = P / S_tree

    Args:
        compression: fraction of tokens saved by tree packing (0.0 to 1.0)
        S_varlen: total tokens without compression (num_branches * per_seq_len)
        num_branches: fixed number of sequences/branches (default: 8)

    Returns:
        S_tree: total tokens in the packed tree
        num_branches: same as input (for API consistency)
        prefix_frac: fraction of S_tree that is shared prefix
    """
    b = num_branches
    L = S_varlen // b  # per-sequence length
    P = int(compression * S_varlen / (b - 1))  # shared prefix length
    if P > L:
        raise ValueError(
            f"Cannot achieve compression={compression} with {b} branches: "
            f"prefix {P} > per-seq length {L}"
        )
    S_tree = S_varlen - (b - 1) * P
    prefix_frac = P / S_tree if S_tree > 0 else 0.0
    return S_tree, b, prefix_frac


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

def benchmark_fwd(S, topology_name, topology_fn, H, H_kv, D, dtype, warmup, iters,
                  varlen_baseline_ms=None, S_varlen=None, num_branches=None):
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

    # Varlen baseline: use provided cached result, or compute from tree expansion
    if varlen_baseline_ms is not None:
        varlen_ms = varlen_baseline_ms
        total_varlen_tokens = S_varlen or 0
        num_branches_out = num_branches or 0
    else:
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
        total_varlen_tokens = q_p.shape[0]
        num_branches_out = len(branches)

    speedup = varlen_ms / tree_ms if tree_ms > 0 else float("inf")
    expansion = total_varlen_tokens / S if S > 0 else 0

    # Block mask statistics
    from flash_attn_interface import (
        compute_node_attn_ranges, compute_token_to_node,
        compute_block_mask, get_tile_size_fwd_sm90,
    )
    kBlockM, kBlockN = get_tile_size_fwd_sm90(D, D, is_causal=True, is_local=False)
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
    causal_pct = (block_mask == 3).sum().item() / total_blocks * 100 if total_blocks else 0

    return {
        "S": S, "topology": topology_name,
        "tree_ms": tree_ms, "varlen_ms": varlen_ms,
        "speedup": speedup, "num_branches": num_branches_out,
        "expansion": expansion, "varlen_tokens": total_varlen_tokens,
        "skip_pct": skip_pct, "elem_pct": elem_pct, "full_pct": full_pct,
        "causal_pct": causal_pct,
    }


# ---------------------------------------------------------------------------
# Backward benchmark
# ---------------------------------------------------------------------------

def benchmark_bwd(S, topology_name, topology_fn, H, H_kv, D, dtype, warmup, iters,
                  varlen_bwd_baseline_ms=None):
    device = torch.device("cuda")
    q = torch.randn(1, S, H, D, device=device, dtype=dtype)
    k = torch.randn(1, S, H_kv, D, device=device, dtype=dtype)
    v = torch.randn(1, S, H_kv, D, device=device, dtype=dtype)

    cu_node_lens, node_parent = topology_fn(S)

    # Precompute tree metadata (one-time cost, not included in timing)
    tree_meta = precompute_tree_metadata(cu_node_lens, node_parent, D, D, device)

    # Tree forward (needed for backward)
    out_tree, lse_tree = flash_attn_tree_func(q, k, v, cu_node_lens, node_parent,
                                               tree_metadata=tree_meta)
    dout = torch.randn_like(out_tree)

    # Tree backward
    tree_bwd_ms = timed(
        lambda: flash_attn_tree_bwd_func(
            dout, q, k, v, out_tree, lse_tree, cu_node_lens, node_parent,
            tree_metadata=tree_meta,
        ),
        warmup=warmup, iters=iters,
    )

    if varlen_bwd_baseline_ms is not None:
        varlen_bwd_ms = varlen_bwd_baseline_ms
    else:
        # Varlen: time forward+backward together, then subtract forward-only
        q_p, k_p, v_p, cu_seqlens, max_seqlen, branches = expand_tree_to_varlen(
            q, k, v, cu_node_lens, node_parent
        )

        # Build varlen dout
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

        varlen_fwd_ms = timed(
            lambda: flash_attn_varlen_func(
                q_p.detach().requires_grad_(True), k_p.detach().requires_grad_(True),
                v_p.detach().requires_grad_(True), cu_seqlens, cu_seqlens,
                max_seqlen, max_seqlen, causal=True,
            ),
            warmup=warmup, iters=iters,
        )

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

def run_legacy_benchmark(args, dtype):
    """Original benchmark with named topologies."""
    print(f"{'='*100}")
    print(f"Tree Attention Benchmark — H={args.nheads}, H_kv={args.nheads_kv}, "
          f"D={args.headdim}, dtype={args.dtype}")
    print(f"Baseline: flash_attn_varlen_func(causal=True) with prefix expanded per branch")
    print(f"{'='*100}")

    # Forward benchmark
    print(f"\n{'--- Forward ---':^100}")
    print(f"{'S':>6} {'Topology':>14} {'Branches':>8} {'Expand':>7} "
          f"{'Tree(ms)':>10} {'Varlen(ms)':>11} {'Speedup':>8} "
          f"{'Skip%':>6} {'Elem%':>6} {'Caus%':>6} {'Full%':>6}")
    print("-" * 110)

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
                      f"{r['skip_pct']:>5.1f}% {r['elem_pct']:>5.1f}% "
                      f"{r['causal_pct']:>5.1f}% {r['full_pct']:>5.1f}%")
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


# ---------------------------------------------------------------------------
# Grid benchmark: parameterized (S_varlen, compression, depth)
# ---------------------------------------------------------------------------

def _compute_varlen_baseline_fwd(S_varlen, num_branches, H, H_kv, D, dtype, warmup, iters):
    """Compute varlen baseline: num_branches independent causal sequences of equal length."""
    device = torch.device("cuda")
    per_seq = S_varlen // num_branches
    total_tokens = per_seq * num_branches
    q_flat = torch.randn(total_tokens, H, D, device=device, dtype=dtype)
    k_flat = torch.randn(total_tokens, H_kv, D, device=device, dtype=dtype)
    v_flat = torch.randn(total_tokens, H_kv, D, device=device, dtype=dtype)
    cu_seqlens = torch.arange(0, num_branches + 1, dtype=torch.int32, device=device) * per_seq
    varlen_ms = timed(
        lambda: flash_attn_varlen_func(
            q_flat, k_flat, v_flat, cu_seqlens, cu_seqlens,
            per_seq, per_seq, causal=True,
        ),
        warmup=warmup, iters=iters,
    )
    return varlen_ms


def _compute_fa2_baseline_fwd(S_varlen, num_branches, H, H_kv, D, dtype, warmup, iters):
    """Compute FA2 (pip flash-attn) varlen forward baseline."""
    if not HAS_FA2:
        return None
    device = torch.device("cuda")
    per_seq = S_varlen // num_branches
    total_tokens = per_seq * num_branches
    q_flat = torch.randn(total_tokens, H, D, device=device, dtype=dtype)
    k_flat = torch.randn(total_tokens, H_kv, D, device=device, dtype=dtype)
    v_flat = torch.randn(total_tokens, H_kv, D, device=device, dtype=dtype)
    cu_seqlens = torch.arange(0, num_branches + 1, dtype=torch.int32, device=device) * per_seq
    fa2_ms = timed(
        lambda: flash_attn_varlen_func_fa2(
            q_flat, k_flat, v_flat, cu_seqlens, cu_seqlens,
            per_seq, per_seq, causal=True,
        ),
        warmup=warmup, iters=iters,
    )
    return fa2_ms


def _compute_varlen_baseline_bwd(S_varlen, num_branches, H, H_kv, D, dtype, warmup, iters):
    """Compute varlen backward baseline: num_branches independent causal sequences."""
    device = torch.device("cuda")
    per_seq = S_varlen // num_branches
    total_tokens = per_seq * num_branches
    q_flat = torch.randn(total_tokens, H, D, device=device, dtype=dtype)
    k_flat = torch.randn(total_tokens, H_kv, D, device=device, dtype=dtype)
    v_flat = torch.randn(total_tokens, H_kv, D, device=device, dtype=dtype)
    cu_seqlens = torch.arange(0, num_branches + 1, dtype=torch.int32, device=device) * per_seq

    # Forward-only time
    varlen_fwd_ms = timed(
        lambda: flash_attn_varlen_func(
            q_flat.detach().requires_grad_(True),
            k_flat.detach().requires_grad_(True),
            v_flat.detach().requires_grad_(True),
            cu_seqlens, cu_seqlens, per_seq, per_seq, causal=True,
        ),
        warmup=warmup, iters=iters,
    )
    # Forward+backward time
    dout = torch.randn(total_tokens, H, D, device=device, dtype=dtype)
    def run_fwd_bwd():
        q_tmp = q_flat.detach().requires_grad_(True)
        k_tmp = k_flat.detach().requires_grad_(True)
        v_tmp = v_flat.detach().requires_grad_(True)
        res = flash_attn_varlen_func(
            q_tmp, k_tmp, v_tmp, cu_seqlens, cu_seqlens,
            per_seq, per_seq, causal=True,
        )
        out = res[0] if isinstance(res, tuple) else res
        out.backward(dout)
    varlen_fwd_bwd_ms = timed(run_fwd_bwd, warmup=warmup, iters=iters)
    return max(varlen_fwd_bwd_ms - varlen_fwd_ms, 0.001)


def _compute_fa2_baseline_bwd(S_varlen, num_branches, H, H_kv, D, dtype, warmup, iters):
    """Compute FA2 (pip flash-attn) varlen backward baseline."""
    if not HAS_FA2:
        return None
    device = torch.device("cuda")
    per_seq = S_varlen // num_branches
    total_tokens = per_seq * num_branches
    q_flat = torch.randn(total_tokens, H, D, device=device, dtype=dtype)
    k_flat = torch.randn(total_tokens, H_kv, D, device=device, dtype=dtype)
    v_flat = torch.randn(total_tokens, H_kv, D, device=device, dtype=dtype)
    cu_seqlens = torch.arange(0, num_branches + 1, dtype=torch.int32, device=device) * per_seq

    varlen_fwd_ms = timed(
        lambda: flash_attn_varlen_func_fa2(
            q_flat.detach().requires_grad_(True),
            k_flat.detach().requires_grad_(True),
            v_flat.detach().requires_grad_(True),
            cu_seqlens, cu_seqlens, per_seq, per_seq, causal=True,
        ),
        warmup=warmup, iters=iters,
    )
    dout = torch.randn(total_tokens, H, D, device=device, dtype=dtype)
    def run_fwd_bwd():
        q_tmp = q_flat.detach().requires_grad_(True)
        k_tmp = k_flat.detach().requires_grad_(True)
        v_tmp = v_flat.detach().requires_grad_(True)
        res = flash_attn_varlen_func_fa2(
            q_tmp, k_tmp, v_tmp, cu_seqlens, cu_seqlens,
            per_seq, per_seq, causal=True,
        )
        out = res[0] if isinstance(res, tuple) else res
        out.backward(dout)
    varlen_fwd_bwd_ms = timed(run_fwd_bwd, warmup=warmup, iters=iters)
    return max(varlen_fwd_bwd_ms - varlen_fwd_ms, 0.001)


def run_grid_benchmark(args, dtype):
    """Parameterized grid benchmark over (S_varlen, compression, depth)."""
    num_branches = args.grid_branches
    print(f"{'='*140}")
    print(f"Tree Attention Grid Benchmark — H={args.nheads}, H_kv={args.nheads_kv}, "
          f"D={args.headdim}, dtype={args.dtype}, branches={num_branches}")
    print(f"Dimensions: S_varlen={args.grid_seqlens}, compression={args.grid_compressions}, "
          f"depth={args.grid_depths}")
    print(f"Baselines: FA3 varlen (hopper) + FA2 varlen (pip flash-attn {'v' + str(HAS_FA2) if not HAS_FA2 else 'available'})")
    print(f"  {num_branches} independent sequences of S_varlen/{num_branches} each, causal=True")
    print(f"{'='*140}")

    # Forward
    print(f"\n{'--- Forward ---':^140}")
    print(f"{'S_varlen':>8} {'Comp%':>6} {'Depth':>6} {'Br':>4} {'S_tree':>7} {'Pfx%':>5} "
          f"{'Tree(ms)':>10} {'FA3(ms)':>10} {'FA2(ms)':>10} "
          f"{'vs FA3':>8} {'vs FA2':>8} "
          f"{'Skip%':>6} {'Elem%':>6} {'Caus%':>6} {'Full%':>6}")
    print("-" * 140)

    for S_varlen in args.grid_seqlens:
        # Compute baselines ONCE per S_varlen
        print(f"  [FA3 baseline] {num_branches} seqs × {S_varlen//num_branches} tokens ... ",
              end="", flush=True)
        varlen_fwd_ms = _compute_varlen_baseline_fwd(
            S_varlen, num_branches,
            H=args.nheads, H_kv=args.nheads_kv, D=args.headdim,
            dtype=dtype, warmup=args.warmup, iters=args.iters,
        )
        print(f"{varlen_fwd_ms:.1f} ms")

        fa2_fwd_ms = None
        if HAS_FA2:
            print(f"  [FA2 baseline] {num_branches} seqs × {S_varlen//num_branches} tokens ... ",
                  end="", flush=True)
            fa2_fwd_ms = _compute_fa2_baseline_fwd(
                S_varlen, num_branches,
                H=args.nheads, H_kv=args.nheads_kv, D=args.headdim,
                dtype=dtype, warmup=args.warmup, iters=args.iters,
            )
            print(f"{fa2_fwd_ms:.1f} ms")

        for comp in args.grid_compressions:
            for depth in args.grid_depths:
                try:
                    S_tree, branches, prefix_frac = compute_grid_params(
                        comp, S_varlen, num_branches
                    )
                    topo_fn = lambda S, b=branches, p=prefix_frac, d=depth: \
                        make_parameterized_tree(S, p, b, d)
                    label = f"c{int(comp*100)}_d{depth}"
                    r = benchmark_fwd(
                        S_tree, label, topo_fn,
                        H=args.nheads, H_kv=args.nheads_kv, D=args.headdim,
                        dtype=dtype, warmup=args.warmup, iters=args.iters,
                        varlen_baseline_ms=varlen_fwd_ms,
                        S_varlen=S_varlen, num_branches=num_branches,
                    )
                    vs_fa3 = varlen_fwd_ms / r['tree_ms'] if r['tree_ms'] > 0 else float('inf')
                    vs_fa2_str = "N/A"
                    if fa2_fwd_ms is not None:
                        vs_fa2 = fa2_fwd_ms / r['tree_ms'] if r['tree_ms'] > 0 else float('inf')
                        vs_fa2_str = f"{vs_fa2:.2f}x"
                    fa2_str = f"{fa2_fwd_ms:.3f}" if fa2_fwd_ms is not None else "N/A"
                    print(f"{S_varlen:>8} {comp*100:>5.0f}% {depth:>6} {branches:>4} "
                          f"{S_tree:>7} {prefix_frac*100:>4.0f}% "
                          f"{r['tree_ms']:>10.3f} {varlen_fwd_ms:>10.3f} {fa2_str:>10} "
                          f"{vs_fa3:>7.2f}x {vs_fa2_str:>8} "
                          f"{r['skip_pct']:>5.1f}% {r['elem_pct']:>5.1f}% "
                          f"{r['causal_pct']:>5.1f}% {r['full_pct']:>5.1f}%")
                except Exception as e:
                    print(f"{S_varlen:>8} {comp*100:>5.0f}% {depth:>6}  ERROR: {e}")

    # Backward
    if args.bwd:
        print(f"\n{'--- Backward ---':^140}")
        print(f"{'S_varlen':>8} {'Comp%':>6} {'Depth':>6} {'Br':>4} {'S_tree':>7} "
              f"{'TreeBwd(ms)':>12} {'FA3Bwd(ms)':>12} {'FA2Bwd(ms)':>12} "
              f"{'vs FA3':>8} {'vs FA2':>8}")
        print("-" * 140)

        for S_varlen in args.grid_seqlens:
            print(f"  [FA3 bwd baseline] {num_branches} seqs × {S_varlen//num_branches} tokens ... ",
                  end="", flush=True)
            varlen_bwd_ms = _compute_varlen_baseline_bwd(
                S_varlen, num_branches,
                H=args.nheads, H_kv=args.nheads_kv, D=args.headdim,
                dtype=dtype, warmup=args.warmup, iters=args.iters,
            )
            print(f"{varlen_bwd_ms:.1f} ms")

            fa2_bwd_ms = None
            if HAS_FA2:
                print(f"  [FA2 bwd baseline] {num_branches} seqs × {S_varlen//num_branches} tokens ... ",
                      end="", flush=True)
                fa2_bwd_ms = _compute_fa2_baseline_bwd(
                    S_varlen, num_branches,
                    H=args.nheads, H_kv=args.nheads_kv, D=args.headdim,
                    dtype=dtype, warmup=args.warmup, iters=args.iters,
                )
                print(f"{fa2_bwd_ms:.1f} ms")

            for comp in args.grid_compressions:
                for depth in args.grid_depths:
                    try:
                        S_tree, branches, prefix_frac = compute_grid_params(
                            comp, S_varlen, num_branches
                        )
                        topo_fn = lambda S, b=branches, p=prefix_frac, d=depth: \
                            make_parameterized_tree(S, p, b, d)
                        label = f"c{int(comp*100)}_d{depth}"
                        r = benchmark_bwd(
                            S_tree, label, topo_fn,
                            H=args.nheads, H_kv=args.nheads_kv, D=args.headdim,
                            dtype=dtype, warmup=args.warmup, iters=args.iters,
                            varlen_bwd_baseline_ms=varlen_bwd_ms,
                        )
                        vs_fa3 = varlen_bwd_ms / r['tree_bwd_ms'] if r['tree_bwd_ms'] > 0 else float('inf')
                        vs_fa2_str = "N/A"
                        fa2_str = "N/A"
                        if fa2_bwd_ms is not None:
                            vs_fa2 = fa2_bwd_ms / r['tree_bwd_ms'] if r['tree_bwd_ms'] > 0 else float('inf')
                            vs_fa2_str = f"{vs_fa2:.2f}x"
                            fa2_str = f"{fa2_bwd_ms:.3f}"
                        print(f"{S_varlen:>8} {comp*100:>5.0f}% {depth:>6} {branches:>4} "
                              f"{S_tree:>7} "
                              f"{r['tree_bwd_ms']:>12.3f} {varlen_bwd_ms:>12.3f} {fa2_str:>12} "
                              f"{vs_fa3:>7.2f}x {vs_fa2_str:>8}")
                    except Exception as e:
                        print(f"{S_varlen:>8} {comp*100:>5.0f}% {depth:>6}  ERROR: {e}")

    print(f"\n{'='*120}")
    print("Done.")


def main():
    parser = argparse.ArgumentParser(description="Benchmark tree attention vs varlen baseline")
    # Legacy mode args
    parser.add_argument("--seqlens", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    parser.add_argument("--topologies", type=str, nargs="+", default=list(TOPOLOGIES.keys()))
    # Common args
    parser.add_argument("--headdim", type=int, default=128)
    parser.add_argument("--nheads", type=int, default=16)
    parser.add_argument("--nheads-kv", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--bwd", action="store_true", help="Also benchmark backward")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16"])
    # Grid mode args
    parser.add_argument("--grid", action="store_true",
                        help="Run parameterized grid benchmark over (S_varlen, compression, depth)")
    parser.add_argument("--grid-seqlens", type=int, nargs="+",
                        default=[64*1024, 128*1024, 256*1024],
                        help="Pre-compression (varlen) token counts")
    parser.add_argument("--grid-compressions", type=float, nargs="+",
                        default=[0.5, 0.65, 0.8],
                        help="Tree compression ratios (0.5=50%% savings, 0.8=80%% savings)")
    parser.add_argument("--grid-depths", type=int, nargs="+",
                        default=[2, 4, 6, 8, 10],
                        help="Tree depths (2=root+leaves, 10=9-node chain+leaves)")
    parser.add_argument("--grid-branches", type=int, default=8,
                        help="Fixed number of branches/sequences (default: 8)")
    args = parser.parse_args()

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    if args.grid:
        run_grid_benchmark(args, dtype)
    else:
        run_legacy_benchmark(args, dtype)


if __name__ == "__main__":
    main()
