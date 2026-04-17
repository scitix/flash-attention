"""Forward correctness tests for tree attention (shared prefix mask).

Ground truth: build a dense [S, S] mask from the TreeTopology, then compute
attention with torch SDPA.  Compare against flash_attn_tree_func.

Run:
    cd hopper && pytest test_flash_attn_tree.py -x -v
"""

import math
import os
import pytest
import torch
import torch.nn.functional as F

from flash_attn_interface import (
    flash_attn_tree_func, flash_attn_tree_bwd_func, flash_attn_varlen_func,
    precompute_tree_metadata,
    compute_block_mask, compute_n_block_m_range, compute_n_block_nomask_range,
    compute_node_attn_ranges, compute_token_to_node,
    get_tile_size_bwd_sm90,
    validate_tree_topology,
)


# ---------------------------------------------------------------------------
# Tree topology generators
# ---------------------------------------------------------------------------

def make_single_node(S: int):
    """Degenerate case: one node with all S tokens (equivalent to causal)."""
    cu_node_lens = torch.tensor([0, S], dtype=torch.int32)
    node_parent = torch.tensor([-1], dtype=torch.int32)
    return cu_node_lens, node_parent


def make_binary_tree(S: int):
    """Root holds S//2 tokens, two children split the rest equally.

    Tree:       0 (root, S//2 tokens)
               / \\
              1   2  (each (S - S//2)//2 tokens)
    """
    root_len = S // 2
    remaining = S - root_len
    child_len = remaining // 2
    # Adjust so total == S
    child1_len = child_len
    child2_len = remaining - child1_len
    cu_node_lens = torch.tensor(
        [0, root_len, root_len + child1_len, root_len + child1_len + child2_len],
        dtype=torch.int32,
    )
    node_parent = torch.tensor([-1, 0, 0], dtype=torch.int32)
    return cu_node_lens, node_parent


def make_deep_chain(S: int, depth: int = 4):
    """Linear chain of `depth` nodes, tokens split roughly equally.

    Node 0 -> Node 1 -> ... -> Node (depth-1)
    """
    base = S // depth
    lengths = [base] * depth
    lengths[-1] += S - base * depth  # remainder to last
    cu = [0]
    for l in lengths:
        cu.append(cu[-1] + l)
    cu_node_lens = torch.tensor(cu, dtype=torch.int32)
    node_parent = torch.tensor([-1] + list(range(depth - 1)), dtype=torch.int32)
    return cu_node_lens, node_parent


def make_wide_fanout(S: int, fan: int = 4):
    """Root with `fan` children.

    Root gets S//(fan+1) tokens, each child gets roughly equal share of the rest.
    """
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


def make_interleaved_subtree(S: int):
    """Pathological topology where a sibling subtree is packed *between* two
    leaves of another subtree in the forest, triggering non-contiguous bm==2
    patterns in the backward block_mask.

    Tree structure (parents = [-1, 0, 1, 0, 3, 1]):
        0 (root)
        ├── 1 (A-prefix)
        │   ├── 2 (A-leaf1)         <-- packed at idx 2
        │   └── 5 (A-leaf2)         <-- packed at idx 5, AFTER node#3,4
        └── 3 (B-prefix)            <-- packed at idx 3 BETWEEN A's leaves
            └── 4 (B-leaf)          <-- packed at idx 4

    For any K-block inside node#1's own range [R, R+A):
        - nodes {1, 2, 5} see it (subtree of #1)
        - nodes {0, 3, 4} do not
    So the per-m_block bm pattern is:
        m in node#0:    bm=0
        m in node#1,2:  bm=2 (or 3 at causal boundary)
        m in node#3,4:  bm=0
        m in node#5:    bm=2      <-- NON-CONTIGUOUS 2-run!

    This mirrors the slime-trainer 3-sid pathological packing where a
    sibling sid's subtree is sandwiched between two sibling subtrees of the
    first sid. Regression for FA3_TREE_BWD_KERNEL_BUG_REPORT (2026-04-17).
    """
    # Length split: give each of the 6 nodes a meaningful share so that
    # node#1's own range spans ≥1 full K-block (kBlockN=128 for hdim=128 bwd).
    root_len = max(S // 8, 1)
    a_prefix_len = max(S // 6, 1)
    a_leaf1_len = max(S // 5, 1)
    b_prefix_len = max(S // 8, 1)
    b_leaf_len = max(S // 6, 1)
    total_so_far = root_len + a_prefix_len + a_leaf1_len + b_prefix_len + b_leaf_len
    a_leaf2_len = max(S - total_so_far, 1)
    lens = [root_len, a_prefix_len, a_leaf1_len, b_prefix_len, b_leaf_len, a_leaf2_len]
    cu = [0]
    for l in lens:
        cu.append(cu[-1] + l)
    cu_node_lens = torch.tensor(cu, dtype=torch.int32)
    node_parent = torch.tensor([-1, 0, 1, 0, 3, 1], dtype=torch.int32)
    return cu_node_lens, node_parent


def make_shared_prefix_forest(prefix_len, leaf_lens):
    """Trie shape used by slime-trainer when packing multiple samples into one
    flash_attn_tree_func call: a single shared-prefix root, with one leaf node
    per sample as a direct child.

    Layout in the flattened sequence (DFS preorder):
        [ root_prefix | leaf_0 | leaf_1 | ... | leaf_{K-1} ]

    Each leaf only sees the shared root + itself. Critically, sibling leaves
    cannot see each other, so for leaf_i with i >= 1 the visible K positions
    have HOLES (skipping leaf_0..leaf_{i-1}). This is the structural property
    that distinguishes a heterogeneous forest from the existing
    `make_wide_fanout` test (which uses equal-length siblings) — and is what
    BUG_REPORT_MIXED_LEAF_LENGTHS.md says triggers the kernel bug.

    Args:
        prefix_len: length of the shared root prefix node (> 0).
        leaf_lens:  list of leaf lengths (one per sample).

    Returns:
        cu_node_lens: [K+2], int32
        node_parent:  [K+1],  int32
    """
    cu = [0, prefix_len]
    par = [-1]  # root prefix
    for L in leaf_lens:
        cu.append(cu[-1] + L)
        par.append(0)  # parent = root prefix (node id 0)
    cu_node_lens = torch.tensor(cu, dtype=torch.int32)
    node_parent = torch.tensor(par, dtype=torch.int32)
    return cu_node_lens, node_parent


# ---------------------------------------------------------------------------
# Dense mask builder
# ---------------------------------------------------------------------------

def build_dense_tree_mask(cu_node_lens, node_parent):
    """Build a dense [S, S] bool mask from TreeTopology (vectorized).

    mask[i, j] = True means token i can attend to token j.
    Rules: token i can attend to token j iff:
      1. j <= i (causal)
      2. node(j) is an ancestor-or-self of node(i)
    """
    cu = cu_node_lens.tolist()
    par = node_parent.tolist()
    S = cu[-1]
    N = len(par)

    # Precompute ancestor set for each node (including self)
    ancestor_sets = []
    for n in range(N):
        ancestors = set()
        cur = n
        while cur != -1:
            ancestors.add(cur)
            cur = par[cur]
        ancestor_sets.append(ancestors)

    # Build token-to-node mapping
    token_to_node = torch.zeros(S, dtype=torch.long)
    for n in range(N):
        token_to_node[cu[n]:cu[n + 1]] = n

    # Vectorized mask construction:
    # For each node i, mark all ancestor nodes' token ranges as visible
    mask = torch.zeros(S, S, dtype=torch.bool)
    for node_i in range(N):
        row_start, row_end = cu[node_i], cu[node_i + 1]
        if row_start >= row_end:
            continue
        for anc in ancestor_sets[node_i]:
            col_start, col_end = cu[anc], cu[anc + 1]
            mask[row_start:row_end, col_start:col_end] = True

    # Apply causal mask: j <= i
    causal = torch.tril(torch.ones(S, S, dtype=torch.bool))
    mask = mask & causal

    return mask


# ---------------------------------------------------------------------------
# Reference attention with dense mask
# ---------------------------------------------------------------------------

def attention_ref_with_mask(q, k, v, mask, softmax_scale):
    """Compute reference attention output and LSE using a dense mask.

    Args:
        q: [1, S, H, D]
        k: [1, S, H_kv, D]
        v: [1, S, H_kv, D]
        mask: [S, S] bool — True = attend
        softmax_scale: float

    Returns:
        out: [1, S, H, D]
        lse: [1, H, S]
    """
    S = q.shape[1]
    H = q.shape[2]
    H_kv = k.shape[2]
    D = q.shape[3]

    # Expand GQA: repeat k/v heads to match q heads
    repeat_factor = H // H_kv
    if repeat_factor > 1:
        k = k.repeat_interleave(repeat_factor, dim=2)  # [1, S, H, D]
        v = v.repeat_interleave(repeat_factor, dim=2)

    # Compute in float32 for accuracy
    q_f = q.float().squeeze(0).permute(1, 0, 2)  # [H, S, D]
    k_f = k.float().squeeze(0).permute(1, 0, 2)  # [H, S, D]
    v_f = v.float().squeeze(0).permute(1, 0, 2)  # [H, S, D]

    # QK^T
    scores = torch.bmm(q_f, k_f.transpose(1, 2)) * softmax_scale  # [H, S, S]

    # Apply mask: set masked positions to -inf
    mask_expanded = mask.to(q.device).unsqueeze(0).expand(H, -1, -1)  # [H, S, S]
    scores = scores.masked_fill(~mask_expanded, float("-inf"))

    # LSE = log(sum(exp(scores)))
    lse = torch.logsumexp(scores, dim=-1)  # [H, S]

    # Softmax + weighted sum
    attn = torch.softmax(scores, dim=-1)
    # Handle all-masked rows (NaN from softmax of all -inf)
    attn = attn.nan_to_num(0.0)
    out = torch.bmm(attn, v_f)  # [H, S, D]

    out = out.permute(1, 0, 2).unsqueeze(0)  # [1, S, H, D]
    lse = lse.unsqueeze(0)  # [1, H, S]

    return out, lse


# ---------------------------------------------------------------------------
# Test topology configurations
# ---------------------------------------------------------------------------

TOPOLOGY_FACTORIES = {
    "single_node": make_single_node,
    "binary": make_binary_tree,
    "deep_chain": make_deep_chain,
    "wide_fanout": make_wide_fanout,
    "interleaved_subtree": make_interleaved_subtree,
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_validate_tree_topology_accepts_legal_inputs():
    """Every topology in TOPOLOGY_FACTORIES must pass validation unchanged."""
    for name, factory in TOPOLOGY_FACTORIES.items():
        cu, par = factory(512)
        validate_tree_topology(cu, par)  # should not raise


def test_validate_tree_topology_rejects_malformed_inputs():
    """Each illegal-input category must be rejected with a clear ValueError.

    These are the exact failure modes that would otherwise silently corrupt
    gradients or hang (cycle → infinite loop in compute_node_attn_ranges).
    """
    # Shape mismatch
    with pytest.raises(ValueError, match="must equal node_parent length"):
        validate_tree_topology(
            torch.tensor([0, 10, 20], dtype=torch.int32),
            torch.tensor([-1, 0, 1], dtype=torch.int32),  # len 3, needs cu len 4
        )
    # cu_node_lens[0] != 0
    with pytest.raises(ValueError, match=r"cu_node_lens\[0\] must be 0"):
        validate_tree_topology(
            torch.tensor([5, 10], dtype=torch.int32),
            torch.tensor([-1], dtype=torch.int32),
        )
    # Non-monotonic cu_node_lens
    with pytest.raises(ValueError, match="non-decreasing"):
        validate_tree_topology(
            torch.tensor([0, 20, 10], dtype=torch.int32),
            torch.tensor([-1, 0], dtype=torch.int32),
        )
    # Out-of-range parent
    with pytest.raises(ValueError, match="out of range"):
        validate_tree_topology(
            torch.tensor([0, 10, 20], dtype=torch.int32),
            torch.tensor([-1, 5], dtype=torch.int32),  # parent=5 but N=2
        )
    # Self-loop
    with pytest.raises(ValueError, match="self-loop"):
        validate_tree_topology(
            torch.tensor([0, 10, 20], dtype=torch.int32),
            torch.tensor([-1, 1], dtype=torch.int32),
        )
    # No root
    with pytest.raises(ValueError, match="no root"):
        validate_tree_topology(
            torch.tensor([0, 10, 20], dtype=torch.int32),
            torch.tensor([1, 0], dtype=torch.int32),  # mutual reference, no -1
        )
    # Cycle
    with pytest.raises(ValueError, match="cycle"):
        validate_tree_topology(
            torch.tensor([0, 10, 20, 30], dtype=torch.int32),
            torch.tensor([-1, 2, 1], dtype=torch.int32),  # 1 ↔ 2
        )


@pytest.mark.parametrize("topology", list(TOPOLOGY_FACTORIES.keys()))
@pytest.mark.parametrize("seqlen", [512, 1536])
def test_tree_bwd_nomask_range_is_strictly_contiguous(seqlen, topology):
    """Phase 2 of the tree backward hard-codes current_bm=2 across
    [nomask_start, nomask_end), so that interval MUST contain only bm==2
    blocks. A stale version of compute_n_block_nomask_range returned
    [first_2, last_2+1) without checking the interior, which silently leaked
    invisible K-token gradients when a sibling subtree was packed between two
    branches of another subtree (pathological 3-sid topology, see
    FA3_TREE_BWD_KERNEL_BUG_REPORT.md, 2026-04-17).
    """
    cu_node_lens, node_parent = TOPOLOGY_FACTORIES[topology](seqlen)
    node_ranges, node_num_ranges, _ = compute_node_attn_ranges(cu_node_lens, node_parent)
    token_to_node = compute_token_to_node(cu_node_lens)
    kBlockM, kBlockN = get_tile_size_bwd_sm90(headdim=128)
    block_mask, _ = compute_block_mask(
        cu_node_lens, node_parent, node_ranges, node_num_ranges, token_to_node,
        kBlockM=kBlockM, kBlockN=kBlockN,
    )
    S = int(cu_node_lens[-1].item())
    num_q_blocks = (S + kBlockM - 1) // kBlockM
    num_k_blocks = (S + kBlockN - 1) // kBlockN
    m_range = compute_n_block_m_range(block_mask, num_q_blocks, num_k_blocks)
    nomask = compute_n_block_nomask_range(block_mask, m_range, num_k_blocks)
    for n in range(num_k_blocks):
        s = int(nomask[n, 0].item())
        e = int(nomask[n, 1].item())
        if s < e:
            interior = block_mask[s:e, n].tolist()
            non_two = [(s + i, v) for i, v in enumerate(interior) if v != 2]
            assert not non_two, (
                f"[{topology} S={S}] n_block={n}: nomask range [{s},{e}) contains "
                f"non-bm==2 entries {non_two[:5]} — Phase 2 would skip mask on these"
            )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("topology", ["single_node", "binary", "deep_chain", "wide_fanout"])
@pytest.mark.parametrize("seqlen", [128, 512, 2048])
def test_flash_attn_tree_output(seqlen, topology, dtype):
    """Test tree attention forward output against dense-mask reference."""
    device = "cuda"
    torch.manual_seed(42)

    nheads = 4
    nheads_kv = 2  # GQA
    d = 128
    batch_size = 1

    # Build tree topology
    factory = TOPOLOGY_FACTORIES[topology]
    cu_node_lens, node_parent = factory(seqlen)
    actual_S = cu_node_lens[-1].item()

    # Generate QKV
    q = torch.randn(batch_size, actual_S, nheads, d, device=device, dtype=dtype)
    k = torch.randn(batch_size, actual_S, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(batch_size, actual_S, nheads_kv, d, device=device, dtype=dtype)

    softmax_scale = 1.0 / math.sqrt(d)

    # --- Flash Attention tree kernel ---
    out_fa, lse_fa = flash_attn_tree_func(
        q, k, v, cu_node_lens, node_parent, softmax_scale=softmax_scale
    )

    # --- Reference with dense mask ---
    mask = build_dense_tree_mask(cu_node_lens, node_parent)
    out_ref, lse_ref = attention_ref_with_mask(q, k, v, mask, softmax_scale)
    out_ref = out_ref.to(dtype)

    # --- Compare output ---
    max_diff = (out_fa - out_ref).abs().max().item()
    mean_diff = (out_fa - out_ref).abs().mean().item()
    print(f"\n[{topology}, S={actual_S}, {dtype}] output max diff: {max_diff:.6f}, mean diff: {mean_diff:.6f}")

    # FA3 standard causal gives max_diff ~0.008 for bf16.
    # Use atol derived from FP rounding (same pattern as FA3's existing tests).
    fwd_atol = 2 * (out_ref + 0.3 - 0.3 - out_ref).abs().max().item()
    atol = max(fwd_atol, 1e-3)
    if max_diff > atol:
        # Diagnostic: find which positions have large errors
        diff = (out_fa - out_ref).abs()  # [B, S, H, D]
        per_pos = diff.amax(dim=(0, 2, 3))  # [S] max over batch, head, dim
        bad_positions = (per_pos > atol).nonzero(as_tuple=True)[0]
        print(f"  Bad positions (>{atol:.4f}): {bad_positions.tolist()}")
        if len(bad_positions) > 0:
            # Show per-head max diff for worst position
            worst_pos = bad_positions[0].item()
            per_head = diff[0, worst_pos, :, :].amax(dim=-1)  # [H]
            print(f"  Worst pos {worst_pos}: per-head max diff = {per_head.tolist()}")
            # Show which node this position belongs to
            for i in range(len(cu_node_lens) - 1):
                if cu_node_lens[i] <= worst_pos < cu_node_lens[i+1]:
                    print(f"  Position {worst_pos} belongs to node {i} (range [{cu_node_lens[i]}, {cu_node_lens[i+1]}))")
                    break
    assert max_diff <= atol, f"Output max diff too large: {max_diff:.6f} > atol {atol:.6f}"

    # --- Compare LSE ---
    # lse_fa: [1, H, S], lse_ref: [1, H, S] (float32)
    lse_fa_f = lse_fa.float()
    # Filter out -inf positions (rows with no visible tokens)
    finite_mask = torch.isfinite(lse_ref)
    if finite_mask.any():
        lse_diff = (lse_fa_f[finite_mask] - lse_ref[finite_mask]).abs()
        lse_max_diff = lse_diff.max().item()
        print(f"[{topology}, S={actual_S}, {dtype}] LSE max diff: {lse_max_diff:.6f}")
        assert lse_max_diff < 1e-3, f"LSE mismatch: max diff {lse_max_diff}"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_flash_attn_tree_single_node_matches_causal(dtype):
    """Single-node tree should produce identical results to standard causal attention."""
    device = "cuda"
    torch.manual_seed(123)

    S = 256
    nheads = 4
    nheads_kv = 4  # MHA
    d = 128
    batch_size = 1

    cu_node_lens = torch.tensor([0, S], dtype=torch.int32)
    node_parent = torch.tensor([-1], dtype=torch.int32)

    q = torch.randn(batch_size, S, nheads, d, device=device, dtype=dtype)
    k = torch.randn(batch_size, S, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(batch_size, S, nheads_kv, d, device=device, dtype=dtype)

    softmax_scale = 1.0 / math.sqrt(d)

    out_tree, lse_tree = flash_attn_tree_func(
        q, k, v, cu_node_lens, node_parent, softmax_scale=softmax_scale
    )

    # Reference: standard causal via dense lower-triangular mask
    causal_mask = torch.tril(torch.ones(S, S, dtype=torch.bool))
    out_ref, lse_ref = attention_ref_with_mask(q, k, v, causal_mask, softmax_scale)
    out_ref = out_ref.to(dtype)

    max_diff = (out_tree - out_ref).abs().max().item()
    fwd_atol = 2 * (out_ref + 0.3 - 0.3 - out_ref).abs().max().item()
    atol = max(fwd_atol, 1e-3)
    print(f"\n[single_node_causal, S={S}, {dtype}] max diff: {max_diff:.6f}, atol: {atol:.6f}")
    assert max_diff <= atol, f"Single-node tree != causal: max diff {max_diff}"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_flash_attn_tree_mqa(dtype):
    """Test tree attention with MQA (single KV head)."""
    device = "cuda"
    torch.manual_seed(77)

    S = 256
    nheads = 8
    nheads_kv = 1  # MQA
    d = 128

    cu_node_lens, node_parent = make_binary_tree(S)
    actual_S = cu_node_lens[-1].item()

    q = torch.randn(1, actual_S, nheads, d, device=device, dtype=dtype)
    k = torch.randn(1, actual_S, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(1, actual_S, nheads_kv, d, device=device, dtype=dtype)

    softmax_scale = 1.0 / math.sqrt(d)

    out_fa, lse_fa = flash_attn_tree_func(
        q, k, v, cu_node_lens, node_parent, softmax_scale=softmax_scale
    )

    mask = build_dense_tree_mask(cu_node_lens, node_parent)
    out_ref, lse_ref = attention_ref_with_mask(q, k, v, mask, softmax_scale)
    out_ref = out_ref.to(dtype)

    max_diff = (out_fa - out_ref).abs().max().item()
    fwd_atol = 2 * (out_ref + 0.3 - 0.3 - out_ref).abs().max().item()
    atol = max(fwd_atol, 1e-3)
    print(f"\n[MQA binary, S={actual_S}, {dtype}] max diff: {max_diff:.6f}")
    assert max_diff <= atol


@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("seqlen", [200, 300, 500])
def test_flash_attn_tree_packgqa(seqlen, dtype):
    """Test tree attention with GQA and misaligned seqlen to trigger PackGQA."""
    device = "cuda"
    torch.manual_seed(42)

    nheads = 16
    nheads_kv = 2  # GQA ratio 8:1
    d = 128

    cu_node_lens, node_parent = make_binary_tree(seqlen)
    actual_S = cu_node_lens[-1].item()

    q = torch.randn(1, actual_S, nheads, d, device=device, dtype=dtype)
    k = torch.randn(1, actual_S, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(1, actual_S, nheads_kv, d, device=device, dtype=dtype)

    softmax_scale = 1.0 / math.sqrt(d)

    out_fa, lse_fa = flash_attn_tree_func(
        q, k, v, cu_node_lens, node_parent, softmax_scale=softmax_scale
    )

    mask = build_dense_tree_mask(cu_node_lens, node_parent)
    out_ref, lse_ref = attention_ref_with_mask(q, k, v, mask, softmax_scale)
    out_ref = out_ref.to(dtype)

    max_diff = (out_fa - out_ref).abs().max().item()
    fwd_atol = 2 * (out_ref + 0.3 - 0.3 - out_ref).abs().max().item()
    atol = max(fwd_atol, 1e-3)
    print(f"\n[PackGQA S={actual_S}, H={nheads}, H_kv={nheads_kv}, {dtype}] max diff: {max_diff:.6f}")
    assert max_diff <= atol, f"max_diff {max_diff} > atol {atol}"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_flash_attn_tree_hdim64(dtype):
    """Test with head_dim=64."""
    device = "cuda"
    torch.manual_seed(99)

    S = 256
    nheads = 4
    nheads_kv = 2
    d = 64

    cu_node_lens, node_parent = make_wide_fanout(S, fan=3)
    actual_S = cu_node_lens[-1].item()

    q = torch.randn(1, actual_S, nheads, d, device=device, dtype=dtype)
    k = torch.randn(1, actual_S, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(1, actual_S, nheads_kv, d, device=device, dtype=dtype)

    softmax_scale = 1.0 / math.sqrt(d)

    out_fa, _ = flash_attn_tree_func(
        q, k, v, cu_node_lens, node_parent, softmax_scale=softmax_scale
    )

    mask = build_dense_tree_mask(cu_node_lens, node_parent)
    out_ref, _ = attention_ref_with_mask(q, k, v, mask, softmax_scale)
    out_ref = out_ref.to(dtype)

    max_diff = (out_fa - out_ref).abs().max().item()
    fwd_atol = 2 * (out_ref + 0.3 - 0.3 - out_ref).abs().max().item()
    atol = max(fwd_atol, 1e-3)
    print(f"\n[hdim64 wide_fanout, S={actual_S}, {dtype}] max diff: {max_diff:.6f}")
    assert max_diff <= atol


# ---------------------------------------------------------------------------
# Mixed-leaf-length forest reproducer (BUG_REPORT_MIXED_LEAF_LENGTHS.md)
# ---------------------------------------------------------------------------
#
# slime-trainer packs multiple independent samples into ONE flash_attn_tree_func
# call as a forest of disjoint prefix→leaf chains. The bug fires when the
# leaves in the same call have different lengths: one leaf gets the right
# answer, the other gets a deterministic wrong answer (max abs diff ~2.76 on
# log_probs in the minimal case, ~15 in the worst case where the long leaf is
# at index 0). Pure forests (all leaves same length) are bitwise correct.
#
# These tests construct exactly that layout and assert per-leaf correctness
# against the dense-mask reference, so we can iterate on the kernel fix
# without going through the full slime-trainer cluster benchmark.
#
# Real-world shape from the report: leaf lengths 485 / 6344, prefix lengths
# 3063 / 1375. We test that exact pair plus several smaller variants that
# preserve the heterogeneity property (different leaf lengths in one call).


# Each entry is a (prefix_len, leaf_lens) tuple describing a single
# shared-prefix forest (one root node + K sibling leaves). The sibling-with-
# holes layout is the property that distinguishes this from the existing
# wide_fanout test (equal-length children).
#
# The "real_*" entries are the EXACT shapes that the slime-trainer trie
# builder produces from
# `/mnt/hisys-data/yhuai/slime-trainer/bug_repro_fa3_tree/{ab_min,abab,baba}.pt`:
# A and B share a 727-token system prefix; after `_compress_trie` sorts
# children by token key, A's unique 2821 tokens come first and B's unique
# 6992 tokens come second. The smaller "abN_*" entries reproduce the same
# structural property (heterogeneous siblings + shared prefix) at smaller
# sizes so failure → repro → fix iteration is cheap.
MIXED_LEAF_FORESTS = {
    # Real shapes from ab_min.pt / abab_x32.pt / baba_x32.pt (extracted via
    # slime-trainer's _compress_trie + build_tree_topology). All three .pt
    # files produce the same trie shape after DP=2 load balance, since each
    # rank ends up with one A and one B sequence regardless of source order.
    "real_ab_min": (727, [2821, 6992]),
    # Smaller variants — same structural property, faster compile/run.
    "shared64_a64_b512":  (64,  [64, 512]),
    "shared64_a512_b64":  (64,  [512, 64]),
    "shared8_a32_b256":   (8,   [32, 256]),
    "shared8_a256_b32":   (8,   [256, 32]),
    # 4-leaf shared-prefix forest (mixed lengths) — analogue of abab/baba.
    "shared64_x4_mixed":  (64,  [64, 512, 64, 512]),
    "shared64_x4_baba":   (64,  [512, 64, 512, 64]),
    # Homogeneous controls — should always pass.
    "shared64_pure_64":   (64,  [64, 64]),
    "shared64_pure_512":  (64,  [512, 512]),
}


@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("use_precomputed", [False, True],
                          ids=["inline_metadata", "precomputed_metadata"])
@pytest.mark.parametrize("forest_name", list(MIXED_LEAF_FORESTS.keys()))
@pytest.mark.parametrize(
    "heads",
    [
        (4, 4),    # MHA
        (16, 2),   # GQA 8:1 (slime-trainer Qwen3-1.7B per-rank shape after TP=2)
        (8, 4),    # GQA 2:1 (alt slime per-rank shape)
    ],
    ids=["mha", "gqa8to1", "gqa2to1"],
)
def test_flash_attn_tree_mixed_leaf_lengths(forest_name, heads, use_precomputed, dtype):
    """Shared-prefix forest with sibling leaves of different lengths.

    Reproduces BUG_REPORT_MIXED_LEAF_LENGTHS.md. Asserts per-leaf max-abs
    diff vs dense-mask reference is below bf16 noise floor for every leaf.
    """
    device = "cuda"
    torch.manual_seed(2026)
    nheads, nheads_kv = heads
    d = 128

    prefix_len, leaf_lens = MIXED_LEAF_FORESTS[forest_name]
    cu_node_lens, node_parent = make_shared_prefix_forest(prefix_len, leaf_lens)
    actual_S = cu_node_lens[-1].item()

    q = torch.randn(1, actual_S, nheads, d, device=device, dtype=dtype)
    k = torch.randn(1, actual_S, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(1, actual_S, nheads_kv, d, device=device, dtype=dtype)

    softmax_scale = 1.0 / math.sqrt(d)

    if use_precomputed:
        # Mirror slime-trainer's path: precompute metadata once on the cu/par
        # tensors and pass via tree_metadata=. This exercises the precompute
        # branch (potentially different from the inline-compute branch).
        tree_meta = precompute_tree_metadata(
            cu_node_lens, node_parent, headdim=d, headdim_v=d, device=q.device
        )
        out_fa, lse_fa = flash_attn_tree_func(
            q, k, v, cu_node_lens, node_parent,
            softmax_scale=softmax_scale, tree_metadata=tree_meta,
        )
    else:
        out_fa, lse_fa = flash_attn_tree_func(
            q, k, v, cu_node_lens, node_parent, softmax_scale=softmax_scale
        )

    mask = build_dense_tree_mask(cu_node_lens, node_parent)
    out_ref, lse_ref = attention_ref_with_mask(q, k, v, mask, softmax_scale)
    out_ref_dt = out_ref.to(dtype)

    fwd_atol = 2 * (out_ref_dt + 0.3 - 0.3 - out_ref_dt).abs().max().item()
    atol = max(fwd_atol, 5e-3)

    # Per-leaf diagnostics: walk every node and report max-abs / mean-abs.
    cu = cu_node_lens.tolist()
    par = node_parent.tolist()
    diff = (out_fa - out_ref_dt).abs()  # [1, S, H, D]
    print(
        f"\n[{forest_name}, heads={heads}, S={actual_S}] "
        f"global max_diff={diff.max().item():.6f} atol={atol:.6f}"
    )
    overall_bad = []
    for n_id, parent in enumerate(par):
        s, e = cu[n_id], cu[n_id + 1]
        if e <= s:
            continue
        node_diff = diff[0, s:e].max().item()
        kind = "leaf" if parent != -1 else "prefix"
        flag = "  OK" if node_diff <= atol else "  ❌"
        print(f"  node{n_id:2d} ({kind:6s}) range=[{s:5d},{e:5d}) "
              f"max_diff={node_diff:.6f}{flag}")
        if node_diff > atol:
            overall_bad.append((n_id, node_diff))

    assert not overall_bad, (
        f"{forest_name}: {len(overall_bad)} nodes have diff > atol={atol:.4f}: "
        + ", ".join(f"node{n}={d:.4f}" for n, d in overall_bad)
    )


# ---------------------------------------------------------------------------
# End-to-end repro using the slime-trainer trie tensors directly.
# ---------------------------------------------------------------------------
#
# `hopper/test_data_mixed_leaf_lens.pt` is a small (~5KB) dump of the actual
# (cu_node_lens, node_parent) tensors that the slime-trainer trie builder
# produces from `bug_repro_fa3_tree/{ab_min,abab,baba}.pt` after DP=2 load
# balancing. We import them here so the kernel test sees byte-identical
# topology to the cluster failure, with no need to re-run slime-trainer's
# pipeline (which depends on Megatron / Ray / SGLang and a real GPU).

@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize(
    "heads",
    [
        (4, 4),
        (16, 2),
    ],
    ids=["mha", "gqa8to1"],
)
@pytest.mark.parametrize("name_rank", [
    ("ab_min", 0), ("ab_min", 1),
    ("abab",   0), ("abab",   1),
    ("baba",   0), ("baba",   1),
])
def test_flash_attn_tree_slime_real_topologies(name_rank, heads, dtype):
    """Run flash_attn_tree_func on the literal slime trie topologies.

    Skipped if `hopper/test_data_mixed_leaf_lens.pt` is not present (it is
    generated offline by extract_tree.py from the .pt files in
    /mnt/hisys-data/yhuai/slime-trainer/bug_repro_fa3_tree/).
    """
    import os
    data_path = os.path.join(os.path.dirname(__file__), "test_data_mixed_leaf_lens.pt")
    if not os.path.exists(data_path):
        pytest.skip(f"slime trie dump not found at {data_path}")
    name, rank = name_rank
    blob = torch.load(data_path, map_location="cpu", weights_only=False)
    if name not in blob:
        pytest.skip(f"name {name} not in dump")
    entry = blob[name][rank]
    cu_node_lens = entry["cu_node_lens"]
    node_parent = entry["node_parent"]
    S = int(cu_node_lens[-1].item())

    device = "cuda"
    torch.manual_seed(2026)
    nheads, nheads_kv = heads
    d = 128

    q = torch.randn(1, S, nheads, d, device=device, dtype=dtype)
    k = torch.randn(1, S, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(1, S, nheads_kv, d, device=device, dtype=dtype)
    softmax_scale = 1.0 / math.sqrt(d)

    out_fa, _ = flash_attn_tree_func(
        q, k, v, cu_node_lens, node_parent, softmax_scale=softmax_scale
    )
    mask = build_dense_tree_mask(cu_node_lens, node_parent)
    out_ref, _ = attention_ref_with_mask(q, k, v, mask, softmax_scale)
    out_ref_dt = out_ref.to(dtype)

    diff = (out_fa - out_ref_dt).abs()
    fwd_atol = 2 * (out_ref_dt + 0.3 - 0.3 - out_ref_dt).abs().max().item()
    atol = max(fwd_atol, 5e-3)

    cu = cu_node_lens.tolist()
    par = node_parent.tolist()
    print(f"\n[slime {name} rank{rank} heads={heads}] S={S} nodes={len(par)} "
          f"global_max_diff={diff.max().item():.6f} atol={atol:.6f}")
    bad = []
    for nid, parent in enumerate(par):
        s, e = cu[nid], cu[nid + 1]
        if e <= s:
            continue
        nd = diff[0, s:e].max().item()
        kind = "root" if parent == -1 else f"child(p={parent})"
        flag = "OK" if nd <= atol else "❌"
        print(f"  node{nid:2d} {kind:12s} [{s:6d},{e:6d}) len={e-s:5d} max_diff={nd:.6f} {flag}")
        if nd > atol:
            bad.append((nid, nd))
    assert not bad, f"slime {name} rank{rank}: bad nodes {bad}"


# ---------------------------------------------------------------------------
# Backward reference
# ---------------------------------------------------------------------------

def attention_bwd_ref_with_mask(q, k, v, mask, softmax_scale):
    """Compute reference backward (dq, dk, dv) using autograd on dense-mask attention.

    Args:
        q: [1, S, H, D] with requires_grad=True
        k: [1, S, H_kv, D] with requires_grad=True
        v: [1, S, H_kv, D_v] with requires_grad=True
        mask: [S, S] bool
        softmax_scale: float

    Returns:
        out: [1, S, H, D_v]
        dq, dk, dv: gradients with same shapes as q, k, v
    """
    S = q.shape[1]
    H = q.shape[2]
    H_kv = k.shape[2]

    # Expand GQA
    repeat_factor = H // H_kv
    if repeat_factor > 1:
        k_exp = k.repeat_interleave(repeat_factor, dim=2)
        v_exp = v.repeat_interleave(repeat_factor, dim=2)
    else:
        k_exp = k
        v_exp = v

    q_f = q.float().squeeze(0).permute(1, 0, 2)  # [H, S, D]
    k_f = k_exp.float().squeeze(0).permute(1, 0, 2)
    v_f = v_exp.float().squeeze(0).permute(1, 0, 2)

    q_f.requires_grad_(True)
    k_f.requires_grad_(True)
    v_f.requires_grad_(True)

    scores = torch.bmm(q_f, k_f.transpose(1, 2)) * softmax_scale
    mask_expanded = mask.to(q.device).unsqueeze(0).expand(H, -1, -1)
    scores = scores.masked_fill(~mask_expanded, float("-inf"))

    attn = torch.softmax(scores, dim=-1)
    attn = attn.nan_to_num(0.0)
    out_f = torch.bmm(attn, v_f)  # [H, S, D_v]

    # Generate random dout for backward
    dout = torch.randn_like(out_f)
    out_f.backward(dout)

    dq_ref = q_f.grad.permute(1, 0, 2).unsqueeze(0)  # [1, S, H, D]
    dk_ref_exp = k_f.grad.permute(1, 0, 2).unsqueeze(0)  # [1, S, H, D]
    dv_ref_exp = v_f.grad.permute(1, 0, 2).unsqueeze(0)  # [1, S, H, D_v]

    # Contract GQA: sum expanded heads back to kv heads
    if repeat_factor > 1:
        dk_ref = dk_ref_exp.view(1, S, H_kv, repeat_factor, -1).sum(dim=3)
        dv_ref = dv_ref_exp.view(1, S, H_kv, repeat_factor, -1).sum(dim=3)
    else:
        dk_ref = dk_ref_exp
        dv_ref = dv_ref_exp

    out_result = out_f.permute(1, 0, 2).unsqueeze(0)  # [1, S, H, D_v]
    dout_result = dout.permute(1, 0, 2).unsqueeze(0)  # [1, S, H, D_v]

    return out_result, dout_result, dq_ref, dk_ref, dv_ref


# ---------------------------------------------------------------------------
# Backward Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("topology", ["single_node", "binary", "deep_chain", "wide_fanout"])
@pytest.mark.parametrize("seqlen", [128, 512])
def test_flash_attn_tree_backward(seqlen, topology, dtype):
    """Test tree attention backward (dq, dk, dv) against dense-mask reference."""
    device = "cuda"
    torch.manual_seed(42)

    nheads = 4
    nheads_kv = 2  # GQA
    d = 128
    batch_size = 1

    factory = TOPOLOGY_FACTORIES[topology]
    cu_node_lens, node_parent = factory(seqlen)
    actual_S = cu_node_lens[-1].item()

    q = torch.randn(batch_size, actual_S, nheads, d, device=device, dtype=dtype)
    k = torch.randn(batch_size, actual_S, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(batch_size, actual_S, nheads_kv, d, device=device, dtype=dtype)

    softmax_scale = 1.0 / math.sqrt(d)

    # --- Reference backward ---
    mask = build_dense_tree_mask(cu_node_lens, node_parent)
    out_ref, dout_ref, dq_ref, dk_ref, dv_ref = attention_bwd_ref_with_mask(
        q, k, v, mask, softmax_scale
    )

    # --- Flash Attention forward ---
    out_fa, lse_fa = flash_attn_tree_func(
        q, k, v, cu_node_lens, node_parent, softmax_scale=softmax_scale
    )

    # --- Flash Attention backward ---
    dout_gpu = dout_ref.to(device).to(dtype)
    dq_fa, dk_fa, dv_fa = flash_attn_tree_bwd_func(
        dout_gpu, q, k, v, out_fa, lse_fa,
        cu_node_lens, node_parent,
        softmax_scale=softmax_scale,
    )

    # --- Compare ---
    dq_ref_dtype = dq_ref.to(dtype).to(device)
    dk_ref_dtype = dk_ref.to(dtype).to(device)
    dv_ref_dtype = dv_ref.to(dtype).to(device)

    dq_diff = (dq_fa - dq_ref_dtype).abs().max().item()
    dk_diff = (dk_fa - dk_ref_dtype).abs().max().item()
    dv_diff = (dv_fa - dv_ref_dtype).abs().max().item()
    print(f"\n[bwd {topology}, S={actual_S}, {dtype}] dq max diff: {dq_diff:.6f}, dk: {dk_diff:.6f}, dv: {dv_diff:.6f}")

    atol = 0.05  # bf16 backward tolerance (dv typically ~0.03 due to bf16 rounding)
    assert dq_diff <= atol, f"dq max diff too large: {dq_diff:.6f}"
    assert dk_diff <= atol, f"dk max diff too large: {dk_diff:.6f}"
    assert dv_diff <= atol, f"dv max diff too large: {dv_diff:.6f}"


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_flash_attn_tree_backward_hdim64(dtype):
    """Test backward with head_dim=64."""
    device = "cuda"
    torch.manual_seed(99)

    S = 256
    nheads = 4
    nheads_kv = 2
    d = 64

    cu_node_lens, node_parent = make_binary_tree(S)
    actual_S = cu_node_lens[-1].item()

    q = torch.randn(1, actual_S, nheads, d, device=device, dtype=dtype)
    k = torch.randn(1, actual_S, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(1, actual_S, nheads_kv, d, device=device, dtype=dtype)

    softmax_scale = 1.0 / math.sqrt(d)

    mask = build_dense_tree_mask(cu_node_lens, node_parent)
    out_ref, dout_ref, dq_ref, dk_ref, dv_ref = attention_bwd_ref_with_mask(
        q, k, v, mask, softmax_scale
    )

    out_fa, lse_fa = flash_attn_tree_func(
        q, k, v, cu_node_lens, node_parent, softmax_scale=softmax_scale
    )

    dout_gpu = dout_ref.to(device).to(dtype)
    dq_fa, dk_fa, dv_fa = flash_attn_tree_bwd_func(
        dout_gpu, q, k, v, out_fa, lse_fa,
        cu_node_lens, node_parent,
        softmax_scale=softmax_scale,
    )

    dq_ref_dtype = dq_ref.to(dtype).to(device)
    dk_ref_dtype = dk_ref.to(dtype).to(device)
    dv_ref_dtype = dv_ref.to(dtype).to(device)

    dq_diff = (dq_fa - dq_ref_dtype).abs().max().item()
    dk_diff = (dk_fa - dk_ref_dtype).abs().max().item()
    dv_diff = (dv_fa - dv_ref_dtype).abs().max().item()
    print(f"\n[bwd hdim64, S={actual_S}, {dtype}] dq: {dq_diff:.6f}, dk: {dk_diff:.6f}, dv: {dv_diff:.6f}")

    atol = 0.05  # bf16 backward tolerance
    assert dq_diff <= atol
    assert dk_diff <= atol
    assert dv_diff <= atol


# ---------------------------------------------------------------------------
# Varlen equivalence helpers
# ---------------------------------------------------------------------------

def get_leaf_branches(cu_node_lens, node_parent):
    """Get root-to-leaf paths for each leaf node in the tree.

    Returns list of (leaf_id, [global_token_indices_root_to_leaf]).
    """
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
        path.reverse()  # root to leaf order

        indices = []
        for node in path:
            indices.extend(range(cu[node], cu[node + 1]))
        branches.append((leaf, indices))

    return branches


def expand_tree_to_varlen(q, k, v, cu_node_lens, node_parent):
    """Expand tree into varlen packed format: one causal sequence per leaf branch.

    Prefix tokens are duplicated for each branch that includes them.

    Args:
        q, k, v: [1, S, H, D] tree attention inputs
        cu_node_lens, node_parent: tree topology

    Returns:
        q_packed, k_packed, v_packed: [total_tokens, H, D] / [total_tokens, H_kv, D]
        cu_seqlens: [num_branches+1], int32, on same device as q
        max_seqlen: int
        branches: list of (leaf_id, [global_token_indices])
    """
    branches = get_leaf_branches(cu_node_lens, node_parent)

    q_2d = q.squeeze(0)  # [S, H, D]
    k_2d = k.squeeze(0)
    v_2d = v.squeeze(0)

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
# Varlen equivalence tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("topology", ["single_node", "binary", "deep_chain", "wide_fanout"])
@pytest.mark.parametrize("seqlen", [128, 512])
def test_flash_attn_tree_fwd_vs_varlen(seqlen, topology, dtype):
    """Tree attention forward should match varlen causal with expanded prefix."""
    device = "cuda"
    torch.manual_seed(42)

    nheads = 4
    nheads_kv = 2  # GQA
    d = 128

    cu_node_lens, node_parent = TOPOLOGY_FACTORIES[topology](seqlen)
    S = cu_node_lens[-1].item()

    q = torch.randn(1, S, nheads, d, device=device, dtype=dtype)
    k = torch.randn(1, S, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(1, S, nheads_kv, d, device=device, dtype=dtype)
    softmax_scale = 1.0 / math.sqrt(d)

    # Tree forward
    out_tree, _ = flash_attn_tree_func(
        q, k, v, cu_node_lens, node_parent, softmax_scale=softmax_scale
    )

    # Varlen forward
    q_p, k_p, v_p, cu_seqlens, max_seqlen, branches = expand_tree_to_varlen(
        q, k, v, cu_node_lens, node_parent
    )
    with torch.no_grad():
        result = flash_attn_varlen_func(
            q_p, k_p, v_p, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
            softmax_scale=softmax_scale, causal=True,
        )
    out_vl = result[0] if isinstance(result, tuple) else result

    # Compare per-branch: tree output vs varlen output at corresponding positions
    max_diff = 0.0
    for b_idx, (_leaf, indices) in enumerate(branches):
        start = cu_seqlens[b_idx].item()
        end = cu_seqlens[b_idx + 1].item()
        global_idx = torch.tensor(indices, dtype=torch.long, device=device)
        tree_branch = out_tree[0, global_idx]   # [branch_len, H, D]
        vl_branch = out_vl[start:end]           # [branch_len, H, D]
        diff = (tree_branch - vl_branch).abs().max().item()
        max_diff = max(max_diff, diff)

    print(f"\n[fwd_vs_varlen {topology}, S={S}, {dtype}] max diff: {max_diff:.6f}")

    fwd_atol = 2 * (out_tree + 0.3 - 0.3 - out_tree).abs().max().item()
    atol = max(fwd_atol, 1e-3)
    assert max_diff <= atol, f"Tree vs varlen fwd diff: {max_diff:.6f} > atol {atol:.6f}"


@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize(
    "topology",
    ["single_node", "binary", "deep_chain", "wide_fanout", "interleaved_subtree"],
)
@pytest.mark.parametrize("seqlen", [128, 512, 1536])
def test_flash_attn_tree_bwd_vs_varlen(seqlen, topology, dtype):
    """Tree attention backward should match varlen causal backward with prefix grad accumulation.

    Key insight for dOut mapping: prefix tokens appear in multiple varlen branches,
    but the real dOut is assigned to only ONE branch (the first). This ensures:
      - dQ_prefix: only one branch contributes (matches tree's single computation)
      - dK/dV_prefix: all branches contribute their branch-specific parts,
        plus the one branch with real prefix dOut contributes the prefix-to-prefix part
      - Summing across branches recovers the tree gradient exactly.
    """
    device = "cuda"
    torch.manual_seed(42)

    nheads = 4
    nheads_kv = 2  # GQA
    d = 128

    cu_node_lens, node_parent = TOPOLOGY_FACTORIES[topology](seqlen)
    S = cu_node_lens[-1].item()

    q = torch.randn(1, S, nheads, d, device=device, dtype=dtype)
    k = torch.randn(1, S, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(1, S, nheads_kv, d, device=device, dtype=dtype)
    softmax_scale = 1.0 / math.sqrt(d)

    # --- Tree forward + backward ---
    out_tree, lse_tree = flash_attn_tree_func(
        q, k, v, cu_node_lens, node_parent, softmax_scale=softmax_scale
    )
    dout = torch.randn(1, S, nheads, d, device=device, dtype=dtype)
    dq_tree, dk_tree, dv_tree = flash_attn_tree_bwd_func(
        dout, q, k, v, out_tree, lse_tree,
        cu_node_lens, node_parent, softmax_scale=softmax_scale,
    )

    # --- Varlen forward + backward ---
    q_p, k_p, v_p, cu_seqlens, max_seqlen, branches = expand_tree_to_varlen(
        q, k, v, cu_node_lens, node_parent
    )

    q_vl = q_p.detach().clone().requires_grad_(True)
    k_vl = k_p.detach().clone().requires_grad_(True)
    v_vl = v_p.detach().clone().requires_grad_(True)

    result = flash_attn_varlen_func(
        q_vl, k_vl, v_vl, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
        softmax_scale=softmax_scale, causal=True,
    )
    out_vl = result[0] if isinstance(result, tuple) else result

    # Build varlen dout: prefix dout assigned to FIRST branch only, 0 for later copies
    dout_vl = torch.zeros_like(out_vl)
    assigned = torch.zeros(S, dtype=torch.bool)
    for b_idx, (_leaf, indices) in enumerate(branches):
        start = cu_seqlens[b_idx].item()
        for local_pos, global_pos in enumerate(indices):
            if not assigned[global_pos]:
                dout_vl[start + local_pos] = dout[0, global_pos]
                assigned[global_pos] = True
            # else: stays 0 (prefix already assigned to earlier branch)

    out_vl.backward(dout_vl)

    # Accumulate varlen gradients back to original token positions (float32 for precision)
    dq_mapped = torch.zeros(S, nheads, d, device=device, dtype=torch.float32)
    dk_mapped = torch.zeros(S, nheads_kv, d, device=device, dtype=torch.float32)
    dv_mapped = torch.zeros(S, nheads_kv, d, device=device, dtype=torch.float32)

    for b_idx, (_leaf, indices) in enumerate(branches):
        start = cu_seqlens[b_idx].item()
        end = cu_seqlens[b_idx + 1].item()
        global_idx = torch.tensor(indices, dtype=torch.long, device=device)
        dq_mapped.index_add_(0, global_idx, q_vl.grad[start:end].float())
        dk_mapped.index_add_(0, global_idx, k_vl.grad[start:end].float())
        dv_mapped.index_add_(0, global_idx, v_vl.grad[start:end].float())

    # Compare
    dq_diff = (dq_tree.squeeze(0).float() - dq_mapped).abs().max().item()
    dk_diff = (dk_tree.squeeze(0).float() - dk_mapped).abs().max().item()
    dv_diff = (dv_tree.squeeze(0).float() - dv_mapped).abs().max().item()
    print(f"\n[bwd_vs_varlen {topology}, S={S}, {dtype}] dq: {dq_diff:.6f}, dk: {dk_diff:.6f}, dv: {dv_diff:.6f}")

    atol = 0.05  # bf16 backward tolerance (consistent with existing bwd tests)
    assert dq_diff <= atol, f"dq diff: {dq_diff:.6f}"
    assert dk_diff <= atol, f"dk diff: {dk_diff:.6f}"
    assert dv_diff <= atol, f"dv diff: {dv_diff:.6f}"


# ---------------------------------------------------------------------------
# Backward precision test on real ab_min dump (leaf B = disjoint visible K)
# ---------------------------------------------------------------------------

ABMIN_DUMPS = os.path.join(os.path.dirname(__file__), "upstream_repro", "dumps")

@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_flash_attn_tree_bwd_vs_varlen_abmin(dtype):
    """Backward precision test using real ab_min model Q/K/V from Qwen3-1.7B layer 1.

    This is the same data that exposed the forward 1-ULP precision issue.
    Tree topology: root(727) -> leaf_A(2821) + leaf_B(8740).
    Leaf B has disjoint visible K ranges: [0,727) + [3548,12288).

    We compare tree backward gradients against varlen backward gradients
    (the ground truth) with proper prefix gradient accumulation.
    The forward precision issue (different K-block partition -> different
    fp32 online softmax trajectory) also affects backward (dQ, dK, dV),
    since the backward kernel uses the same forest-physical K-block iteration.
    """
    tree_path = os.path.join(ABMIN_DUMPS, "tree_fa3_abmin_layer1.pt")
    bb_path = os.path.join(ABMIN_DUMPS, "varlen_bb_layer1.pt")
    if not os.path.exists(tree_path):
        pytest.skip(f"ab_min dump not found at {tree_path}")

    device = "cuda"
    torch.manual_seed(42)

    # Load real model data
    tree_data = torch.load(tree_path, map_location=device, weights_only=False)
    q = tree_data["q"]          # [1, 12288, 8, 128]
    k = tree_data["k"]          # [1, 12288, 4, 128]
    v = tree_data["v"]          # [1, 12288, 4, 128]
    cu_node_lens = tree_data["cu_node_lens"].to(device)  # [0, 727, 3548, 12288]
    node_parent = tree_data["node_parent"].to(device)    # [-1, 0, 0]
    ss = float(tree_data["softmax_scale"])

    S = cu_node_lens[-1].item()        # 12288
    H_q = q.shape[2]                   # 8
    H_kv = k.shape[2]                  # 4
    D = q.shape[3]                     # 128

    # --- Tree forward + backward ---
    out_tree, lse_tree = flash_attn_tree_func(
        q, k, v, cu_node_lens, node_parent, softmax_scale=ss
    )
    dout = torch.randn(1, S, H_q, D, device=device, dtype=dtype)

    dq_tree, dk_tree, dv_tree = flash_attn_tree_bwd_func(
        dout, q, k, v, out_tree, lse_tree,
        cu_node_lens, node_parent, softmax_scale=ss,
    )

    # --- Varlen forward + backward (ground truth) ---
    q_p, k_p, v_p, cu_seqlens, max_seqlen, branches = expand_tree_to_varlen(
        q, k, v, cu_node_lens, node_parent
    )

    q_vl = q_p.detach().clone().requires_grad_(True)
    k_vl = k_p.detach().clone().requires_grad_(True)
    v_vl = v_p.detach().clone().requires_grad_(True)

    result = flash_attn_varlen_func(
        q_vl, k_vl, v_vl, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
        softmax_scale=ss, causal=True,
    )
    out_vl = result[0] if isinstance(result, tuple) else result

    # Build varlen dout: prefix tokens get dout only in the FIRST branch
    dout_vl = torch.zeros_like(out_vl)
    assigned = torch.zeros(S, dtype=torch.bool)
    for b_idx, (_leaf, indices) in enumerate(branches):
        start = cu_seqlens[b_idx].item()
        for local_pos, global_pos in enumerate(indices):
            if not assigned[global_pos]:
                dout_vl[start + local_pos] = dout[0, global_pos]
                assigned[global_pos] = True

    out_vl.backward(dout_vl)

    # Accumulate varlen grads back to original positions (float32 for precision)
    dq_vl = torch.zeros(S, H_q, D, device=device, dtype=torch.float32)
    dk_vl = torch.zeros(S, H_kv, D, device=device, dtype=torch.float32)
    dv_vl = torch.zeros(S, H_kv, D, device=device, dtype=torch.float32)

    for b_idx, (_leaf, indices) in enumerate(branches):
        start = cu_seqlens[b_idx].item()
        end = cu_seqlens[b_idx + 1].item()
        global_idx = torch.tensor(indices, dtype=torch.long, device=device)
        dq_vl.index_add_(0, global_idx, q_vl.grad[start:end].float())
        dk_vl.index_add_(0, global_idx, k_vl.grad[start:end].float())
        dv_vl.index_add_(0, global_idx, v_vl.grad[start:end].float())

    # --- Compare per-node ---
    cu = cu_node_lens.tolist()
    node_names = ["root(prefix)", "leaf_A", "leaf_B"]

    print(f"\n[bwd_vs_varlen_abmin] S={S}, H_q={H_q}, H_kv={H_kv}, D={D}, scale={ss:.6f}")
    print(f"  Tree topology: root={cu[1]}, leaf_A={cu[2]-cu[1]}, leaf_B={cu[3]-cu[2]}")
    print(f"  {'Node':<16} {'dq_max':>10} {'dk_max':>10} {'dv_max':>10}")
    print(f"  {'-'*48}")

    for n_idx in range(len(node_names)):
        s, e = cu[n_idx], cu[n_idx + 1]
        dq_diff_n = (dq_tree[0, s:e].float() - dq_vl[s:e]).abs().max().item()
        dk_diff_n = (dk_tree[0, s:e].float() - dk_vl[s:e]).abs().max().item()
        dv_diff_n = (dv_tree[0, s:e].float() - dv_vl[s:e]).abs().max().item()
        print(f"  {node_names[n_idx]:<16} {dq_diff_n:>10.6f} {dk_diff_n:>10.6f} {dv_diff_n:>10.6f}")

    # Global comparison
    dq_diff = (dq_tree.squeeze(0).float() - dq_vl).abs().max().item()
    dk_diff = (dk_tree.squeeze(0).float() - dk_vl).abs().max().item()
    dv_diff = (dv_tree.squeeze(0).float() - dv_vl).abs().max().item()
    print(f"  {'GLOBAL':<16} {dq_diff:>10.6f} {dk_diff:>10.6f} {dv_diff:>10.6f}")

    # Also report leaf_B specifically (the problematic node with disjoint K ranges)
    s_B, e_B = cu[2], cu[3]
    dq_B = (dq_tree[0, s_B:e_B].float() - dq_vl[s_B:e_B]).abs()
    dk_B = (dk_tree[0, s_B:e_B].float() - dk_vl[s_B:e_B]).abs()
    dv_B = (dv_tree[0, s_B:e_B].float() - dv_vl[s_B:e_B]).abs()
    print(f"\n  Leaf B stats (disjoint visible K):")
    print(f"    dq: max={dq_B.max().item():.6f} mean={dq_B.mean().item():.6f} "
          f"nonzero_frac={( dq_B > 0).float().mean().item():.4f}")
    print(f"    dk: max={dk_B.max().item():.6f} mean={dk_B.mean().item():.6f} "
          f"nonzero_frac={(dk_B > 0).float().mean().item():.4f}")
    print(f"    dv: max={dv_B.max().item():.6f} mean={dv_B.mean().item():.6f} "
          f"nonzero_frac={(dv_B > 0).float().mean().item():.4f}")

    # Forward comparison for reference. The right varlen slice is *leaf_B's own*
    # tokens, which live at [vl_start + prefix_len, vl_end) inside its branch —
    # the leading 727 tokens of the branch are the replicated root prefix and
    # must be skipped. An earlier version of this test sliced the whole branch
    # [cu_seqlens[1]:cu_seqlens[2]], which produced a 9467-row tensor that
    # didn't match tree's 8740-row leaf_B and crashed with a shape mismatch.
    for b_idx, (leaf_id, indices) in enumerate(branches):
        if leaf_id == 2:  # leaf_B is node 2
            vl_start = cu_seqlens[b_idx].item()
            vl_end = cu_seqlens[b_idx + 1].item()
            # leaf_B's own tokens start at offset = prefix_len in the branch
            prefix_len = cu[1]  # root node length
            leaf_B_vl_out = out_vl[vl_start + prefix_len : vl_end].detach()
            leaf_B_tree_out = out_tree[0, s_B:e_B]
            fwd_diff_B = (leaf_B_tree_out.float() - leaf_B_vl_out.float()).abs()
            print(f"\n  Forward ref (leaf B own tokens): max={fwd_diff_B.max().item():.6f} "
                  f"bitwise_eq={torch.equal(leaf_B_tree_out, leaf_B_vl_out)}")
            break

    # Tolerance: backward has ~same magnitude fp32 noise as forward.
    # For real model data with 12k tokens the existing 0.05 atol should hold.
    atol = 0.05
    assert dq_diff <= atol, f"dq diff: {dq_diff:.6f} > {atol}"
    assert dk_diff <= atol, f"dk diff: {dk_diff:.6f} > {atol}"
    assert dv_diff <= atol, f"dv diff: {dv_diff:.6f} > {atol}"


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_flash_attn_tree_fwd_vs_varlen_abmin(dtype):
    """Forward precision test using real ab_min model Q/K/V from Qwen3-1.7B layer 1.

    Complements test_flash_attn_tree_bwd_vs_varlen_abmin. If the forward path
    is changed from paged gather back to the tree kernel, this test catches the
    1-ULP precision regression on real data (S=12288, disjoint visible K).
    """
    tree_path = os.path.join(ABMIN_DUMPS, "tree_fa3_abmin_layer1.pt")
    if not os.path.exists(tree_path):
        pytest.skip(f"ab_min dump not found at {tree_path}")

    device = "cuda"
    tree_data = torch.load(tree_path, map_location=device, weights_only=False)
    q = tree_data["q"]
    k = tree_data["k"]
    v = tree_data["v"]
    cu_node_lens = tree_data["cu_node_lens"].to(device).to(torch.int32)
    node_parent = tree_data["node_parent"].to(device).to(torch.int32)
    ss = float(tree_data["softmax_scale"])

    S = cu_node_lens[-1].item()
    cu = cu_node_lens.tolist()

    # Tree forward
    out_tree, _ = flash_attn_tree_func(
        q, k, v, cu_node_lens, node_parent, softmax_scale=ss
    )

    # Varlen forward (ground truth)
    q_p, k_p, v_p, cu_seqlens, max_seqlen, branches = expand_tree_to_varlen(
        q, k, v, cu_node_lens, node_parent
    )
    with torch.no_grad():
        result = flash_attn_varlen_func(
            q_p, k_p, v_p, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
            softmax_scale=ss, causal=True,
        )
    out_vl = result[0] if isinstance(result, tuple) else result

    # Per-node comparison
    node_names = ["root(prefix)", "leaf_A", "leaf_B"]
    max_diff = 0.0
    for b_idx, (_leaf, indices) in enumerate(branches):
        start = cu_seqlens[b_idx].item()
        end = cu_seqlens[b_idx + 1].item()
        global_idx = torch.tensor(indices, dtype=torch.long, device=device)
        tree_branch = out_tree[0, global_idx]
        vl_branch = out_vl[start:end]
        diff = (tree_branch.float() - vl_branch.float()).abs().max().item()
        max_diff = max(max_diff, diff)
        bitwise = torch.equal(tree_branch, vl_branch)
        print(f"  branch {b_idx} (leaf {_leaf}): max_diff={diff:.6e} bitwise_eq={bitwise}")

    print(f"\n[fwd_vs_varlen_abmin S={S}] global max_diff: {max_diff:.6e}")

    fwd_atol = 2 * (out_tree + 0.3 - 0.3 - out_tree).abs().max().item()
    atol = max(fwd_atol, 1e-3)
    assert max_diff <= atol, f"Tree vs varlen fwd diff: {max_diff:.6f} > atol {atol:.6f}"


# ---------------------------------------------------------------------------
# Larger seqlen fwd/bwd vs varlen (catches K-block boundary edge cases)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("topology", ["binary", "wide_fanout"])
@pytest.mark.parametrize("seqlen", [2048, 4096])
def test_flash_attn_tree_fwd_vs_varlen_large(seqlen, topology, dtype):
    """Forward vs varlen at larger seqlens — more K-block boundaries exercised."""
    device = "cuda"
    torch.manual_seed(42)

    nheads = 4
    nheads_kv = 2
    d = 128

    cu_node_lens, node_parent = TOPOLOGY_FACTORIES[topology](seqlen)
    S = cu_node_lens[-1].item()

    q = torch.randn(1, S, nheads, d, device=device, dtype=dtype)
    k = torch.randn(1, S, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(1, S, nheads_kv, d, device=device, dtype=dtype)
    softmax_scale = 1.0 / math.sqrt(d)

    out_tree, _ = flash_attn_tree_func(
        q, k, v, cu_node_lens, node_parent, softmax_scale=softmax_scale
    )

    q_p, k_p, v_p, cu_seqlens, max_seqlen, branches = expand_tree_to_varlen(
        q, k, v, cu_node_lens, node_parent
    )
    with torch.no_grad():
        result = flash_attn_varlen_func(
            q_p, k_p, v_p, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
            softmax_scale=softmax_scale, causal=True,
        )
    out_vl = result[0] if isinstance(result, tuple) else result

    max_diff = 0.0
    for b_idx, (_leaf, indices) in enumerate(branches):
        start = cu_seqlens[b_idx].item()
        end = cu_seqlens[b_idx + 1].item()
        global_idx = torch.tensor(indices, dtype=torch.long, device=device)
        diff = (out_tree[0, global_idx].float() - out_vl[start:end].float()).abs().max().item()
        max_diff = max(max_diff, diff)

    print(f"\n[fwd_vs_varlen_large {topology}, S={S}, {dtype}] max diff: {max_diff:.6f}")

    fwd_atol = 2 * (out_tree + 0.3 - 0.3 - out_tree).abs().max().item()
    atol = max(fwd_atol, 1e-3)
    assert max_diff <= atol, f"Tree vs varlen fwd diff: {max_diff:.6f} > atol {atol:.6f}"


@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("topology", ["binary", "wide_fanout"])
@pytest.mark.parametrize("seqlen", [2048, 4096])
def test_flash_attn_tree_bwd_vs_varlen_large(seqlen, topology, dtype):
    """Backward vs varlen at larger seqlens — more K-block boundaries exercised."""
    device = "cuda"
    torch.manual_seed(42)

    nheads = 4
    nheads_kv = 2
    d = 128

    cu_node_lens, node_parent = TOPOLOGY_FACTORIES[topology](seqlen)
    S = cu_node_lens[-1].item()

    q = torch.randn(1, S, nheads, d, device=device, dtype=dtype)
    k = torch.randn(1, S, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(1, S, nheads_kv, d, device=device, dtype=dtype)
    softmax_scale = 1.0 / math.sqrt(d)

    out_tree, lse_tree = flash_attn_tree_func(
        q, k, v, cu_node_lens, node_parent, softmax_scale=softmax_scale
    )
    dout = torch.randn(1, S, nheads, d, device=device, dtype=dtype)
    dq_tree, dk_tree, dv_tree = flash_attn_tree_bwd_func(
        dout, q, k, v, out_tree, lse_tree,
        cu_node_lens, node_parent, softmax_scale=softmax_scale,
    )

    q_p, k_p, v_p, cu_seqlens, max_seqlen, branches = expand_tree_to_varlen(
        q, k, v, cu_node_lens, node_parent
    )

    q_vl = q_p.detach().clone().requires_grad_(True)
    k_vl = k_p.detach().clone().requires_grad_(True)
    v_vl = v_p.detach().clone().requires_grad_(True)

    result = flash_attn_varlen_func(
        q_vl, k_vl, v_vl, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
        softmax_scale=softmax_scale, causal=True,
    )
    out_vl = result[0] if isinstance(result, tuple) else result

    dout_vl = torch.zeros_like(out_vl)
    assigned = torch.zeros(S, dtype=torch.bool)
    for b_idx, (_leaf, indices) in enumerate(branches):
        start = cu_seqlens[b_idx].item()
        for local_pos, global_pos in enumerate(indices):
            if not assigned[global_pos]:
                dout_vl[start + local_pos] = dout[0, global_pos]
                assigned[global_pos] = True

    out_vl.backward(dout_vl)

    dq_mapped = torch.zeros(S, nheads, d, device=device, dtype=torch.float32)
    dk_mapped = torch.zeros(S, nheads_kv, d, device=device, dtype=torch.float32)
    dv_mapped = torch.zeros(S, nheads_kv, d, device=device, dtype=torch.float32)

    for b_idx, (_leaf, indices) in enumerate(branches):
        start = cu_seqlens[b_idx].item()
        end = cu_seqlens[b_idx + 1].item()
        global_idx = torch.tensor(indices, dtype=torch.long, device=device)
        dq_mapped.index_add_(0, global_idx, q_vl.grad[start:end].float())
        dk_mapped.index_add_(0, global_idx, k_vl.grad[start:end].float())
        dv_mapped.index_add_(0, global_idx, v_vl.grad[start:end].float())

    dq_diff = (dq_tree.squeeze(0).float() - dq_mapped).abs().max().item()
    dk_diff = (dk_tree.squeeze(0).float() - dk_mapped).abs().max().item()
    dv_diff = (dv_tree.squeeze(0).float() - dv_mapped).abs().max().item()
    print(f"\n[bwd_vs_varlen_large {topology}, S={S}, {dtype}] dq: {dq_diff:.6f}, dk: {dk_diff:.6f}, dv: {dv_diff:.6f}")

    atol = 0.05
    assert dq_diff <= atol, f"dq diff: {dq_diff:.6f}"
    assert dk_diff <= atol, f"dk diff: {dk_diff:.6f}"
    assert dv_diff <= atol, f"dv diff: {dv_diff:.6f}"


# ---------------------------------------------------------------------------
# Backward GQA/MQA regression
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("topology", ["binary", "wide_fanout"])
@pytest.mark.parametrize(
    "nheads,nheads_kv",
    [(8, 1), (8, 2), (8, 4), (16, 4)],
)
@pytest.mark.parametrize("seqlen", [256, 1024])
def test_flash_attn_tree_bwd_gqa(seqlen, topology, nheads, nheads_kv, dtype):
    """Backward with various GQA/MQA ratios — ensures gradient correctness
    across head groupings and tree topologies."""
    device = "cuda"
    torch.manual_seed(42)

    d = 128

    cu_node_lens, node_parent = TOPOLOGY_FACTORIES[topology](seqlen)
    S = cu_node_lens[-1].item()

    q = torch.randn(1, S, nheads, d, device=device, dtype=dtype)
    k = torch.randn(1, S, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(1, S, nheads_kv, d, device=device, dtype=dtype)
    softmax_scale = 1.0 / math.sqrt(d)

    out_tree, lse_tree = flash_attn_tree_func(
        q, k, v, cu_node_lens, node_parent, softmax_scale=softmax_scale
    )
    dout = torch.randn(1, S, nheads, d, device=device, dtype=dtype)
    dq_tree, dk_tree, dv_tree = flash_attn_tree_bwd_func(
        dout, q, k, v, out_tree, lse_tree,
        cu_node_lens, node_parent, softmax_scale=softmax_scale,
    )

    # Varlen ground truth
    q_p, k_p, v_p, cu_seqlens, max_seqlen, branches = expand_tree_to_varlen(
        q, k, v, cu_node_lens, node_parent
    )

    q_vl = q_p.detach().clone().requires_grad_(True)
    k_vl = k_p.detach().clone().requires_grad_(True)
    v_vl = v_p.detach().clone().requires_grad_(True)

    result = flash_attn_varlen_func(
        q_vl, k_vl, v_vl, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
        softmax_scale=softmax_scale, causal=True,
    )
    out_vl = result[0] if isinstance(result, tuple) else result

    dout_vl = torch.zeros_like(out_vl)
    assigned = torch.zeros(S, dtype=torch.bool)
    for b_idx, (_leaf, indices) in enumerate(branches):
        start = cu_seqlens[b_idx].item()
        for local_pos, global_pos in enumerate(indices):
            if not assigned[global_pos]:
                dout_vl[start + local_pos] = dout[0, global_pos]
                assigned[global_pos] = True

    out_vl.backward(dout_vl)

    dq_mapped = torch.zeros(S, nheads, d, device=device, dtype=torch.float32)
    dk_mapped = torch.zeros(S, nheads_kv, d, device=device, dtype=torch.float32)
    dv_mapped = torch.zeros(S, nheads_kv, d, device=device, dtype=torch.float32)

    for b_idx, (_leaf, indices) in enumerate(branches):
        start = cu_seqlens[b_idx].item()
        end = cu_seqlens[b_idx + 1].item()
        global_idx = torch.tensor(indices, dtype=torch.long, device=device)
        dq_mapped.index_add_(0, global_idx, q_vl.grad[start:end].float())
        dk_mapped.index_add_(0, global_idx, k_vl.grad[start:end].float())
        dv_mapped.index_add_(0, global_idx, v_vl.grad[start:end].float())

    dq_diff = (dq_tree.squeeze(0).float() - dq_mapped).abs().max().item()
    dk_diff = (dk_tree.squeeze(0).float() - dk_mapped).abs().max().item()
    dv_diff = (dv_tree.squeeze(0).float() - dv_mapped).abs().max().item()
    print(f"\n[bwd_gqa {topology}, S={S}, H={nheads}, Hkv={nheads_kv}, {dtype}] "
          f"dq: {dq_diff:.6f}, dk: {dk_diff:.6f}, dv: {dv_diff:.6f}")

    atol = 0.05
    assert dq_diff <= atol, f"dq diff: {dq_diff:.6f}"
    assert dk_diff <= atol, f"dk diff: {dk_diff:.6f}"
    assert dv_diff <= atol, f"dv diff: {dv_diff:.6f}"


# ===========================================================================
# Bug reproducer: single_node + GQA / MQA
# ===========================================================================
#
# Reported by: slime-trainer Qwen3-30B-A3B tree-attention benchmark (run 16,
# 2026-04-08).  See ../BUG_REPORT_GQA_SINGLE_NODE.md for the full diagnosis
# trail (12 cluster runs over 5 hours).
#
# Symptom: flash_attn_tree_func produces wrong output (max diff vs torch
# float32 reference ≈ 1e-1, vs the expected ≈ 1e-3 for bf16 noise) when
#   - tree topology is single_node ([0, S], parent=[-1])
#   - K/V has fewer heads than Q (any GQA / MQA: H_kv < H)
#
# Existing tests do NOT cover this combination:
#   - test_flash_attn_tree_single_node_matches_causal: MHA only (H==H_kv)
#   - test_flash_attn_tree_mqa: binary tree, NOT single_node
#   - test_flash_attn_tree_packgqa: binary tree, NOT single_node
#   - test_flash_attn_tree_output: parametrized but only with H=4, H_kv=2
#     (GQA 2:1) and seqlens up to 2048 — does not exercise the (single_node,
#     H_kv=1) path that breaks for the production model
#
# In the production hit (Qwen3-30B-A3B with TP=4):
#   q.shape = (1, 12288, 8, 128)  per rank
#   k.shape = (1, 12288, 1, 128)  per rank   ← MQA
#   tree-vs-torch ref max_diff ≈ 5e-2 to 1.2e+0 (vs expected ≈ 1e-3 bf16)
#
# Workaround in slime-trainer: manually replicate K/V along the head dim
# (`k.repeat_interleave(H/H_kv, dim=2)`) before calling flash_attn_tree_func
# so the kernel sees MHA shapes.  This fixes the output but doubles K/V
# memory traffic into the kernel.  See
# /mnt/hisys-data/yhuai/slime-trainer/.claude/worktrees/tree-attention/
#   slime_trainer/monkey_patch/tree_training_patch/module_megatron.py
# (TreeAttention._forward_fa3) for the workaround code.
#
# These tests use the SAME ground-truth path as the existing tests
# (build_dense_tree_mask + attention_ref_with_mask), so any fix that
# satisfies them is consistent with the rest of the suite.


@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize(
    "nheads,nheads_kv,label",
    [
        (8, 1, "MQA_8to1"),
        (16, 2, "GQA_8to1"),
        (32, 4, "GQA_8to1_global"),
        (8, 4, "GQA_2to1"),
        (8, 2, "GQA_4to1"),
    ],
)
@pytest.mark.parametrize("seqlen", [256, 1024, 4096, 12288])
def test_flash_attn_tree_single_node_gqa(seqlen, nheads, nheads_kv, label, dtype):
    """Single-node tree + GQA/MQA — currently broken in flash_attn_tree_func.

    For a single-node tree the mask is exactly standard causal, so the kernel
    output should match flash_attn_varlen_func(causal=True) within bf16
    numerical noise.  Currently it does not.

    See ../BUG_REPORT_GQA_SINGLE_NODE.md.
    """
    device = "cuda"
    torch.manual_seed(42)

    d = 128
    cu_node_lens = torch.tensor([0, seqlen], dtype=torch.int32)
    node_parent = torch.tensor([-1], dtype=torch.int32)

    q = torch.randn(1, seqlen, nheads, d, device=device, dtype=dtype)
    k = torch.randn(1, seqlen, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(1, seqlen, nheads_kv, d, device=device, dtype=dtype)

    softmax_scale = 1.0 / math.sqrt(d)

    out_tree, _ = flash_attn_tree_func(
        q, k, v, cu_node_lens, node_parent, softmax_scale=softmax_scale,
    )

    mask = build_dense_tree_mask(cu_node_lens, node_parent)  # = causal lower-tri
    out_ref, _ = attention_ref_with_mask(q, k, v, mask, softmax_scale)
    out_ref = out_ref.to(dtype)

    max_diff = (out_tree - out_ref).abs().max().item()
    fwd_atol = 2 * (out_ref + 0.3 - 0.3 - out_ref).abs().max().item()
    atol = max(fwd_atol, 1e-3)
    print(
        f"\n[single_node_GQA S={seqlen} H={nheads} H_kv={nheads_kv} ({label}) {dtype}] "
        f"max diff: {max_diff:.6f} atol: {atol:.6f}"
    )
    assert max_diff <= atol, (
        f"single_node + GQA bug: max_diff {max_diff:.6f} > atol {atol:.6f} "
        f"(H={nheads}, H_kv={nheads_kv}, S={seqlen})"
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize(
    "nheads,nheads_kv",
    [(8, 1), (16, 2), (8, 4)],
)
@pytest.mark.parametrize("seqlen", [256, 1024])
def test_flash_attn_tree_single_node_gqa_matches_varlen(
    seqlen, nheads, nheads_kv, dtype
):
    """Same bug as above, but compares against flash_attn_varlen_func.

    Asserts flash_attn_tree_func with single-node tree == flash_attn_varlen_func
    with cu_seqlens=[0, S] and causal=True, on the same Q/K/V.

    Both kernels live in this repo and accept the same Q/K/V layout.  For a
    single-node tree they are mathematically the same operation, so the
    output should match within bf16 noise (~1e-3).
    """
    device = "cuda"
    torch.manual_seed(7)

    d = 128
    cu_node_lens = torch.tensor([0, seqlen], dtype=torch.int32)
    node_parent = torch.tensor([-1], dtype=torch.int32)

    q = torch.randn(1, seqlen, nheads, d, device=device, dtype=dtype)
    k = torch.randn(1, seqlen, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(1, seqlen, nheads_kv, d, device=device, dtype=dtype)

    softmax_scale = 1.0 / math.sqrt(d)

    out_tree, _ = flash_attn_tree_func(
        q, k, v, cu_node_lens, node_parent, softmax_scale=softmax_scale,
    )

    cu_seqlens = torch.tensor([0, seqlen], dtype=torch.int32, device=device)
    out_varlen = flash_attn_varlen_func(
        q.squeeze(0), k.squeeze(0), v.squeeze(0),
        cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
        max_seqlen_q=seqlen, max_seqlen_k=seqlen,
        softmax_scale=softmax_scale, causal=True,
    )
    if isinstance(out_varlen, tuple):
        out_varlen = out_varlen[0]
    out_varlen = out_varlen.unsqueeze(0)

    max_diff = (out_tree - out_varlen).abs().max().item()
    print(
        f"\n[single_node_GQA_vs_varlen S={seqlen} H={nheads} H_kv={nheads_kv} {dtype}] "
        f"max diff: {max_diff:.6f}"
    )
    # bf16 noise tolerance — these two kernels compute the same thing on
    # the same Q/K/V; mismatches above this indicate a real divergence.
    atol = 5e-3
    assert max_diff <= atol, (
        f"flash_attn_tree_func disagrees with flash_attn_varlen_func on "
        f"single-node tree: max_diff {max_diff:.6f} > atol {atol:.6f} "
        f"(H={nheads}, H_kv={nheads_kv}, S={seqlen})"
    )
