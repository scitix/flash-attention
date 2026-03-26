"""Forward correctness tests for tree attention (shared prefix mask).

Ground truth: build a dense [S, S] mask from the TreeTopology, then compute
attention with torch SDPA.  Compare against flash_attn_tree_func.

Run:
    cd hopper && pytest test_flash_attn_tree.py -x -v
"""

import math
import pytest
import torch
import torch.nn.functional as F

from flash_attn_interface import flash_attn_tree_func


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
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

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
