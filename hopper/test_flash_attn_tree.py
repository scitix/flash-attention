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

from flash_attn_interface import (
    flash_attn_tree_func, flash_attn_tree_bwd_func, flash_attn_varlen_func,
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
@pytest.mark.parametrize("topology", ["single_node", "binary", "deep_chain", "wide_fanout"])
@pytest.mark.parametrize("seqlen", [128, 512])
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
