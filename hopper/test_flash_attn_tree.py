"""Precision tests for the FA3 tree-attention kernel.

Organized into 4 sections (kept stable so docs / issues can link to
``hopper/test_flash_attn_tree.py::Section N``):

  Section 1 — Metadata helper correctness
    Unit tests for ``validate_tree_topology`` /
    ``compute_node_attn_ranges`` / ``compute_n_block_nomask_range`` etc.

  Section 2 — Forward / backward contract
    Tree-vs-varlen and tree-vs-fp32-reference precision checks across the
    hand-crafted topologies in ``tree_test_utils.TOPOLOGY_FACTORIES`` and
    the ``MIXED_LEAF_FORESTS`` slime-shape variants.

  Section 3 — Downstream regression fixtures
    Tests that load specific ``.pt`` / ``.json`` captures from the
    ``tree_test_utils.DOWNSTREAM_FIXTURE_INDEX`` — every entry traces
    back to a concrete bug report + fix commit so a failure here is a
    re-introduction of a known bug, not a brand-new investigation.

  Section 4 — Fuzz vs varlen
    Random legal tries sampled by
    ``tree_test_utils.random_legal_trie(seed, ...)``, compared against
    flash_attn_varlen_func for both forward and backward. Catches bugs in
    shapes the hand-crafted topologies miss.

Run:
    cd hopper && pytest test_flash_attn_tree.py -x -v

Provenance: topology builders, reference implementations, fuzz generator,
and the downstream fixture registry all live in ``tree_test_utils.py``
(imported below). Precision tolerances come from ``tree_precision_bounds``
so the suite has a single source of truth for what counts as "close
enough" in each comparison mode.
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
from tree_test_utils import (
    # topology factories
    make_single_node, make_binary_tree, make_deep_chain,
    make_wide_fanout, make_interleaved_subtree, make_shared_prefix_forest,
    TOPOLOGY_FACTORIES,
    # fuzz generator
    random_legal_trie,
    # reference implementations
    build_dense_tree_mask,
    attention_ref_with_mask,
    attention_bwd_ref_with_mask,
    get_leaf_branches,
    expand_tree_to_varlen,
    # downstream fixture registry
    DOWNSTREAM_FIXTURE_INDEX,
    resolve_fixture_path,
)
from tree_precision_bounds import (
    fwd_atol_vs_varlen, fwd_atol_vs_fp32_ref,
    bwd_atol_vs_varlen, bwd_atol_vs_fp32_ref,
    explain_diff,
    FWD_VS_VARLEN, FWD_VS_VARLEN_GQA_HEAVY, FWD_VS_FP32_REF,
    BWD_VS_VARLEN, BWD_VS_VARLEN_GQA_HEAVY, BWD_VS_FP32_REF,
)


# Re-export so existing external importers (e.g. debug scripts) that do
# ``from test_flash_attn_tree import build_dense_tree_mask`` keep working
# without source changes. New code should import from tree_test_utils.
__all__ = [
    "TOPOLOGY_FACTORIES",
    "make_single_node", "make_binary_tree", "make_deep_chain",
    "make_wide_fanout", "make_interleaved_subtree", "make_shared_prefix_forest",
    "build_dense_tree_mask",
    "attention_ref_with_mask", "attention_bwd_ref_with_mask",
    "get_leaf_branches", "expand_tree_to_varlen",
    "flash_attn_tree_func", "flash_attn_tree_bwd_func",
]


# ============================================================================
# Section 1 — Metadata helper correctness
# ============================================================================
#
# Unit tests for the Python helpers that feed the FA3 tree kernel:
# validate_tree_topology, compute_node_attn_ranges, compute_block_mask,
# compute_n_block_m_range, compute_n_block_nomask_range. These guard the
# iter-3 precompute refactor by pinning the post-refactor output to the
# pre-refactor behavior on every hand-crafted topology.
#
# Marker: ``@pytest.mark.metadata`` (also applied module-wide to all tests
# in this section via pytestmark below).

pytestmark_section1 = [pytest.mark.metadata]


@pytest.mark.metadata
def test_validate_tree_topology_accepts_legal_inputs():
    """Every topology in TOPOLOGY_FACTORIES must pass validation unchanged."""
    for name, factory in TOPOLOGY_FACTORIES.items():
        cu, par = factory(512)
        validate_tree_topology(cu, par)  # should not raise


@pytest.mark.metadata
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


@pytest.mark.metadata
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


# ============================================================================
# Section 2 — Fwd / bwd vs varlen contract
# ============================================================================
#
# Tree kernel output precision against both the fp32 torch-SDPA reference
# (via attention_ref_with_mask, testing absolute correctness) and
# flash_attn_varlen_func (via expand_tree_to_varlen, testing the
# "tree fwd = varlen+paged page_size=1" kernel-level contract).
#
# Precision bounds come from tree_precision_bounds.{fwd,bwd}_atol_vs_{varlen,
# fp32_ref}. Do NOT inline numerical atols here; add a new Bound to the
# bounds module if a new mode is needed.


@pytest.mark.contract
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
    atol = fwd_atol_vs_fp32_ref(out_ref)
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


@pytest.mark.contract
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
    atol = fwd_atol_vs_fp32_ref(out_ref)
    print(f"\n[single_node_causal, S={S}, {dtype}] max diff: {max_diff:.6f}, atol: {atol:.6f}")
    assert max_diff <= atol, f"Single-node tree != causal: max diff {max_diff}"


@pytest.mark.contract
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
    atol = fwd_atol_vs_fp32_ref(out_ref)
    print(f"\n[MQA binary, S={actual_S}, {dtype}] max diff: {max_diff:.6f}")
    assert max_diff <= atol


@pytest.mark.contract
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
    atol = fwd_atol_vs_fp32_ref(out_ref)
    print(f"\n[PackGQA S={actual_S}, H={nheads}, H_kv={nheads_kv}, {dtype}] max diff: {max_diff:.6f}")
    assert max_diff <= atol, f"max_diff {max_diff} > atol {atol}"


@pytest.mark.contract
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
    atol = fwd_atol_vs_fp32_ref(out_ref)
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
@pytest.mark.downstream_regression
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

    atol = fwd_atol_vs_fp32_ref(out_ref_dt)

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


# ============================================================================
# Section 3 — Downstream regression fixtures
# ============================================================================
#
# Tests that load real captures from the slime-trainer pipeline or the
# upstream_repro/dumps/ tree. Each test traces back to a specific bug
# report + fix commit via tree_test_utils.DOWNSTREAM_FIXTURE_INDEX, so a
# failure here means a re-introduction of a known bug, not a brand-new
# investigation.
#
# Select with:  pytest -m downstream_regression
#
# Fixture provenance + fix commits:
#   hopper/test_data_mixed_leaf_lens.pt         BUG_REPORT_MIXED_LEAF_LENGTHS
#                                                fix 160625cd (fwd paged-gather)
#   upstream_repro/dumps/tree_fa3_abmin_*.pt    upstream_repro/README.md
#                                                fix 160625cd (second-leaf output)
#   upstream_repro/dumps/varlen_{bb,ab}_*.pt    paired baselines for above
#
# Adding a regression here: register the fixture in
# tree_test_utils.DOWNSTREAM_FIXTURE_INDEX first, then reference it by
# key rather than hard-coding a path.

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
@pytest.mark.downstream_regression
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
    atol = fwd_atol_vs_fp32_ref(out_ref_dt)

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
# Backward Tests
# ---------------------------------------------------------------------------

@pytest.mark.contract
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

    # Historical 0.05 floor for bf16 bwd; sourced from BWD_VS_VARLEN_GQA_HEAVY
    # so the number lives in tree_precision_bounds.
    atol = bwd_atol_vs_varlen(dv_ref_dtype, gqa_heavy=True)
    assert dq_diff <= atol, f"dq max diff too large: {dq_diff:.6f}"
    assert dk_diff <= atol, f"dk max diff too large: {dk_diff:.6f}"
    assert dv_diff <= atol, f"dv max diff too large: {dv_diff:.6f}"


@pytest.mark.contract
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

    atol = bwd_atol_vs_varlen(dv_ref_dtype, gqa_heavy=True)
    assert dq_diff <= atol
    assert dk_diff <= atol
    assert dv_diff <= atol


# ---------------------------------------------------------------------------
# Varlen equivalence tests
# ---------------------------------------------------------------------------

@pytest.mark.contract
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

    atol = fwd_atol_vs_varlen(out_tree)
    assert max_diff <= atol, f"Tree vs varlen fwd diff: {max_diff:.6f} > atol {atol:.6f}"


@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize(
    "topology",
    ["single_node", "binary", "deep_chain", "wide_fanout", "interleaved_subtree"],
)
@pytest.mark.contract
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

    atol = bwd_atol_vs_varlen(dv_mapped, gqa_heavy=True)
    assert dq_diff <= atol, f"dq diff: {dq_diff:.6f}"
    assert dk_diff <= atol, f"dk diff: {dk_diff:.6f}"
    assert dv_diff <= atol, f"dv diff: {dv_diff:.6f}"


# ---------------------------------------------------------------------------
# Backward precision test on real ab_min dump (leaf B = disjoint visible K)
# ---------------------------------------------------------------------------

ABMIN_DUMPS = os.path.join(os.path.dirname(__file__), "upstream_repro", "dumps")

@pytest.mark.contract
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
    # For real model data with 12k tokens the historical 0.05 floor holds.
    # This test's ref is dv_vl (upstream-repro-loaded varlen ground truth),
    # not dv_mapped.
    atol = bwd_atol_vs_varlen(dv_vl, gqa_heavy=True)
    assert dq_diff <= atol, f"dq diff: {dq_diff:.6f} > {atol}"
    assert dk_diff <= atol, f"dk diff: {dk_diff:.6f} > {atol}"
    assert dv_diff <= atol, f"dv diff: {dv_diff:.6f} > {atol}"


@pytest.mark.contract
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

    atol = fwd_atol_vs_varlen(out_tree)
    assert max_diff <= atol, f"Tree vs varlen fwd diff: {max_diff:.6f} > atol {atol:.6f}"


# ---------------------------------------------------------------------------
# Larger seqlen fwd/bwd vs varlen (catches K-block boundary edge cases)
# ---------------------------------------------------------------------------

@pytest.mark.contract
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

    atol = fwd_atol_vs_varlen(out_tree)
    assert max_diff <= atol, f"Tree vs varlen fwd diff: {max_diff:.6f} > atol {atol:.6f}"


@pytest.mark.contract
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

    atol = bwd_atol_vs_varlen(dv_mapped, gqa_heavy=True)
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
@pytest.mark.contract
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

    atol = bwd_atol_vs_varlen(dv_mapped, gqa_heavy=True)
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
@pytest.mark.contract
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
    atol = fwd_atol_vs_fp32_ref(out_ref)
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
@pytest.mark.contract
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
    # GQA single-node + bf16: Q-head grouping at gather step adds noise
    # past the 1e-3 FWD_VS_VARLEN floor. Keep the 5e-3 floor via the
    # gqa_heavy path in tree_precision_bounds so the bound still tracks
    # tensor magnitude if we ever push this test past bf16 outputs.
    atol = fwd_atol_vs_varlen(out_varlen, gqa_heavy=True)
    print(
        f"\n[single_node_GQA_vs_varlen S={seqlen} H={nheads} H_kv={nheads_kv} {dtype}] "
        f"max diff: {max_diff:.6f} atol: {atol:.6f}"
    )
    assert max_diff <= atol, (
        f"flash_attn_tree_func disagrees with flash_attn_varlen_func on "
        f"single-node tree: max_diff {max_diff:.6f} > atol {atol:.6f} "
        f"(H={nheads}, H_kv={nheads_kv}, S={seqlen})"
    )


# ============================================================================
# Section 4 — Fuzz vs varlen
# ============================================================================
#
# Random-legal-trie generator fed into the same tree-vs-varlen contract
# used in Section 2, swept over many seeds. Catches precision bugs in
# topology shapes the hand-crafted TOPOLOGY_FACTORIES miss — e.g. the
# specific forests slime-trainer's trie packer emits but that no one
# thought to enumerate in a factory.
#
# Cost budget: 32 seeds × (fwd + bwd) × 1 dtype (bf16) ≈ 64 kernel calls
# per test run. On H100 this is ~10-20s; run as part of the default
# suite. Increase FUZZ_SEEDS or parametrize over multiple dtype / shape
# envelopes if a specific regime needs more coverage.

FUZZ_SEEDS = list(range(int(os.environ.get("FA3_TREE_FUZZ_SEEDS", "32"))))


@pytest.mark.fuzz
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("seed", FUZZ_SEEDS)
def test_flash_attn_tree_fuzz_fwd_vs_varlen(seed, dtype):
    """Random legal trie → tree fwd must match flash_attn_varlen_func + expand.

    Constrains fuzz generator to shapes that cost < 1 GB of activation
    memory for the comparison (max N=32, max node_len=256, max_depth=16).
    """
    device = "cuda"
    cu_node_lens, node_parent = random_legal_trie(
        seed=seed, max_nodes=32, max_node_len=256, max_depth=16,
    )
    S = int(cu_node_lens[-1].item())
    if S == 0:
        pytest.skip("random trie produced empty forest (all nodes zero-length)")

    # Arbitrary rank-rich head config — avoid head=1 so GQA paths exercise.
    nheads, nheads_kv, d = 8, 2, 128

    torch.manual_seed(seed * 37 + 13)
    q = torch.randn(1, S, nheads, d, device=device, dtype=dtype)
    k = torch.randn(1, S, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(1, S, nheads_kv, d, device=device, dtype=dtype)
    softmax_scale = 1.0 / math.sqrt(d)

    out_tree, _ = flash_attn_tree_func(
        q, k, v, cu_node_lens.to(device), node_parent.to(device),
        softmax_scale=softmax_scale,
    )

    q_vl, k_vl, v_vl, cu_sl, max_sl, branches = expand_tree_to_varlen(
        q, k, v, cu_node_lens, node_parent
    )
    result = flash_attn_varlen_func(
        q_vl, k_vl, v_vl, cu_sl, cu_sl, max_sl, max_sl,
        softmax_scale=softmax_scale, causal=True,
    )
    out_varlen_flat = result[0] if isinstance(result, tuple) else result

    # Project varlen output back to forest layout by leaf branch, taking the
    # FIRST branch that covers each forest position (branches overlap on the
    # shared prefix; the tree kernel assigns each forest row to exactly one
    # leaf's "own" range).
    out_varlen = torch.zeros_like(out_tree)
    assigned = torch.zeros(S, dtype=torch.bool, device=device)
    for b_idx, (_leaf, indices) in enumerate(branches):
        start = int(cu_sl[b_idx].item())
        for local_pos, global_pos in enumerate(indices):
            if not assigned[global_pos]:
                out_varlen[0, global_pos] = out_varlen_flat[start + local_pos]
                assigned[global_pos] = True

    # Some tries can produce positions that are not on any leaf branch
    # (e.g. forest root with zero leaves under it). Skip those positions.
    sel = assigned
    if not sel.any():
        pytest.skip(f"seed={seed}: random trie has no leaf-assigned positions")

    got = out_tree[0, sel]
    ref = out_varlen[0, sel]
    atol = fwd_atol_vs_varlen(ref, gqa_heavy=(nheads // nheads_kv >= 8))
    max_diff = (got.float() - ref.float()).abs().max().item()
    assert max_diff <= atol, explain_diff(
        f"fuzz fwd seed={seed} N={node_parent.shape[0]} S={S}",
        got, ref, atol=atol, bound=FWD_VS_VARLEN,
    )
