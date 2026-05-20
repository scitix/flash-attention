"""Correctness tests for vectorized compute_block_mask.

Compares vectorized compute_block_mask against a naive reference implementation.

Run:
    cd hopper && pytest test_blockmask.py -x -v -s
"""
import pytest
import torch

from flash_attn_interface import (
    compute_node_attn_ranges, compute_token_to_node, compute_block_mask,
    get_tile_size_fwd_sm90, get_tile_size_bwd_sm90,
)
from test_flash_attn_tree import (
    make_single_node, make_binary_tree, make_deep_chain, make_wide_fanout,
    build_dense_tree_mask,
)


def compute_block_mask_reference(
    cu_node_lens, node_parent, node_ranges, node_num_ranges, token_to_node,
    kBlockM, kBlockN,
):
    """Naive O(Q*K) reference: classify each block from the dense mask."""
    S = cu_node_lens[-1].item()
    num_q = (S + kBlockM - 1) // kBlockM
    num_k = (S + kBlockN - 1) // kBlockN

    # Build dense mask
    dense = build_dense_tree_mask(cu_node_lens, node_parent)  # [S, S] bool

    block_mask = torch.zeros(num_q, num_k, dtype=torch.uint8)
    q_block_n_range = torch.zeros(num_q, 2, dtype=torch.int32)

    for qi in range(num_q):
        q_start = qi * kBlockM
        q_end = min(q_start + kBlockM, S)
        first_k = -1
        last_k = -1
        for ki in range(num_k):
            k_start = ki * kBlockN
            k_end = min(k_start + kBlockN, S)

            tile = dense[q_start:q_end, k_start:k_end]
            n_true = tile.sum().item()
            n_total = (q_end - q_start) * (k_end - k_start)

            if n_true == 0:
                bm = 0
            elif n_true == n_total:
                bm = 2
            else:
                # Check if it's causal-only (bm=3) or element mask (bm=1)
                # bm=3: all nodes fully visible, only causal boundary
                # For reference, we use a simplified check: build tree-only mask
                # (without causal) and see if Q-block sees all K-block tokens
                # via tree mask. If yes -> causal-only (bm=3), else -> bm=1.
                # Build tree-only (no causal) tile
                tree_only = _tree_only_tile(
                    cu_node_lens, node_parent, q_start, q_end, k_start, k_end
                )
                if tree_only.all():
                    bm = 3  # all nodes see all K tokens, only causal boundary
                else:
                    bm = 1  # partial visibility

            block_mask[qi, ki] = bm
            if bm > 0:
                if first_k == -1:
                    first_k = ki
                last_k = ki

        if first_k >= 0:
            q_block_n_range[qi, 0] = first_k
            q_block_n_range[qi, 1] = last_k + 1

    return block_mask, q_block_n_range


def _tree_only_tile(cu_node_lens, node_parent, q_start, q_end, k_start, k_end):
    """Build tree-only mask (no causal) for a tile."""
    cu = cu_node_lens.tolist()
    par = node_parent.tolist()
    N = len(par)

    ancestor_sets = []
    for n in range(N):
        ancestors = set()
        cur = n
        while cur != -1:
            ancestors.add(cur)
            cur = par[cur]
        ancestor_sets.append(ancestors)

    qh = q_end - q_start
    kw = k_end - k_start
    tile = torch.zeros(qh, kw, dtype=torch.bool)

    for qi in range(qh):
        pos_q = q_start + qi
        # Find node of pos_q
        node_q = -1
        for n in range(N):
            if cu[n] <= pos_q < cu[n + 1]:
                node_q = n
                break
        if node_q < 0:
            continue
        for ki in range(kw):
            pos_k = k_start + ki
            node_k = -1
            for n in range(N):
                if cu[n] <= pos_k < cu[n + 1]:
                    node_k = n
                    break
            if node_k < 0:
                continue
            tile[qi, ki] = node_k in ancestor_sets[node_q]

    return tile


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

TOPOLOGIES = [
    ("single_node", make_single_node, {}),
    ("binary", make_binary_tree, {}),
    ("deep_chain_4", make_deep_chain, {"depth": 4}),
    ("deep_chain_8", make_deep_chain, {"depth": 8}),
    ("wide_fanout_4", make_wide_fanout, {"fan": 4}),
    ("wide_fanout_8", make_wide_fanout, {"fan": 8}),
]

SEQ_LENS = [128, 256, 512, 1024, 2048]


@pytest.mark.parametrize("S", SEQ_LENS, ids=[f"S{s}" for s in SEQ_LENS])
@pytest.mark.parametrize(
    "topo_name,topo_fn,topo_kwargs",
    TOPOLOGIES,
    ids=[t[0] for t in TOPOLOGIES],
)
def test_block_mask_fwd(topo_name, topo_fn, topo_kwargs, S):
    """Compare vectorized compute_block_mask against naive reference (forward tile sizes)."""
    cu_node_lens, node_parent = topo_fn(S, **topo_kwargs)
    actual_S = cu_node_lens[-1].item()

    node_ranges, node_num_ranges, max_depth = compute_node_attn_ranges(cu_node_lens, node_parent)
    token_to_node = compute_token_to_node(cu_node_lens)

    kBlockM, kBlockN = get_tile_size_fwd_sm90(128, 128, is_causal=True)

    bm_vec, qr_vec = compute_block_mask(
        cu_node_lens, node_parent, node_ranges, node_num_ranges, token_to_node,
        kBlockM=kBlockM, kBlockN=kBlockN,
    )
    bm_ref, qr_ref = compute_block_mask_reference(
        cu_node_lens, node_parent, node_ranges, node_num_ranges, token_to_node,
        kBlockM=kBlockM, kBlockN=kBlockN,
    )

    # block_mask must match exactly
    mismatches = (bm_vec != bm_ref).nonzero(as_tuple=False)
    if len(mismatches) > 0:
        print(f"\nblock_mask mismatches (first 10):")
        for idx in mismatches[:10]:
            qi, ki = idx[0].item(), idx[1].item()
            print(f"  [{qi}, {ki}]: vec={bm_vec[qi, ki].item()} ref={bm_ref[qi, ki].item()}")
    assert torch.equal(bm_vec, bm_ref), (
        f"block_mask mismatch: {len(mismatches)} diffs "
        f"(topo={topo_name}, S={actual_S}, tiles={kBlockM}x{kBlockN})"
    )

    # q_block_n_range must match exactly
    assert torch.equal(qr_vec, qr_ref), (
        f"q_block_n_range mismatch (topo={topo_name}, S={actual_S})"
    )
    print(f"  OK: {topo_name} S={actual_S} fwd {kBlockM}x{kBlockN} "
          f"blocks={bm_vec.shape[0]}x{bm_vec.shape[1]} "
          f"bm0={int((bm_vec==0).sum())} bm1={int((bm_vec==1).sum())} "
          f"bm2={int((bm_vec==2).sum())} bm3={int((bm_vec==3).sum())}")


@pytest.mark.parametrize("S", SEQ_LENS, ids=[f"S{s}" for s in SEQ_LENS])
@pytest.mark.parametrize(
    "topo_name,topo_fn,topo_kwargs",
    TOPOLOGIES,
    ids=[t[0] for t in TOPOLOGIES],
)
def test_block_mask_bwd(topo_name, topo_fn, topo_kwargs, S):
    """Compare vectorized compute_block_mask against naive reference (backward tile sizes)."""
    cu_node_lens, node_parent = topo_fn(S, **topo_kwargs)
    actual_S = cu_node_lens[-1].item()

    node_ranges, node_num_ranges, max_depth = compute_node_attn_ranges(cu_node_lens, node_parent)
    token_to_node = compute_token_to_node(cu_node_lens)

    kBlockM, kBlockN = get_tile_size_bwd_sm90(128, 128)

    bm_vec, qr_vec = compute_block_mask(
        cu_node_lens, node_parent, node_ranges, node_num_ranges, token_to_node,
        kBlockM=kBlockM, kBlockN=kBlockN,
    )
    bm_ref, qr_ref = compute_block_mask_reference(
        cu_node_lens, node_parent, node_ranges, node_num_ranges, token_to_node,
        kBlockM=kBlockM, kBlockN=kBlockN,
    )

    mismatches = (bm_vec != bm_ref).nonzero(as_tuple=False)
    if len(mismatches) > 0:
        print(f"\nblock_mask mismatches (first 10):")
        for idx in mismatches[:10]:
            qi, ki = idx[0].item(), idx[1].item()
            print(f"  [{qi}, {ki}]: vec={bm_vec[qi, ki].item()} ref={bm_ref[qi, ki].item()}")
    assert torch.equal(bm_vec, bm_ref), (
        f"block_mask mismatch: {len(mismatches)} diffs "
        f"(topo={topo_name}, S={actual_S}, tiles={kBlockM}x{kBlockN})"
    )

    assert torch.equal(qr_vec, qr_ref), (
        f"q_block_n_range mismatch (topo={topo_name}, S={actual_S})"
    )
    print(f"  OK: {topo_name} S={actual_S} bwd {kBlockM}x{kBlockN} "
          f"blocks={bm_vec.shape[0]}x{bm_vec.shape[1]} "
          f"bm0={int((bm_vec==0).sum())} bm1={int((bm_vec==1).sum())} "
          f"bm2={int((bm_vec==2).sum())} bm3={int((bm_vec==3).sum())}")
