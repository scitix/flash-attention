#!/usr/bin/env python3
"""Standalone reproduction for the FA3 tree attention kernel bug.

Given bitwise-identical q/k/v/RoPE inputs, ``flash_attn_tree_func`` produces
a different attention output from ``flash_attn_varlen_func`` for tokens in
the *second* leaf of a multi-leaf tree (the leaf whose ``node_ranges`` has
disjoint intervals).

This script is self-contained: it only needs ``torch`` and
``flash_attn_interface`` (the FA3 python package). It does NOT depend on
slime or megatron. The three .pt dumps in ``./dumps/`` were captured from a
slime training run using a diagnostic hook registered in Megatron's
``_FA3TreeAttnFunc.forward`` (tree) and ``TEDotProductAttention.forward``
(varlen), right around the kernel call so they contain exactly the tensors
the kernel saw.

Environment
-----------
The dumps were captured with::

    flash_attn_3-3.0.0-cp39-abi3-linux_x86_64.whl
    md5: 2d224927a034c177ce88499711f962b2
    built 2026-04-08 from /mnt/hisys-data/yhuai/flash-attention/hopper
    (PackGQA=True enabled, i.e. without FLASH_ATTENTION_DISABLE_PACKGQA)

Model: Qwen3-1.7B dense, bf16 weights, head_dim=128, 16 Q heads, 8 KV
heads (GQA 2:1), 28 layers, causal. Sample at ``layer_number=1`` (first
transformer block).

Dumps
-----
``dumps/tree_fa3_abmin_layer1.pt``
    Tree kernel forward. Forest contains:
      node 0 (root, shared prefix): [0, 727),     727 real tokens
      node 1 (leaf A): [727, 3548),              2821 real tokens (A's tail)
      node 2 (leaf B): [3548, 12288),            6992 real + 1748 pad = 8740 tokens
    ``cu_node_lens = [0, 727, 3548, 12288]``
    ``node_parent  = [-1, 0, 0]``
    Input q/k/v are in bshd format [1, 12288, H, D].

``dumps/varlen_bb_layer1.pt``
    Varlen baseline (flash_attn_varlen_func) on a single B sequence plus
    a 217-token dp-sync pad:
      seq 0 = B:     [0, 7719)
      seq 1 = pad:   [7719, 7936)
    ``cu_seqlens_q = [0, 7719, 7936]``
    Input q/k/v are in thd format [7936, H, D].

``dumps/varlen_ab_packed_layer1.pt``
    Varlen with A+B packed in the same thd call (dynamic batching on):
      seq 0 = A:     [0, 3548)
      seq 1 = B:     [3548, 11267)
      seq 2 = pad:   [11267, 11520)
    ``cu_seqlens_q = [0, 3548, 11267, 11520]``

Key invariants that the script verifies
---------------------------------------
1. **varlen is micro-batch invariant** for the B sample:
   ``bb.q[0:7719] == pack.q[3548:11267]`` (and similarly for k, v, out)
2. **tree and varlen see identical q/k/v for B**:
   - tree's "B visible range" is node 0 [0,727) + node 2 [3548,10540)
     (note: only the first 6992 entries of node 2, the rest is pad)
   - the reordered ``tree_q_B = concat(tree.q[0,0:727], tree.q[0,3548:10540])``
     is bitwise equal to ``bb.q[0:7719]``
3. **tree and varlen outputs DIFFER** for that same B:
   - ``tree.out`` sliced the same way has ``max_abs_diff ≈ 3.9e-3`` at
     layer 1 (bf16) vs varlen's output for the same tokens.
4. The discrepancy exists **only in the second-leaf portion**
   (``B_unique [727:7719)``, which corresponds to tree positions
   ``[3548, 10540)``). The shared-prefix portion ``[0, 727)`` is
   bitwise equal in output.

If run with ``--rerun-kernels``, the script additionally loads
``flash_attn_interface`` and re-runs both kernels on the dumped inputs to
reproduce the output discrepancy live (not just compare cached outputs).
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DUMPS = os.path.join(HERE, "dumps")


def load_all():
    tree = torch.load(os.path.join(DUMPS, "tree_fa3_abmin_layer1.pt"),
                      map_location="cpu", weights_only=False)
    bb = torch.load(os.path.join(DUMPS, "varlen_bb_layer1.pt"),
                    map_location="cpu", weights_only=False)
    pack = torch.load(os.path.join(DUMPS, "varlen_ab_packed_layer1.pt"),
                      map_location="cpu", weights_only=False)
    return tree, bb, pack


def slice_tree_B(tree):
    """Extract the B-visible portion of the tree dump in thd order.

    The tree kernel's "B visible" range consists of the shared prefix
    [0, 727) and the real content of node 2 [3548, 10540). Concatenated
    in flat order these 7719 positions correspond exactly to the 7719
    tokens of B in varlen format.
    """
    # tree tensors are bshd with batch=1
    q_shared = tree["q"][0, 0:727]
    q_leaf = tree["q"][0, 3548:10540]
    q_B = torch.cat([q_shared, q_leaf], dim=0)

    k_shared = tree["k"][0, 0:727]
    k_leaf = tree["k"][0, 3548:10540]
    k_B = torch.cat([k_shared, k_leaf], dim=0)

    v_shared = tree["v"][0, 0:727]
    v_leaf = tree["v"][0, 3548:10540]
    v_B = torch.cat([v_shared, v_leaf], dim=0)

    out_shared = tree["out"][0, 0:727]
    out_leaf = tree["out"][0, 3548:10540]
    out_B = torch.cat([out_shared, out_leaf], dim=0)

    return q_B, k_B, v_B, out_B


def slice_varlen_B(dump, seq_idx):
    """Extract seq ``seq_idx`` from a thd varlen dump in [tokens, H, D]."""
    cu = dump["cu_seqlens_q"]
    lo, hi = int(cu[seq_idx].item()), int(cu[seq_idx + 1].item())
    q = dump["q"][lo:hi]
    k = dump["k"][lo:hi]
    v = dump["v"][lo:hi]
    # out is stored flattened [tokens, H*D]; reshape back
    H = dump["num_q_heads"]
    D = dump["head_dim"]
    out = dump["out"][lo:hi].view(hi - lo, H, D)
    return q, k, v, out


def cmp(label, a, b):
    eq = torch.equal(a, b)
    diff = (a.float() - b.float()).abs()
    print(
        f"  {label}: bitwise_equal={eq}  "
        f"max_abs={diff.max().item():.3e}  "
        f"mean_abs={diff.mean().item():.3e}"
    )
    return eq, diff


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rerun-kernels", action="store_true",
        help="Re-run flash_attn_tree_func and flash_attn_varlen_func on the "
             "dumped inputs (requires flash_attn_interface and a GPU)."
    )
    args = parser.parse_args()

    print("=" * 70)
    print("FA3 tree kernel repro: bitwise-identical inputs, different outputs")
    print("=" * 70)
    tree, bb, pack = load_all()

    # --- Claim 1: varlen is micro-batch invariant for B ---
    print("\n[1] varlen B is mb-invariant (bb_varlen.seq0 vs packed.seq1)")
    q_bb_B, k_bb_B, v_bb_B, out_bb_B = slice_varlen_B(bb, seq_idx=0)
    q_pk_B, k_pk_B, v_pk_B, out_pk_B = slice_varlen_B(pack, seq_idx=1)
    cmp("q  ", q_bb_B, q_pk_B)
    cmp("k  ", k_bb_B, k_pk_B)
    cmp("v  ", v_bb_B, v_pk_B)
    cmp("out", out_bb_B, out_pk_B)

    # --- Claim 2: tree and varlen see identical q/k/v for B ---
    print("\n[2] tree and varlen kernel SEE identical q/k/v for B")
    q_tr_B, k_tr_B, v_tr_B, out_tr_B = slice_tree_B(tree)
    eq_q, _ = cmp("q  ", q_tr_B, q_bb_B)
    eq_k, _ = cmp("k  ", k_tr_B, k_bb_B)
    eq_v, _ = cmp("v  ", v_tr_B, v_bb_B)

    # --- Claim 3: outputs differ ---
    print("\n[3] tree and varlen kernel OUTPUTS differ for the same q/k/v")
    eq_o, diff_o = cmp("out", out_tr_B, out_bb_B)

    print("\n[3a] Per-region output comparison (shared prefix vs B_unique)")
    shared_diff = (out_tr_B[0:727].float() - out_bb_B[0:727].float()).abs()
    leaf_diff = (out_tr_B[727:7719].float() - out_bb_B[727:7719].float()).abs()
    print(f"  shared   [0:727)    max_abs={shared_diff.max().item():.3e}")
    print(f"  B_unique [727:7719) max_abs={leaf_diff.max().item():.3e}")

    assert eq_q, "Tree and varlen Q slices must be bitwise identical."
    assert eq_k, "Tree and varlen K slices must be bitwise identical."
    assert eq_v, "Tree and varlen V slices must be bitwise identical."
    assert not eq_o, (
        "Tree and varlen outputs should differ — if this assertion fires, "
        "the bug may already have been fixed in the installed FA3 version."
    )
    assert shared_diff.max().item() == 0.0, (
        "Shared-prefix output should still be bitwise equal."
    )

    print("\n[PASS] Reproduction confirmed:")
    print("       Tree and varlen kernels receive bitwise-identical q/k/v")
    print("       for B, yet tree's output differs from varlen's by up to")
    print(f"       {leaf_diff.max().item():.3e} in the B_unique section "
          f"(the second leaf).")
    print("       Shared-prefix output is bitwise equal, confirming the")
    print("       discrepancy is specific to the 'second leaf' code path")
    print("       (the leaf whose node_ranges contains a disjoint gap).")

    if args.rerun_kernels:
        _rerun_kernels(tree, bb)


def _rerun_kernels(tree, bb):
    print("\n" + "=" * 70)
    print("--rerun-kernels: re-executing FA3 kernels on dumped inputs")
    print("=" * 70)
    try:
        from flash_attn_interface import (
            flash_attn_tree_func, flash_attn_varlen_func,
        )
    except Exception as exc:
        print(f"[skip] flash_attn_interface not importable: {exc}")
        return

    if not torch.cuda.is_available():
        print("[skip] CUDA not available")
        return

    device = "cuda"

    # Re-run tree kernel on the exact dumped inputs.
    q_t = tree["q"].to(device)
    k_t = tree["k"].to(device)
    v_t = tree["v"].to(device)
    cu_nl = tree["cu_node_lens"].to(device).to(torch.int32)
    node_parent = tree["node_parent"].to(device).to(torch.int32)
    ss = tree["softmax_scale"]

    print("\n[tree-rerun] calling flash_attn_tree_func with dumped q/k/v + "
          "tree_metadata from dump …")
    md = tree["metadata"]
    md_dev = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
              for k, v in md.items()}
    out_tree_run, _ = flash_attn_tree_func(
        q_t, k_t, v_t, cu_nl, node_parent,
        softmax_scale=ss, tree_metadata=md_dev,
    )
    tree_out_dump = tree["out"].to(device)
    eq = torch.equal(out_tree_run, tree_out_dump)
    diff = (out_tree_run.float() - tree_out_dump.float()).abs()
    print(f"  match with dumped tree out: eq={eq}  max_abs={diff.max().item():.3e}")

    # Re-run varlen kernel on bb inputs.
    q_v = bb["q"].to(device)
    k_v = bb["k"].to(device)
    v_v = bb["v"].to(device)
    cu_q = bb["cu_seqlens_q"].to(device).to(torch.int32)
    cu_k = bb["cu_seqlens_kv"].to(device).to(torch.int32)
    max_q = int(bb["max_seqlen_q"])
    max_k = int(bb["max_seqlen_kv"])
    print("\n[varlen-rerun] calling flash_attn_varlen_func with dumped q/k/v …")
    out_varlen_run = flash_attn_varlen_func(
        q_v, k_v, v_v,
        cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
        max_seqlen_q=max_q, max_seqlen_k=max_k,
        softmax_scale=ss, causal=True,
    )
    H = bb["num_q_heads"]
    D = bb["head_dim"]
    varlen_out_dump = bb["out"].to(device).view(-1, H, D)
    if isinstance(out_varlen_run, tuple):
        out_varlen_run = out_varlen_run[0]
    eq = torch.equal(out_varlen_run, varlen_out_dump)
    diff = (out_varlen_run.float() - varlen_out_dump.float()).abs()
    print(f"  match with dumped varlen out: eq={eq}  max_abs={diff.max().item():.3e}")

    # Live head-to-head: slice B out of both re-run outputs.
    out_tree_B_live = torch.cat(
        [out_tree_run[0, 0:727], out_tree_run[0, 3548:10540]], dim=0
    ).view(7719, H, D)
    out_varlen_B_live = out_varlen_run[0:7719]
    diff = (out_tree_B_live.float() - out_varlen_B_live.float()).abs()
    print("\n[head-to-head, fresh kernel calls] tree B vs varlen B output:")
    print(f"  max_abs={diff.max().item():.3e}  mean_abs={diff.mean().item():.3e}")
    shared_diff = (
        out_tree_B_live[0:727].float() - out_varlen_B_live[0:727].float()
    ).abs()
    leaf_diff = (
        out_tree_B_live[727:7719].float() - out_varlen_B_live[727:7719].float()
    ).abs()
    print(f"  shared   [0:727)    max_abs={shared_diff.max().item():.3e}")
    print(f"  B_unique [727:7719) max_abs={leaf_diff.max().item():.3e}")


if __name__ == "__main__":
    main()
