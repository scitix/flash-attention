#!/usr/bin/env python3
"""Debug script: compare backward precision between FA3 causal, FA3 non-causal, and tree attention."""

import torch
import math
from flash_attn_interface import flash_attn_func
from test_flash_attn_tree import (
    flash_attn_tree_func, flash_attn_tree_bwd_func,
    build_dense_tree_mask, attention_bwd_ref_with_mask,
    TOPOLOGY_FACTORIES,
)


def fp32_causal_ref_bwd(q, k, v, g, scale, causal=True):
    """fp32 reference backward with optional causal mask."""
    S = q.shape[1]
    nheads = q.shape[2]
    nheads_kv = k.shape[2]
    d = q.shape[3]
    nrep = nheads // nheads_kv

    q_f = q.float().requires_grad_(True)
    k_f = k.float().requires_grad_(True)
    v_f = v.float().requires_grad_(True)
    k_exp = k_f.unsqueeze(3).expand(-1, -1, -1, nrep, -1).reshape(1, S, nheads, d)
    v_exp = v_f.unsqueeze(3).expand(-1, -1, -1, nrep, -1).reshape(1, S, nheads, d)
    scores = torch.einsum("bqhd,bkhd->bhqk", q_f, k_exp) * scale
    if causal:
        cm = torch.triu(torch.ones(S, S, device=q.device), diagonal=1).bool()
        scores.masked_fill_(cm, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    out_ref = torch.einsum("bhqk,bkhd->bqhd", attn, v_exp)
    dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (q_f, k_f, v_f), g.float())
    return out_ref, dq_ref, dk_ref, dv_ref


def print_header(title):
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")
    print(f"{'Config':30s} {'dq':>10s} {'dk':>10s} {'dv':>10s}")
    print("-" * 65)


def main():
    torch.manual_seed(42)
    device = "cuda"
    dtype = torch.bfloat16
    nheads, nheads_kv, d = 4, 2, 128
    scale = 1.0 / math.sqrt(d)

    # ----------------------------------------------------------------
    # Exp1: single_node tree vs FA3 causal — same fp32 causal reference
    # ----------------------------------------------------------------
    print_header("Exp1: single_node tree vs FA3 causal (same fp32 ref)")

    for S in [128, 256, 512]:
        q = torch.randn(1, S, nheads, d, device=device, dtype=dtype)
        k = torch.randn(1, S, nheads_kv, d, device=device, dtype=dtype)
        v = torch.randn(1, S, nheads_kv, d, device=device, dtype=dtype)
        g = torch.randn(1, S, nheads, d, device=device, dtype=dtype)

        _, dq_ref, dk_ref, dv_ref = fp32_causal_ref_bwd(q, k, v, g, scale, causal=True)

        # FA3 causal
        q1 = q.detach().requires_grad_(True)
        k1 = k.detach().requires_grad_(True)
        v1 = v.detach().requires_grad_(True)
        out_c = flash_attn_func(q1, k1, v1, causal=True, softmax_scale=scale)
        dq_c, dk_c, dv_c = torch.autograd.grad(out_c, (q1, k1, v1), g)

        # Tree single_node
        cu = torch.tensor([0, S], dtype=torch.int32)
        par = torch.tensor([-1], dtype=torch.int32)
        out_t, lse_t = flash_attn_tree_func(q, k, v, cu, par, softmax_scale=scale)
        dq_t, dk_t, dv_t = flash_attn_tree_bwd_func(
            g, q, k, v, out_t, lse_t, cu, par, softmax_scale=scale
        )

        fwd_diff = (out_c - out_t).abs().max().item()

        def row(label, dq, dk, dv):
            print(f"{label:30s} {dq:10.6f} {dk:10.6f} {dv:10.6f}")

        row(f"S={S} FA3 causal",
            (dq_c.float() - dq_ref).abs().max().item(),
            (dk_c.float() - dk_ref).abs().max().item(),
            (dv_c.float() - dv_ref).abs().max().item())
        row(f"S={S} Tree single_node",
            (dq_t.float() - dq_ref).abs().max().item(),
            (dk_t.float() - dk_ref).abs().max().item(),
            (dv_t.float() - dv_ref).abs().max().item())
        row(f"S={S} Tree vs Causal (direct)",
            (dq_t.float() - dq_c.float()).abs().max().item(),
            (dk_t.float() - dk_c.float()).abs().max().item(),
            (dv_t.float() - dv_c.float()).abs().max().item())
        print(f"  (fwd output diff: {fwd_diff:.8f})")
        print()

    # ----------------------------------------------------------------
    # Exp2: FA3 causal vs non-causal backward precision
    # ----------------------------------------------------------------
    print_header("Exp2: FA3 causal vs non-causal backward precision")

    for S in [128, 256, 512]:
        q = torch.randn(1, S, nheads, d, device=device, dtype=dtype)
        k = torch.randn(1, S, nheads_kv, d, device=device, dtype=dtype)
        v = torch.randn(1, S, nheads_kv, d, device=device, dtype=dtype)
        g = torch.randn(1, S, nheads, d, device=device, dtype=dtype)

        for causal in [False, True]:
            q1 = q.detach().requires_grad_(True)
            k1 = k.detach().requires_grad_(True)
            v1 = v.detach().requires_grad_(True)
            out = flash_attn_func(q1, k1, v1, causal=causal, softmax_scale=scale)
            dq_fa, dk_fa, dv_fa = torch.autograd.grad(out, (q1, k1, v1), g)

            _, dq_ref, dk_ref, dv_ref = fp32_causal_ref_bwd(
                q, k, v, g, scale, causal=causal
            )

            label = f"S={S} {'causal':>10s}" if causal else f"S={S} {'non-causal':>10s}"
            print(f"{label:30s} "
                  f"{(dq_fa.float() - dq_ref).abs().max().item():10.6f} "
                  f"{(dk_fa.float() - dk_ref).abs().max().item():10.6f} "
                  f"{(dv_fa.float() - dv_ref).abs().max().item():10.6f}")
        print()

    # ----------------------------------------------------------------
    # Exp3: Tree attention all topologies — compare against fp32 dense-mask ref
    #        (the same ref used in test_flash_attn_tree.py)
    # ----------------------------------------------------------------
    print_header("Exp3: Tree attention bwd, all topologies vs fp32 dense-mask ref")

    for S in [128, 256, 512]:
        for topo_name in ["single_node", "binary", "deep_chain", "wide_fanout"]:
            factory = TOPOLOGY_FACTORIES[topo_name]
            cu_node_lens, node_parent = factory(S)
            actual_S = cu_node_lens[-1].item()

            q = torch.randn(1, actual_S, nheads, d, device=device, dtype=dtype)
            k = torch.randn(1, actual_S, nheads_kv, d, device=device, dtype=dtype)
            v = torch.randn(1, actual_S, nheads_kv, d, device=device, dtype=dtype)

            mask = build_dense_tree_mask(cu_node_lens, node_parent)
            out_ref, dout_ref, dq_ref, dk_ref, dv_ref = attention_bwd_ref_with_mask(
                q, k, v, mask, scale
            )
            out_t, lse_t = flash_attn_tree_func(
                q, k, v, cu_node_lens, node_parent, softmax_scale=scale
            )
            dq_t, dk_t, dv_t = flash_attn_tree_bwd_func(
                dout_ref.to(device).to(dtype),
                q, k, v, out_t, lse_t,
                cu_node_lens, node_parent,
                softmax_scale=scale,
            )

            label = f"S={S} {topo_name}"
            print(f"{label:30s} "
                  f"{(dq_t.float() - dq_ref.float()).abs().max().item():10.6f} "
                  f"{(dk_t.float() - dk_ref.float()).abs().max().item():10.6f} "
                  f"{(dv_t.float() - dv_ref.float()).abs().max().item():10.6f}")
        print()

    print("\nDone.")


if __name__ == "__main__":
    main()
