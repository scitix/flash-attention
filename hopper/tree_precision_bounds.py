"""Centralized precision bounds for FA3 tree-attention tests.

All precision assertions in the tree-attention suite go through the helpers
here, so the bounds live in *one* place instead of being scattered as
``atol = max(fp, 1e-3)`` / ``atol = 0.05`` / ``atol = 5e-3`` across 7
different tests with subtly different provenance.

Two comparison modes
--------------------
Tree-attention precision tests fall into two distinct comparison modes,
and the "right" tolerance differs between them.

**vs_varlen** — compare ``flash_attn_tree_func`` against
``flash_attn_varlen_func`` on the same (q, k, v) + an expanded per-leaf
packing. This is the **contract test**: the tree kernel is internally
implemented as FA3 varlen+paged-KV with ``page_size=1``, so tree output
and varlen output run the same GEMM/softmax code path. Diffs should be
near-bit-identical — at most a few ULP of tile-boundary reordering noise,
*not* a full bf16 quantization budget.

**vs_fp32_ref** — compare ``flash_attn_tree_func`` output against an
fp32 torch SDPA reference expanded through a dense mask. This is the
**absolute correctness test**: the tree kernel's bf16/fp16 output
legitimately accumulates dtype quantization error against the fp32 GT,
so the tolerance must absorb one full quantization budget.

Having both modes available (and naming them at call sites) prevents the
usual drift where a test started as "kernel-vs-kernel" with a tight
bound, grew an fp32-ref check next to it, and then the tight bound got
loosened to accommodate the fp32 comparison — silently masking future
regressions of the kernel-vs-kernel case.

Tolerance formula
-----------------
Both modes use the same shape::

    atol = max(fp_rounding * safety_fp,  algo_floor)

- ``fp_rounding`` is the ``2 * (ref + 0.3 - 0.3 - ref).abs().max()``
  trick (evaluated in ``ref.dtype`` so it catches that dtype's
  quantization, not cast-up fp32's).
- ``safety_fp`` is a ULP budget multiplier.
- ``algo_floor`` is the *minimum* atol — captures the algorithmic
  accumulation noise even when the ref tensor happens to have tiny
  magnitude. Historically this is what actually did the work in the
  tree suite; it is empirically tight enough to have caught the GQA
  single-node 5e-2 regression and the mixed-leaf-lengths second-leaf
  ~4e-3 regression while staying flake-free on bf16 CI across thousands
  of runs.

The defaults were read off the tests that existed before this module
was introduced. Changes here are deliberate suite-wide tightenings or
looseings and should be justified in a commit message.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import torch


@dataclass(frozen=True)
class Bound:
    """Tolerance configuration for one comparison mode × direction.

    Attributes:
        safety_fp: multiplier on the dtype-ULP contribution. ``2`` covers
            "one ULP of both operands plus one ULP of the diff".
        algo_floor: minimum atol regardless of the ref tensor's magnitude.
            Captures algorithmic noise (softmax + accumulation) that is
            independent of how large the output happens to be.
        floor_rationale: free-form comment that travels with the bound,
            shown in failure diagnostics so the reader understands *why*
            the bound was picked.
    """
    safety_fp: float
    algo_floor: float
    floor_rationale: str


# ---- Forward bounds ---------------------------------------------------------
#
# vs_varlen: tree fwd *is* varlen+paged with page_size=1, so output is
# expected to be near-bit-identical. The right thing is to hold a TIGHT
# constant floor — adding a ULP contribution would "forgive" a noise
# level that this mode should not be producing in the first place, and
# makes the bound grow with output magnitude for no good reason.
# safety_fp=0 means the ULP term is unused; algo_floor is the whole atol.
FWD_VS_VARLEN = Bound(
    safety_fp=0.0,
    algo_floor=1e-3,
    floor_rationale=(
        "same FA3 kernel dispatch as varlen+paged KV; diff should be "
        "near-bit-identical, which is empirically the case. 1e-3 is "
        "loose enough to never flake across thousands of CI runs and "
        "tight enough to catch GQA single-node (5e-2, 50x margin) and "
        "mixed-leaf-lengths (~4e-3) regressions clearly."
    ),
)

# vs_fp32_ref: tree bf16 output is legitimately dtype-quantized against
# a fp32 torch SDPA reference. The ULP contribution IS meaningful here
# because the bound has to absorb one full bf16/fp16 rounding budget.
FWD_VS_FP32_REF = Bound(
    safety_fp=1.0,
    algo_floor=5e-3,
    floor_rationale=(
        "bf16/fp16 output vs fp32 torch SDPA reference. safety_fp=1 "
        "grants one dtype ULP per element, sufficient because FA3's "
        "online softmax does the accumulation in fp32 internally. "
        "The 5e-3 floor matches test_flash_attn_tree_mixed_leaf_lengths."
    ),
)

# vs_varlen with heavy GQA/MQA (H/H_kv ≥ 8). Same kernel dispatch as
# FWD_VS_VARLEN, but Q-head grouping accumulates one extra layer of
# bf16 noise at the gather step. 5e-3 is the level previously hard-coded
# at test_flash_attn_tree_single_node_gqa_matches_varlen; keeping it as
# a separate Bound so GQA-heavy call sites can opt in explicitly.
FWD_VS_VARLEN_GQA_HEAVY = Bound(
    safety_fp=0.0,
    algo_floor=5e-3,
    floor_rationale=(
        "same kernel, GQA 8:1 or heavier. Q-head grouping at the paged "
        "gather adds bf16 noise past the 1e-3 floor. 5e-3 matches "
        "test_flash_attn_tree_single_node_gqa_matches_varlen."
    ),
)


# ---- Backward bounds --------------------------------------------------------
#
# Backward accumulation is deeper: dq flows through a K scan, dk/dv through
# an M scan, gradients compound across H heads. Like the forward case, the
# vs_varlen mode uses a constant floor only; vs_fp32_ref adds the ULP term.
BWD_VS_VARLEN = Bound(
    safety_fp=0.0,
    algo_floor=5e-3,
    floor_rationale=(
        "same kernel, same dispatch; gradient accumulation adds a small "
        "amount of tile-boundary noise. 5e-3 empirically tight on MHA "
        "and GQA {2:1, 4:1} backward; matches test_flash_attn_tree_bwd_vs_varlen."
    ),
)

BWD_VS_VARLEN_GQA_HEAVY = Bound(
    safety_fp=0.0,
    algo_floor=0.05,
    floor_rationale=(
        "MQA and heavy GQA (≥ 8:1 Q/KV head ratio): dk/dv accumulation "
        "across 8+ Q heads compounds bf16 noise past the 5e-3 floor. "
        "The 0.05 floor matches the historical test_flash_attn_tree_bwd_gqa "
        "threshold; see BUG_REPORT_GQA_SINGLE_NODE.md."
    ),
)

BWD_VS_FP32_REF = Bound(
    safety_fp=1.0,
    algo_floor=1e-2,
    floor_rationale=(
        "bf16/fp16 backward vs fp32 reference. Absorbs both the dtype "
        "quantization (safety_fp=1) and the scan-depth algorithmic "
        "noise (1e-2 floor)."
    ),
)


# ---- Low-level computation --------------------------------------------------

def fp_rounding_ulp(ref: torch.Tensor) -> float:
    """Estimate of one ULP of ``ref`` at its own magnitude, in its own dtype.

    Computed as ``2 * (ref + 0.3 - 0.3 - ref).abs().max()`` evaluated in
    ``ref``'s native dtype. The ``+0.3`` / ``-0.3`` pair forces a cast
    through that dtype's representable grid; the residual is one ULP of
    quantization. The ``2 *`` makes it a 2-ULP budget so the derived
    bound covers "one ULP of both operands" without a separate term.

    For bf16 values around 1.0 this returns ~7.8e-3; for fp16 ~4.9e-4;
    for fp32 ~1.2e-7. Returns 0 for empty or non-floating tensors.
    """
    if ref.numel() == 0 or not ref.dtype.is_floating_point:
        return 0.0
    # IMPORTANT: evaluate in ref.dtype, not fp32. Casting to fp32 first
    # would measure fp32 rounding (always ~1e-7) instead of the actual
    # dtype's ULP, and the resulting atol would be 4+ orders of magnitude
    # too tight for bf16/fp16 comparisons.
    work = ref.detach()
    c = torch.tensor(0.3, dtype=work.dtype, device=work.device)
    return float(2.0 * (work + c - c - work).abs().max().item())


def bound_atol(ref: torch.Tensor, bound: Bound) -> float:
    """Compute the effective atol for a ref tensor under a given Bound."""
    ulp = fp_rounding_ulp(ref)
    return max(ulp * bound.safety_fp, bound.algo_floor)


# ---- Public call sites ------------------------------------------------------
#
# These are what tests should import. Naming them by *purpose* (not by
# dtype or direction alone) is deliberate — the purpose is the thing that
# determines the right tolerance, and the name should say so at the call
# site.

def fwd_atol_vs_varlen(ref: torch.Tensor, *, gqa_heavy: bool = False) -> float:
    """Tree fwd output vs flash_attn_varlen_func output (contract).

    Set ``gqa_heavy=True`` for MQA or GQA with H/H_kv ≥ 8; Q-head
    grouping at the gather step adds one extra layer of bf16 noise.
    """
    bound = FWD_VS_VARLEN_GQA_HEAVY if gqa_heavy else FWD_VS_VARLEN
    return bound_atol(ref, bound)


def fwd_atol_vs_fp32_ref(ref: torch.Tensor) -> float:
    """Tree fwd output vs fp32 torch SDPA reference (correctness)."""
    return bound_atol(ref, FWD_VS_FP32_REF)


def bwd_atol_vs_varlen(ref: torch.Tensor, *, gqa_heavy: bool = False) -> float:
    """Tree bwd gradient vs flash_attn_varlen_func gradient (contract).

    Set ``gqa_heavy=True`` when the test exercises MQA or GQA with
    Q/KV head ratio ≥ 8; dk/dv accumulation across 8+ Q heads compounds
    bf16 noise past the standard 5e-3 floor.
    """
    bound = BWD_VS_VARLEN_GQA_HEAVY if gqa_heavy else BWD_VS_VARLEN
    return bound_atol(ref, bound)


def bwd_atol_vs_fp32_ref(ref: torch.Tensor) -> float:
    """Tree bwd gradient vs fp32 reference gradient (correctness)."""
    return bound_atol(ref, BWD_VS_FP32_REF)


# ---- Diagnostics ------------------------------------------------------------

def explain_diff(
    name: str,
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    atol: float,
    topk: int = 5,
    bound: Optional[Bound] = None,
) -> str:
    """Format a precision-failure diagnostic for assertion messages.

    Always includes the atol budget, how far over it we are, and the top
    offending positions, so CI output is directly actionable without
    rerunning with -s or attaching a debugger.
    """
    diff = (got.detach().float() - ref.detach().float()).abs()
    max_diff = float(diff.max().item())
    status = "OK" if max_diff <= atol else "FAIL"
    lines = [
        f"{name}: max_diff={max_diff:.4e} atol={atol:.4e} "
        f"status={status} "
        f"(ratio={max_diff / max(atol, 1e-30):.2f}x)",
    ]
    if bound is not None:
        lines.append(
            f"  bound = safety_fp * fp_ulp  ||  algo_floor = "
            f"{bound.safety_fp:g} * {fp_rounding_ulp(ref):.2e}  ||  "
            f"{bound.algo_floor:.2e}"
        )
        lines.append(f"  rationale: {bound.floor_rationale}")
    lines.append(
        f"  ref.shape={tuple(ref.shape)} ref.dtype={ref.dtype} "
        f"ref.abs.max={float(ref.detach().float().abs().max().item()):.4e}"
    )
    if max_diff > atol:
        flat = diff.flatten()
        k = min(topk, flat.numel())
        top_vals, top_idx = flat.topk(k)
        lines.append(f"  top-{k} diffs:")
        for v, i in zip(top_vals.tolist(), top_idx.tolist()):
            coords = torch.as_tensor(i).reshape(1)
            coord_nd = [int(c.item()) for c in torch.unravel_index(coords, ref.shape)]
            lines.append(f"    diff={v:.4e} at {tuple(coord_nd)}")
    return "\n".join(lines)


__all__ = [
    "Bound",
    "FWD_VS_VARLEN", "FWD_VS_VARLEN_GQA_HEAVY", "FWD_VS_FP32_REF",
    "BWD_VS_VARLEN", "BWD_VS_VARLEN_GQA_HEAVY", "BWD_VS_FP32_REF",
    "fp_rounding_ulp", "bound_atol",
    "fwd_atol_vs_varlen", "fwd_atol_vs_fp32_ref",
    "bwd_atol_vs_varlen", "bwd_atol_vs_fp32_ref",
    "explain_diff",
]
