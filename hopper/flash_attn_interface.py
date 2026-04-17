# Copyright (c) 2023, Tri Dao.

from typing import Optional, Union, List, Tuple

import os
import torch
import torch.nn as nn
import warnings


USE_TRITON_ROCM = os.getenv("FLASH_ATTENTION_TRITON_AMD_ENABLE", "FALSE") == "TRUE"
if not USE_TRITON_ROCM and getattr(torch.version, 'hip', None) is not None:
    try:
        import flash_attn_3._C
    except ImportError:
        warnings.warn("flash_attn_3._C (which has ROCm/HIP kernels) not found, falling back to Triton implementation")
        USE_TRITON_ROCM = True

if USE_TRITON_ROCM:
    from aiter.ops.triton._triton_kernels.flash_attn_triton_amd import flash_attn_3 as flash_attn_3_gpu
else:
    # isort: off
    # We need to import the CUDA kernels after importing torch
    import flash_attn_3._C # Registers operators with PyTorch

    # isort: on

    flash_attn_3_gpu = torch.ops.flash_attn_3

def maybe_contiguous(x):
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x


def round_multiple(x, m):
    return (x + m - 1) // m * m


def round_up_headdim(head_size: int) -> int:
    from flash_attn_config import CONFIG

    if not CONFIG["build_flags"]["FLASHATTENTION_DISABLE_HDIM64"]:
        if head_size <= 64:
            return 64
    if not CONFIG["build_flags"]["FLASHATTENTION_DISABLE_HDIM96"]:
        if head_size <= 96:
            return 96
    if not CONFIG["build_flags"]["FLASHATTENTION_DISABLE_HDIM128"]:
        if head_size <= 128:
            return 128
    if not CONFIG["build_flags"]["FLASHATTENTION_DISABLE_HDIM192"]:
        if head_size <= 192:
            return 192
    if not CONFIG["build_flags"]["FLASHATTENTION_DISABLE_HDIM256"]:
        if head_size <= 256:
            return 256
    return 256


@torch.library.custom_op("flash_attn_3::_flash_attn_forward", mutates_args=(), device_types="cuda")
def _flash_attn_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_new: Optional[torch.Tensor] = None,
    v_new: Optional[torch.Tensor] = None,
    qv: Optional[torch.Tensor] = None,
    out_: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    cu_seqlens_k_new: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    page_table: Optional[torch.Tensor] = None,
    kv_batch_idx: Optional[torch.Tensor] = None,
    leftpad_k: Optional[torch.Tensor] = None,
    rotary_cos: Optional[torch.Tensor] = None,
    rotary_sin: Optional[torch.Tensor] = None,
    seqlens_rotary: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size_left: int = -1,
    window_size_right: int = -1,
    attention_chunk: int = 0,
    softcap: float = 0.0,
    rotary_interleaved: bool = True,
    scheduler_metadata: Optional[torch.Tensor] = None,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    sm_margin: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, k_new, v_new = [maybe_contiguous(x) for x in (q, k, k_new, v_new)]
    v = v.contiguous() if v.stride(-1) != 1 and v.stride(-3) != 1 else v
    cu_seqlens_q, cu_seqlens_k, cu_seqlens_k_new = [
        maybe_contiguous(x) for x in (cu_seqlens_q, cu_seqlens_k, cu_seqlens_k_new)
    ]
    seqused_q, seqused_k = [maybe_contiguous(x) for x in (seqused_q, seqused_k)]
    page_table, kv_batch_idx, leftpad_k = [
        maybe_contiguous(x) for x in (page_table, kv_batch_idx, leftpad_k)
    ]
    rotary_cos, rotary_sin = [maybe_contiguous(x) for x in (rotary_cos, rotary_sin)]
    seqlens_rotary = maybe_contiguous(seqlens_rotary)
    out, softmax_lse, out_accum, softmax_lse_accum = flash_attn_3_gpu.fwd(
        q,
        k,
        v,
        k_new,
        v_new,
        qv,
        out_,
        cu_seqlens_q,
        cu_seqlens_k,
        cu_seqlens_k_new,
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        page_table,
        kv_batch_idx,
        leftpad_k,
        rotary_cos,
        rotary_sin,
        seqlens_rotary,
        q_descale,
        k_descale,
        v_descale,
        softmax_scale,
        causal,
        window_size_left,
        window_size_right,
        attention_chunk,
        softcap,
        rotary_interleaved,
        scheduler_metadata,
        num_splits,
        pack_gqa,
        sm_margin,
    )

    if out_accum is None:
        out_accum = torch.tensor([], device=out.device)

    if softmax_lse_accum is None:
        softmax_lse_accum = torch.tensor([], device=out.device)

    return out, softmax_lse, out_accum, softmax_lse_accum


@torch.library.register_fake("flash_attn_3::_flash_attn_forward")
def _flash_attn_forward_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_new: Optional[torch.Tensor] = None,
    v_new: Optional[torch.Tensor] = None,
    qv: Optional[torch.Tensor] = None,
    out_: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    cu_seqlens_k_new: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    page_table: Optional[torch.Tensor] = None,
    kv_batch_idx: Optional[torch.Tensor] = None,
    leftpad_k: Optional[torch.Tensor] = None,
    rotary_cos: Optional[torch.Tensor] = None,
    rotary_sin: Optional[torch.Tensor] = None,
    seqlens_rotary: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size_left: int = -1,
    window_size_right: int = -1,
    attention_chunk: int = 0,
    softcap: float = 0.0,
    rotary_interleaved: bool = True,
    scheduler_metadata: Optional[torch.Tensor] = None,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    sm_margin: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Symbolic fake implementation of flash attention forward.
    Returns tensors with the correct shapes and dtypes without actual computation.
    """

    # Determine if we're in varlen mode
    is_varlen_q = cu_seqlens_q is not None

    # Get dimensions from query tensor
    if is_varlen_q:
        # varlen mode: q is (total_q, num_heads, head_size)
        total_q, num_heads, head_size = q.shape
        batch_size = cu_seqlens_q.shape[0] - 1

        if max_seqlen_q is None:
            raise ValueError("max_seqlen_q must be provided if cu_seqlens_q is provided")
        seqlen_q = max_seqlen_q
    else:
        # batch mode: q is (batch_size, seqlen_q, num_heads, head_size)
        batch_size, seqlen_q, num_heads, head_size = q.shape
        total_q = batch_size * q.shape[1]
    # Get value head dimension
    head_size_v = v.shape[-1]

    # Determine output dtype (FP8 inputs produce BF16 outputs)
    q_type = q.dtype
    if q_type == torch.float8_e4m3fn:
        out_dtype = torch.bfloat16
    else:
        out_dtype = q_type

    # Create output tensor
    if out_ is not None:
        # If out_ is provided, _flash_attn_forward becomes non-functional
        raise TypeError("Tracing (torch.compile/torch.export) with pre-allocated output tensor is not supported.")

    if is_varlen_q:
        out = torch.empty((total_q, num_heads, head_size_v), dtype=out_dtype, device=q.device)
    else:
        out = torch.empty((batch_size, seqlen_q, num_heads, head_size_v), dtype=out_dtype, device=q.device)

    # Create softmax_lse tensor
    if is_varlen_q:
        softmax_lse = torch.empty((num_heads, total_q), dtype=torch.float32, device=q.device)
    else:
        softmax_lse = torch.empty((batch_size, num_heads, seqlen_q), dtype=torch.float32, device=q.device)

    # TODO(guilhermeleobas): Implement "get_num_splits"
    # There's an heuristic to compute num_splits when "num_splits <= 0"
    # assert that num_splits is > 0 for now
    if num_splits <= 0:
        raise ValueError(f"tracing (torch.compile/torch.export) with num_splits <= 0 not supported. Got {num_splits=}")

    if num_splits > 1:
        if is_varlen_q:
            out_accum = torch.empty((num_splits, num_heads, total_q, head_size_v), dtype=torch.float32, device=q.device)
            softmax_lse_accum = torch.empty((num_splits, num_heads, total_q), dtype=torch.float32, device=q.device)
        else:
            out_accum = torch.empty((num_splits, batch_size, num_heads, seqlen_q, head_size_v), dtype=torch.float32, device=q.device)
            softmax_lse_accum = torch.empty((num_splits, batch_size, num_heads, seqlen_q), dtype=torch.float32, device=q.device)
    else:
        # Tensors are not set when num_splits < 1
        out_accum = torch.tensor([], device=out.device)
        softmax_lse_accum = torch.tensor([], device=out.device)

    return out, softmax_lse, out_accum, softmax_lse_accum


@torch.library.custom_op("flash_attn_3::_flash_attn_backward", mutates_args=("dq", "dk", "dv"), device_types="cuda")
def _flash_attn_backward(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    sequed_q: Optional[torch.Tensor] = None,
    sequed_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    dq: Optional[torch.Tensor] = None,
    dk: Optional[torch.Tensor] = None,
    dv: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    is_causal: bool = False,
    window_size_left: int = -1,
    window_size_right: int = -1,
    softcap: float = 0.0,
    deterministic: bool = False,
    sm_margin: int = 0,
) -> torch.Tensor:
    # dq, dk, dv are allocated by us so they should already be contiguous
    dout, q, k, v, out = [maybe_contiguous(x) for x in (dout, q, k, v, out)]
    softmax_d, *rest = flash_attn_3_gpu.bwd(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        dq,
        dk,
        dv,
        cu_seqlens_q,
        cu_seqlens_k,
        sequed_q,
        sequed_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        is_causal,
        window_size_left,
        window_size_right,
        softcap,
        deterministic,
        sm_margin,
    )
    return softmax_d


@torch.library.register_fake("flash_attn_3::_flash_attn_backward")
def _flash_attn_backward_fake(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    sequed_q: Optional[torch.Tensor] = None,
    sequed_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    dq: Optional[torch.Tensor] = None,
    dk: Optional[torch.Tensor] = None,
    dv: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    is_causal: bool = False,
    window_size_left: int = -1,
    window_size_right: int = -1,
    softcap: float = 0.0,
    deterministic: bool = False,
    sm_margin: int = 0,
) -> torch.Tensor:

    is_varlen_q = cu_seqlens_q is not None
    is_varlen_k = cu_seqlens_q is not None
    is_varlen = is_varlen_q or is_varlen_k or sequed_q is not None or sequed_k is not None

    if not is_varlen_q:
        batch_size = q.size(0)
        seqlen_q = q.size(1)
        seqlen_k = k.size(1)
        total_q = batch_size * q.size(1)
    else:
        batch_size = cu_seqlens_q.size(0) - 1
        total_q = q.size(0)
        seqlen_q = max_seqlen_q
        seqlen_k = max_seqlen_k

    if window_size_left >= seqlen_k - 1:
        window_size_left = -1

    if window_size_right >= seqlen_q - 1:
        window_size_right = -1

    if is_causal:
        window_size_right = 0

    is_causal = window_size_left < 0 and window_size_right == 0

    head_size = q.size(-1)
    head_size_v = v.size(-1)
    head_size_rounded = round_up_headdim(max(head_size, head_size_v))

    # Hopper gpus uses cuda compute capabilities 9.0
    cap = torch.cuda.get_device_capability(q.device)
    arch = cap[0] * 10 + cap[1]

    is_local = (window_size_left >= 0 or window_size_right >= 0) and not is_causal

    if head_size_rounded <= 64:
        kBlockM_sm90 = 96 if (is_causal and softcap > 0.0) else 128
    elif head_size_rounded <= 96:
        kBlockM_sm90 = 64
    elif head_size_rounded <= 128:
        kBlockM_sm90 = 64 if (is_causal or is_local or softcap > 0.0) else 80
    else:
        kBlockM_sm90 = 64

    kBlockM_sm80 = 128 if head_size_rounded <= 64 else 64
    kBlockM_sm86 = 64 if head_size_rounded <= 192 else 32

    if arch >= 90:
        kBlockM = kBlockM_sm90
    elif arch == 86 or arch == 89:
        kBlockM = kBlockM_sm86
    else:
        kBlockM = kBlockM_sm80

    num_heads = q.shape[-2]
    seqlen_q_rounded = round_multiple(seqlen_q, kBlockM)

    total_q_padded_rounded = round_multiple(total_q + batch_size * kBlockM, kBlockM)

    dq = torch.empty_like(q) if dq is None else dq
    dk = torch.empty_like(k) if dk is None else dk
    dv = torch.empty_like(v) if dv is None else dv

    if not is_varlen:
        softmax_d = torch.empty((batch_size, num_heads, seqlen_q_rounded), dtype=torch.float32, device=q.device)
    else:
        softmax_d = torch.empty((num_heads, total_q_padded_rounded), dtype=torch.float32, device=q.device)

    return softmax_d


def setup_context(ctx, inputs, output):
    q, k, v = inputs[:3]
    out, softmax_lse, _, _ = output
    ctx.save_for_backward(q, k, v, out, softmax_lse)
    ctx.softmax_scale = inputs[-11]
    ctx.causal = inputs[-10]
    ctx.window_size = [inputs[-9], inputs[-8]]
    ctx.attention_chunk = inputs[-7]
    ctx.softcap = inputs[-6]
    ctx.sm_margin = inputs[-1]


def _backward(ctx, dout, *grads):
    q, k, v, out, softmax_lse = ctx.saved_tensors
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    _flash_attn_backward(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        None, None, # cu_seqlens_q, cu_seqlens_k,
        None, None, # sequed_q, sequed_k,
        None, None, # max_seqlen_q, max_seqlen_k,
        dq,
        dk,
        dv,
        ctx.softmax_scale,
        ctx.causal,
        ctx.window_size[0],
        ctx.window_size[1],
        ctx.softcap,
        False, # deterministic
        ctx.sm_margin,
    )
    return dq, dk, dv, *((None,) * 21)


_flash_attn_forward.register_autograd(_backward, setup_context=setup_context)



class FlashAttnQKVPackedFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkv,
        softmax_scale,
        causal,
        q_descale=None, k_descale=None, v_descale=None,
        window_size=(-1, -1),
        attention_chunk=0,
        softcap=0.0,
        deterministic=False,
        num_heads_q=None,
        sm_margin=0,
        return_softmax=False,
    ):
        if softmax_scale is None:
            softmax_scale = qkv.shape[-1] ** (-0.5)
        if qkv.dim() == 5:
            assert qkv.shape[-3] == 3
            q, k, v = qkv.unbind(dim=-3)
        else:
            assert qkv.dim() == 4
            assert num_heads_q is not None
            num_heads_k = (qkv.shape[2] - num_heads_q) // 2
            assert num_heads_k * 2 + num_heads_q == qkv.shape[2]
            q, k, v = qkv.split([num_heads_q, num_heads_k, num_heads_k], dim=-2)
        out, softmax_lse, *rest = _flash_attn_forward(
            q,
            k,
            v,
            None, None,  # k_new, v_new
            None,  # qv
            None,  # out
            None, None, None,   # cu_seqlens_q/k/k_new
            None, None,   # seqused_q/k
            None, None,   # max_seqlen_q/k
            None, None, None,   # page_table, kv_batch_idx, leftpad_k,
            None, None, None,  # rotary_cos/sin, seqlens_rotary
            q_descale, k_descale, v_descale,
            softmax_scale,
            causal=causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            attention_chunk=attention_chunk,
            softcap=softcap,
            sm_margin=sm_margin,
        )
        # ctx.save_for_backward(q, k, v, out_padded, softmax_lse)
        ctx.save_for_backward(q, k, v, out, softmax_lse)
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_size = window_size
        ctx.attention_chunk = attention_chunk
        ctx.softcap = softcap
        ctx.deterministic = deterministic
        ctx.ndim = qkv.dim()
        ctx.sm_margin = sm_margin
        return (out, softmax_lse) if return_softmax else out

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse = ctx.saved_tensors
        assert ctx.attention_chunk == 0, "FA3 backward does not support attention_chunk"
        if ctx.ndim == 5:
            qkv_shape = q.shape[:-2] + (3, *q.shape[-2:])
            dqkv = torch.empty(qkv_shape, dtype=q.dtype, device=q.device)
            dq, dk, dv = dqkv.unbind(dim=-3)
        else:
            num_heads_q = q.shape[2]
            num_heads_k = k.shape[2]
            qkv_shape = q.shape[:-2] + (num_heads_q + num_heads_k * 2, *q.shape[-1:])
            dqkv = torch.empty(qkv_shape, dtype=q.dtype, device=q.device)
            dq, dk, dv = dqkv.split([num_heads_q, num_heads_k, num_heads_k], dim=-2)
        _flash_attn_backward(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            None, None, # cu_seqlens_q, cu_seqlens_k,
            None, None, # sequed_q, sequed_k,
            None, None, # max_seqlen_q, max_seqlen_k,
            dq,
            dk,
            dv,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.deterministic,
            ctx.sm_margin,
        )
        dqkv = dqkv[..., : dout.shape[-1]]  # We could have padded the head dimension
        return dqkv, None, None, None, None, None, None, None, None, None, None, None, None


class FlashAttnFunc(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        softmax_scale,
        causal,
        qv=None,
        q_descale=None, k_descale=None, v_descale=None,
        window_size=(-1, -1),
        attention_chunk=0,
        softcap=0.0,
        num_splits=1,
        pack_gqa=None,
        deterministic=False,
        sm_margin=0,
        return_softmax=False,
    ):
        if softmax_scale is None:
            softmax_scale = (q.shape[-1] + (qv.shape[-1] if qv is not None else 0)) ** (-0.5)
        # out, q, k, v, out_padded, softmax_lse = _flash_attn_forward(
        out, softmax_lse, *rest = _flash_attn_forward(
            q,
            k,
            v,
            None, None,  # k_new, v_new
            qv,  # qv
            None,  # out
            None, None, None,   # cu_seqlens_q/k/k_new
            None, None,   # seqused_q/k
            None, None,   # max_seqlen_q/k
            None, None, None,   # page_table, kv_batch_idx, leftpad_k,
            None, None, None,  # rotary_cos/sin, seqlens_rotary
            q_descale, k_descale, v_descale,
            softmax_scale,
            causal=causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            attention_chunk=attention_chunk,
            softcap=softcap,
            num_splits=num_splits,
            pack_gqa=pack_gqa,
            sm_margin=sm_margin,
        )
        # ctx.save_for_backward(q, k, v, out_padded, softmax_lse)
        ctx.save_for_backward(q, k, v, out, softmax_lse)
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_size = window_size
        ctx.attention_chunk = attention_chunk
        ctx.softcap = softcap
        ctx.deterministic = deterministic
        ctx.sm_margin = sm_margin
        return (out, softmax_lse) if return_softmax else out

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse = ctx.saved_tensors
        assert ctx.attention_chunk == 0, "FA3 backward does not support attention_chunk"
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        _flash_attn_backward(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            None, None, # cu_seqlens_q, cu_seqlens_k,
            None, None, # sequed_q, sequed_k,
            None, None, # max_seqlen_q, max_seqlen_k,
            dq,
            dk,
            dv,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.deterministic,
            ctx.sm_margin,
        )
        dq = dq[..., : q.shape[-1]]  # We could have padded the head dimension
        dk = dk[..., : k.shape[-1]]
        dv = dv[..., : v.shape[-1]]
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None, None, None, None, None


class FlashAttnVarlenFunc(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        causal,
        qv=None,
        q_descale=None, k_descale=None, v_descale=None,
        window_size=(-1, -1),
        attention_chunk=0,
        softcap=0.0,
        num_splits=1,
        pack_gqa=None,
        deterministic=False,
        sm_margin=0,
        return_softmax=False,
    ):
        if softmax_scale is None:
            softmax_scale = (q.shape[-1] + (qv.shape[-1] if qv is not None else 0)) ** (-0.5)
        # out, q, k, v, out_padded, softmax_lse = _flash_attn_varlen_forward(
        out, softmax_lse, *rest = _flash_attn_forward(
            q,
            k,
            v,
            None, None,  # k_new, v_new
            qv,  # qv
            None,  # out
            cu_seqlens_q,
            cu_seqlens_k,
            None,   # cu_seqlens_k_new
            seqused_q,
            seqused_k,
            max_seqlen_q,
            max_seqlen_k,
            None, None, None,   # page_table, kv_batch_idx, leftpad_k,
            None, None, None,  # rotary_cos/sin, seqlens_rotary
            q_descale, k_descale, v_descale,
            softmax_scale,
            causal=causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            attention_chunk=attention_chunk,
            softcap=softcap,
            num_splits=num_splits,
            pack_gqa=pack_gqa,
            sm_margin=sm_margin,
        )
        # ctx.save_for_backward(q, k, v, out_padded, softmax_lse, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k)
        ctx.save_for_backward(q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k)
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_size = window_size
        ctx.attention_chunk = attention_chunk
        ctx.softcap = softcap
        ctx.deterministic = deterministic
        ctx.sm_margin = sm_margin
        return (out, softmax_lse) if return_softmax else out

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k = ctx.saved_tensors
        assert ctx.attention_chunk == 0, "FA3 backward does not support attention_chunk"
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        _flash_attn_backward(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
            ctx.max_seqlen_q,
            ctx.max_seqlen_k,
            dq,
            dk,
            dv,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.deterministic,
            ctx.sm_margin,
        )
        dq = dq[..., : q.shape[-1]]  # We could have padded the head dimension
        dk = dk[..., : k.shape[-1]]
        dv = dv[..., : v.shape[-1]]
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None


def flash_attn_qkvpacked_func(
    qkv,
    softmax_scale=None,
    causal=False,
    q_descale=None, k_descale=None, v_descale=None,
    window_size=(-1, -1),
    attention_chunk=0,
    softcap=0.0,
    deterministic=False,
    num_heads_q=None,
    sm_margin=0,
    return_attn_probs=False,
):
    """dropout_p should be set to 0.0 during evaluation
    If Q, K, V are already stacked into 1 tensor, this function will be faster than
    calling flash_attn_func on Q, K, V since the backward pass avoids explicit concatenation
    of the gradients of Q, K, V.
    For multi-query and grouped-query attention (MQA/GQA), please see
    flash_attn_kvpacked_func and flash_attn_func.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between [i - window_size[0], i + window_size[1]] inclusive.

    Arguments:
        qkv: (batch_size, seqlen, 3, nheads, headdim)
        dropout_p: float. Dropout probability.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        softcap: float. Anything > 0 activates softcapping attention.
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. A bias of (-alibi_slope * |i - j|) is added to
            the attention score of query i and key j.
        deterministic: bool. Whether to use the deterministic implementation of the backward pass,
            which is slightly slower and uses more memory. The forward pass is always deterministic.
        return_attn_probs: bool. Whether to return the attention probabilities. This option is for
           testing only. The returned probabilities are not guaranteed to be correct
           (they might not have the right scaling).
    Return:
        out: (batch_size, seqlen, nheads, headdim).
        softmax_lse [optional, if return_attn_probs=True]: (batch_size, nheads, seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
        S_dmask [optional, if return_attn_probs=True]: (batch_size, nheads, seqlen, seqlen).
            The output of softmax (possibly with different scaling). It also encodes the dropout
            pattern (negative means that location was dropped, nonnegative means it was kept).
    """
    return FlashAttnQKVPackedFunc.apply(
        qkv,
        softmax_scale,
        causal,
        q_descale, k_descale, v_descale,
        window_size,
        attention_chunk,
        softcap,
        deterministic,
        num_heads_q,
        sm_margin,
        return_attn_probs,
    )


def flash_attn_func(
    q,
    k,
    v,
    softmax_scale=None,
    causal=False,
    qv=None,
    q_descale=None, k_descale=None, v_descale=None,
    window_size=(-1, -1),
    attention_chunk=0,
    softcap=0.0,
    num_splits=1,
    pack_gqa=None,
    deterministic=False,
    sm_margin=0,
    return_attn_probs=False,
):
    """dropout_p should be set to 0.0 during evaluation
    Supports multi-query and grouped-query attention (MQA/GQA) by passing in KV with fewer heads
    than Q. Note that the number of heads in Q must be divisible by the number of heads in KV.
    For example, if Q has 6 heads and K, V have 2 heads, head 0, 1, 2 of Q will attention to head
    0 of K, V, and head 3, 4, 5 of Q will attention to head 1 of K, V.

    If causal=True, the causal mask is aligned to the bottom right corner of the attention matrix.
    For example, if seqlen_q = 2 and seqlen_k = 5, the causal mask (1 = keep, 0 = masked out) is:
        1 1 1 1 0
        1 1 1 1 1
    If seqlen_q = 5 and seqlen_k = 2, the causal mask is:
        0 0
        0 0
        0 0
        1 0
        1 1
    If the row of the mask is all zero, the output will be zero.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between
    [i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]] inclusive.

    Arguments:
        q: (batch_size, seqlen, nheads, headdim)
        k: (batch_size, seqlen, nheads_k, headdim)
        v: (batch_size, seqlen, nheads_k, headdim)
        dropout_p: float. Dropout probability.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. A bias of
            (-alibi_slope * |i + seqlen_k - seqlen_q - j|)
            is added to the attention score of query i and key j.
        deterministic: bool. Whether to use the deterministic implementation of the backward pass,
            which is slightly slower and uses more memory. The forward pass is always deterministic.
        return_attn_probs: bool. Whether to return the attention probabilities. This option is for
           testing only. The returned probabilities are not guaranteed to be correct
           (they might not have the right scaling).
    Return:
        out: (batch_size, seqlen, nheads, headdim).
        softmax_lse [optional, if return_attn_probs=True]: (batch_size, nheads, seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
    """
    return FlashAttnFunc.apply(
        q,
        k,
        v,
        softmax_scale,
        causal,
        qv,
        q_descale, k_descale, v_descale,
        window_size,
        attention_chunk,
        softcap,
        num_splits,
        pack_gqa,
        deterministic,
        sm_margin,
        return_attn_probs,
    )


def flash_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    seqused_q=None,
    seqused_k=None,
    softmax_scale=None,
    causal=False,
    qv=None,
    q_descale=None, k_descale=None, v_descale=None,
    window_size=(-1, -1),
    attention_chunk=0,
    softcap=0.0,
    num_splits=1,
    pack_gqa=None,
    deterministic=False,
    sm_margin=0,
    return_attn_probs=False,
):
    return FlashAttnVarlenFunc.apply(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        causal,
        qv,
        q_descale, k_descale, v_descale,
        window_size,
        attention_chunk,
        softcap,
        num_splits,
        pack_gqa,
        deterministic,
        sm_margin,
        return_attn_probs,
    )


def flash_attn_combine(out_partial, lse_partial, out=None, out_dtype=None):
    return flash_attn_3_gpu.fwd_combine(out_partial, lse_partial, out, out_dtype)


def flash_attn_with_kvcache(
    q,
    k_cache,
    v_cache,
    k=None,
    v=None,
    qv=None,
    rotary_cos=None,
    rotary_sin=None,
    cache_seqlens: Optional[Union[(int, torch.Tensor)]] = None,
    cache_batch_idx: Optional[torch.Tensor] = None,
    cache_leftpad: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k_new: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    rotary_seqlens: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    attention_chunk=0,
    softcap=0.0, # 0.0 means deactivated
    rotary_interleaved=True,
    scheduler_metadata=None,
    num_splits=0,    # Can be tuned for speed
    pack_gqa=None,   # Can be tuned for speed
    sm_margin=0,     # Can be tuned if some SMs are used for communication
    return_softmax_lse=False,
):
    """
    If k and v are not None, k_cache and v_cache will be updated *inplace* with the new values from
    k and v. This is useful for incremental decoding: you can pass in the cached keys/values from
    the previous step, and update them with the new keys/values from the current step, and do
    attention with the updated cache, all in 1 kernel.

    If you pass in k / v, you must make sure that the cache is large enough to hold the new values.
    For example, the KV cache could be pre-allocated with the max sequence length, and you can use
    cache_seqlens to keep track of the current sequence lengths of each sequence in the batch.

    Also apply rotary embedding if rotary_cos and rotary_sin are passed in. The key @k will be
    rotated by rotary_cos and rotary_sin at indices cache_seqlens, cache_seqlens + 1, etc.
    If causal or local (i.e., window_size != (-1, -1)), the query @q will be rotated by rotary_cos
    and rotary_sin at indices cache_seqlens, cache_seqlens + 1, etc.
    If not causal and not local, the query @q will be rotated by rotary_cos and rotary_sin at
    indices cache_seqlens only (i.e. we consider all tokens in @q to be at position cache_seqlens).

    See tests/test_flash_attn.py::test_flash_attn_kvcache for examples of how to use this function.

    Supports multi-query and grouped-query attention (MQA/GQA) by passing in KV with fewer heads
    than Q. Note that the number of heads in Q must be divisible by the number of heads in KV.
    For example, if Q has 6 heads and K, V have 2 heads, head 0, 1, 2 of Q will attention to head
    0 of K, V, and head 3, 4, 5 of Q will attention to head 1 of K, V.

    If causal=True, the causal mask is aligned to the bottom right corner of the attention matrix.
    For example, if seqlen_q = 2 and seqlen_k = 5, the causal mask (1 = keep, 0 = masked out) is:
        1 1 1 1 0
        1 1 1 1 1
    If seqlen_q = 5 and seqlen_k = 2, the causal mask is:
        0 0
        0 0
        0 0
        1 0
        1 1
    If the row of the mask is all zero, the output will be zero.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between
    [i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]] inclusive.

    Note: Does not support backward pass.

    Arguments:
        q: (batch_size, seqlen, nheads, headdim)
        k_cache: (batch_size_cache, seqlen_cache, nheads_k, headdim) if there's no page_table,
            or (num_blocks, page_block_size, nheads_k, headdim) if there's a page_table (i.e. paged KV cache)
            page_block_size can be arbitrary (e.g, 1, 2, 3, 64, etc.).
        v_cache: (batch_size_cache, seqlen_cache, nheads_k, headdim_v) if there's no page_table,
            or (num_blocks, page_block_size, nheads_k, headdim_v) if there's a page_table (i.e. paged KV cache)
        k [optional]: (batch_size, seqlen_new, nheads_k, headdim). If not None, we concatenate
            k with k_cache, starting at the indices specified by cache_seqlens.
        v [optional]: (batch_size, seqlen_new, nheads_k, headdim_v). Similar to k.
        qv [optional]: (batch_size, seqlen, nheads, headdim_v)
        rotary_cos [optional]: (seqlen_ro, rotary_dim / 2). If not None, we apply rotary embedding
            to k and q. Only applicable if k and v are passed in. rotary_dim must be divisible by 16.
        rotary_sin [optional]: (seqlen_ro, rotary_dim / 2). Similar to rotary_cos.
        cache_seqlens: int, or (batch_size,), dtype torch.int32. The sequence lengths of the
            KV cache.
        cache_batch_idx: (batch_size,), dtype torch.int32. The indices used to index into the KV cache.
            If None, we assume that the batch indices are [0, 1, 2, ..., batch_size - 1].
            If the indices are not distinct, and k and v are provided, the values updated in the cache
                 might come from any of the duplicate indices.
        cache_leftpad: (batch_size,), dtype torch.int32. The index that the KV cache starts. If None, assume 0.
        page_table [optional]: (batch_size, max_num_blocks_per_seq), dtype torch.int32.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        softcap: float. Anything > 0 activates softcapping attention.
        rotary_interleaved: bool. Only applicable if rotary_cos and rotary_sin are passed in.
            If True, rotary embedding will combine dimensions 0 & 1, 2 & 3, etc. If False,
            rotary embedding will combine dimensions 0 & rotary_dim / 2, 1 & rotary_dim / 2 + 1
            (i.e. GPT-NeoX style).
        num_splits: int. If > 1, split the key/value into this many chunks along the sequence.
           If num_splits == 1, we don't split the key/value. If num_splits == 0, we use a heuristic
           to automatically determine the number of splits.
           Don't change this unless you know what you are doing.
        return_softmax_lse: bool. Whether to return the logsumexp of the attention scores.

    Return:
        out: (batch_size, seqlen, nheads, headdim).
        softmax_lse [optional, if return_softmax_lse=True]: (batch_size, nheads, seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
    """
    assert k_cache.stride(-1) == 1, "k_cache must have contiguous last dimension"
    assert v_cache.stride(-1) == 1, "v_cache must have contiguous last dimension"
    if softmax_scale is None:
        softmax_scale = (q.shape[-1] + (qv.shape[-1] if qv is not None else 0)) ** (-0.5)
    if cache_seqlens is not None and isinstance(cache_seqlens, int):
        cache_seqlens = torch.full(
            (q.shape[0],), cache_seqlens, dtype=torch.int32, device=k_cache.device
        )
        cache_seqlens = maybe_contiguous(cache_seqlens)
    out, softmax_lse, *rest = _flash_attn_forward(
        q,
        k_cache,
        v_cache,
        k,
        v,
        qv,
        None,  # out
        cu_seqlens_q,
        None,  # cu_seqlens_k
        cu_seqlens_k_new,
        None,  # seqused_q
        cache_seqlens,
        max_seqlen_q,
        None,  # max_seqlen_k
        page_table,
        cache_batch_idx,
        cache_leftpad,
        rotary_cos,
        rotary_sin,
        rotary_seqlens,
        q_descale, k_descale, v_descale,
        softmax_scale,
        causal=causal,
        window_size_left=window_size[0],
        window_size_right=window_size[1],
        attention_chunk=attention_chunk,
        softcap=softcap,
        rotary_interleaved=rotary_interleaved,
        scheduler_metadata=scheduler_metadata,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        sm_margin=sm_margin,
    )
    # return (out, softmax_lse) if return_softmax_lse else out
    return (out, softmax_lse, *rest) if return_softmax_lse else out


def get_scheduler_metadata(
    batch_size, max_seqlen_q, max_seqlen_k, num_heads_q, num_heads_kv, headdim,
    cache_seqlens: torch.Tensor,
    qkv_dtype=torch.bfloat16,
    headdim_v=None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k_new: Optional[torch.Tensor] = None,
    cache_leftpad: Optional[torch.Tensor] = None,
    page_size: Optional[int] = None,
    max_seqlen_k_new=0,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    attention_chunk=0,
    has_softcap=False,
    num_splits=0,    # Can be tuned for speed
    pack_gqa=None,   # Can be tuned for speed
    sm_margin=0,     # Can be tuned if some SMs are used for communication
):
    cache_seqlens = maybe_contiguous(cache_seqlens)
    if headdim_v is None:
        headdim_v = headdim
    scheduler_metadata = flash_attn_3_gpu.get_scheduler_metadata(
        batch_size, max_seqlen_q, max_seqlen_k, num_heads_q, num_heads_kv, headdim, headdim_v,
        qkv_dtype,
        cache_seqlens,
        cu_seqlens_q,
        None,  # cu_seqlens_k
        cu_seqlens_k_new,
        None,  # seqused_q
        cache_leftpad,
        page_size,
        max_seqlen_k_new,
        causal,
        window_size[0], window_size[1],
        attention_chunk,
        has_softcap,
        num_splits,
        pack_gqa,
        sm_margin,
    )
    return scheduler_metadata


# =============================================================================
# Tree Attention: host-side precomputation + flash_attn_tree_func
# =============================================================================


def validate_tree_topology(
    cu_node_lens: torch.Tensor,  # [N+1], int32
    node_parent: torch.Tensor,   # [N], int32
) -> None:
    """Cheap host-side sanity checks for the tree-attention contract.

    What a *legal* input is:
      - cu_node_lens.shape == [N+1], monotonically non-decreasing, cu[0] == 0
      - node_parent.shape == [N], entries in {-1} ∪ [0, N)
      - parent chain from any node terminates at -1 (no cycles, no self-loops)
      - node ID ordering is NOT constrained — callers may pack nodes in any
        order that respects their sid-contiguity / trie layout (the kernel
        tolerates interleaved sibling subtrees; see compute_n_block_nomask_range)

    Fails fast with a clear error. Runs in O(N), called once per
    precompute_tree_metadata / on-the-fly fallback; negligible vs the kernel.
    """
    if cu_node_lens.dim() != 1:
        raise ValueError(f"cu_node_lens must be 1-D, got shape {tuple(cu_node_lens.shape)}")
    if node_parent.dim() != 1:
        raise ValueError(f"node_parent must be 1-D, got shape {tuple(node_parent.shape)}")
    N = node_parent.shape[0]
    if cu_node_lens.shape[0] != N + 1:
        raise ValueError(
            f"cu_node_lens length {cu_node_lens.shape[0]} must equal node_parent length {N} + 1"
        )
    if N == 0:
        return  # empty forest is vacuously valid

    cu = cu_node_lens.detach().cpu().tolist()
    par = node_parent.detach().cpu().tolist()

    if cu[0] != 0:
        raise ValueError(f"cu_node_lens[0] must be 0, got {cu[0]}")
    for i in range(N):
        if cu[i + 1] < cu[i]:
            raise ValueError(
                f"cu_node_lens must be non-decreasing: cu[{i+1}]={cu[i+1]} < cu[{i}]={cu[i]}"
            )

    has_root = False
    for i, p in enumerate(par):
        if p == -1:
            has_root = True
        elif not (0 <= p < N):
            raise ValueError(
                f"node_parent[{i}]={p} out of range; must be -1 or in [0, {N})"
            )
        elif p == i:
            raise ValueError(f"node_parent[{i}]={p} is a self-loop")
    if not has_root:
        raise ValueError("node_parent has no root (no entry == -1); forest must have ≥1 root")

    # Cycle detection: parent chain from any node must terminate at -1 within N steps.
    for i in range(N):
        cur = i
        for _ in range(N + 1):
            if cur == -1:
                break
            cur = par[cur]
        else:
            raise ValueError(
                f"node_parent has a cycle reachable from node {i} "
                f"(chain did not reach -1 in {N} steps)"
            )


def compute_node_attn_ranges(
    cu_node_lens: torch.Tensor,  # [N+1], int32
    node_parent: torch.Tensor,   # [N], int32
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Precompute per-node visible token ranges from TreeTopology.

    Returns:
        node_ranges: [N, max_depth, 2], int32 — merged visible intervals per node
        node_num_ranges: [N], int32 — number of valid intervals per node
        max_depth: int — maximum number of intervals across all nodes
    """
    N = len(node_parent)
    cu = cu_node_lens.cpu().tolist()
    par = node_parent.cpu().tolist()

    max_depth = 0
    ancestors_list = []
    for n in range(N):
        intervals = []
        cur = n
        while cur != -1:
            s, e = cu[cur], cu[cur + 1]
            intervals.append((s, e))
            cur = par[cur]
        intervals.sort()
        # Merge adjacent/overlapping intervals
        merged = [intervals[0]]
        for s, e in intervals[1:]:
            if s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        ancestors_list.append(merged)
        max_depth = max(max_depth, len(merged))

    node_ranges = torch.zeros(N, max_depth, 2, dtype=torch.int32)
    node_num_ranges = torch.zeros(N, dtype=torch.int32)
    for n, merged in enumerate(ancestors_list):
        node_num_ranges[n] = len(merged)
        for r, (s, e) in enumerate(merged):
            node_ranges[n, r, 0] = s
            node_ranges[n, r, 1] = e

    return node_ranges, node_num_ranges, max_depth


def compute_token_to_node(
    cu_node_lens: torch.Tensor,  # [N+1], int32
) -> torch.Tensor:
    """Expand cu_node_lens into a per-token node mapping.

    Returns:
        token_to_node: [S], int32
    """
    cu = cu_node_lens.cpu().tolist()
    N = len(cu) - 1
    S = cu[-1]
    token_to_node = torch.empty(S, dtype=torch.int32)
    for n in range(N):
        token_to_node[cu[n]:cu[n + 1]] = n
    return token_to_node


def compute_logical_kblock_runs(
    node_ranges: torch.Tensor,      # [N, max_depth, 2], int32
    node_num_ranges: torch.Tensor,  # [N], int32
    kBlockN: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Compute per-node logical K-block runs for kernel-side gather.

    For each node N, the visible K positions are node_ranges[N] — a sorted list
    of disjoint [start, end) intervals. We tile these into logical K-blocks of
    kBlockN positions each. Each logical K-block is described by 1+ contiguous
    "runs" (forest_offset, count), where runs come from different node_ranges
    intervals that contribute to the same logical K-block.

    Returns:
        k_block_runs:     [N, max_k_blocks, max_runs_per_kb, 2], int32
                          last dim = (forest_row_offset, num_rows)
        k_block_num_runs: [N, max_k_blocks], int32
        node_num_k_blocks:[N], int32  — number of logical K-blocks per node
        max_k_blocks:     int — max across all nodes
    """
    N = len(node_num_ranges)
    nr = node_ranges.cpu()
    nnr = node_num_ranges.cpu()

    all_node_runs = []  # list of list of list of (offset, count) per node per k_block
    max_k_blocks = 0

    for n in range(N):
        num_ranges = nnr[n].item()
        # Collect all visible positions as ordered runs
        ranges = [(nr[n, r, 0].item(), nr[n, r, 1].item()) for r in range(num_ranges)]
        total_visible = sum(e - s for s, e in ranges)
        num_kb = (total_visible + kBlockN - 1) // kBlockN

        # Tile visible positions into logical K-blocks of kBlockN
        kb_runs = []  # per logical k_block: list of (forest_offset, count)
        pos_in_kb = 0  # how many positions filled in current logical k_block
        current_kb_runs = []
        range_idx = 0
        range_offset = 0  # offset within current range

        while range_idx < num_ranges:
            r_start, r_end = ranges[range_idx]
            r_remaining = (r_end - r_start) - range_offset
            space_in_kb = kBlockN - pos_in_kb

            take = min(r_remaining, space_in_kb)
            current_kb_runs.append((r_start + range_offset, take))
            pos_in_kb += take
            range_offset += take

            if range_offset >= (r_end - r_start):
                range_idx += 1
                range_offset = 0

            if pos_in_kb >= kBlockN:
                kb_runs.append(current_kb_runs)
                current_kb_runs = []
                pos_in_kb = 0

        if current_kb_runs:
            kb_runs.append(current_kb_runs)

        all_node_runs.append(kb_runs)
        max_k_blocks = max(max_k_blocks, len(kb_runs))

    # Find max runs per k_block across all nodes and k_blocks
    max_runs_per_kb = 1
    for node_runs in all_node_runs:
        for kb in node_runs:
            max_runs_per_kb = max(max_runs_per_kb, len(kb))

    # Pack into tensors
    k_block_runs = torch.zeros(N, max_k_blocks, max_runs_per_kb, 2, dtype=torch.int32)
    k_block_num_runs = torch.zeros(N, max_k_blocks, dtype=torch.int32)
    node_num_k_blocks = torch.zeros(N, dtype=torch.int32)

    for n, node_runs in enumerate(all_node_runs):
        node_num_k_blocks[n] = len(node_runs)
        for kb_idx, runs in enumerate(node_runs):
            k_block_num_runs[n, kb_idx] = len(runs)
            for r_idx, (offset, count) in enumerate(runs):
                k_block_runs[n, kb_idx, r_idx, 0] = offset
                k_block_runs[n, kb_idx, r_idx, 1] = count

    return k_block_runs, k_block_num_runs, node_num_k_blocks, max_k_blocks


def get_tile_size_fwd_sm90(headdim, headdim_v=None, is_causal=False, is_local=False,
                           paged_kv_non_TMA=False):
    """Replicate tile_size_fwd_sm90 from tile_size.h for 16-bit types (element_size=2).

    Returns (kBlockM, kBlockN).
    """
    if headdim_v is None:
        headdim_v = headdim
    if headdim <= 64:
        if headdim_v == 512:
            return (64, 64)
        elif headdim_v == 256:
            return (128, 96)
        else:
            use_blockN_128 = is_causal or is_local or paged_kv_non_TMA
            return (192, 128 if use_blockN_128 else 192)
    elif headdim <= 96:
        return (192, 128 if (is_local or paged_kv_non_TMA) else 144)
    elif headdim <= 128:
        use_blockN_128 = is_causal or is_local or paged_kv_non_TMA
        return (128, 128 if use_blockN_128 else 176)
    elif headdim <= 192:
        kBlockN = 96 if (paged_kv_non_TMA or is_local) else (128 if headdim_v <= 128 else 112)
        return (128, kBlockN)
    else:
        return (128, 64 if is_local else 80)


def compute_block_mask(
    cu_node_lens: torch.Tensor,    # [N+1], int32
    node_parent: torch.Tensor,     # [N], int32
    node_ranges: torch.Tensor,     # [N, max_depth, 2], int32
    node_num_ranges: torch.Tensor, # [N], int32
    token_to_node: torch.Tensor,   # [S], int32
    kBlockM: int = 128,
    kBlockN: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute block-level mask and per-Q-block K-block ranges.

    Vectorized implementation: O(N * max_depth * num_k_blocks) tensor ops
    instead of O(num_q_blocks * num_k_blocks) Python loops.

    Returns:
        block_mask: [num_q_blocks, num_k_blocks], uint8
            0=skip, 1=element mask, 2=fully visible, 3=causal-only
        q_block_n_range: [num_q_blocks, 2], int32
            [min, max) K-block range per Q-block
    """
    S = cu_node_lens[-1].item()
    N = len(node_num_ranges)
    num_q_blocks = (S + kBlockM - 1) // kBlockM
    num_k_blocks = (S + kBlockN - 1) // kBlockN

    nr = node_ranges.cpu()       # [N, max_depth, 2]
    nnr = node_num_ranges.cpu()  # [N]
    t2n = token_to_node.cpu()    # [S]
    max_depth = nr.shape[1]

    # --- Step 1: Vectorized node_vis_count[N, num_k_blocks] ---
    # For each (node, range, k_block), compute overlap length.
    range_starts = nr[:, :, 0].unsqueeze(2)   # [N, max_depth, 1]
    range_ends = nr[:, :, 1].unsqueeze(2)     # [N, max_depth, 1]

    kb_starts = (torch.arange(num_k_blocks) * kBlockN).unsqueeze(0).unsqueeze(0)  # [1, 1, K]
    kb_ends = torch.minimum(kb_starts + kBlockN, torch.tensor(S))                 # [1, 1, K]

    overlap_lo = torch.maximum(range_starts, kb_starts)   # [N, max_depth, K]
    overlap_hi = torch.minimum(range_ends, kb_ends)        # [N, max_depth, K]
    overlap = (overlap_hi - overlap_lo).clamp(min=0)       # [N, max_depth, K]

    # Mask out invalid ranges (index >= node_num_ranges)
    range_valid = torch.arange(max_depth).unsqueeze(0) < nnr.unsqueeze(1)  # [N, max_depth]
    overlap = overlap * range_valid.unsqueeze(2)  # [N, max_depth, K]

    node_vis_count = overlap.sum(dim=1)  # [N, K]

    # --- Step 2: Per-node boolean masks ---
    kb_sizes = kb_ends.squeeze(0).squeeze(0) - kb_starts.squeeze(0).squeeze(0)  # [K]
    node_sees_full = (node_vis_count == kb_sizes.unsqueeze(0))  # [N, K]
    node_sees_any = (node_vis_count > 0)                        # [N, K]

    # --- Step 3: Per-Q-block node aggregation ---
    # Determine first and last node in each Q-block
    qb_first_pos = torch.arange(num_q_blocks) * kBlockM                                # [Q]
    qb_last_pos = torch.minimum(qb_first_pos + kBlockM - 1, torch.tensor(S - 1))       # [Q]
    qb_first_nid = t2n[qb_first_pos]  # [Q]
    qb_last_nid = t2n[qb_last_pos]    # [Q]

    # Start with first node's values
    any_vis = node_sees_any[qb_first_nid].clone()    # [Q, K]
    all_full = node_sees_full[qb_first_nid].clone()  # [Q, K]

    # Handle boundary Q-blocks (spanning multiple nodes)
    # Only iterate over Q-blocks at node boundaries — at most N such blocks
    boundary_mask = qb_first_nid != qb_last_nid
    boundary_qbs = boundary_mask.nonzero(as_tuple=True)[0]
    for qb_idx in boundary_qbs.tolist():
        first_nid = qb_first_nid[qb_idx].item()
        last_nid = qb_last_nid[qb_idx].item()
        # Aggregate all nodes from first_nid+1 to last_nid
        for nid in range(first_nid + 1, last_nid + 1):
            any_vis[qb_idx] |= node_sees_any[nid]
            all_full[qb_idx] &= node_sees_full[nid]

    # --- Step 4: Classify block_mask ---
    qb_starts = qb_first_pos                                                    # [Q]
    qb_ends = torch.minimum(qb_first_pos + kBlockM, torch.tensor(S))            # [Q]
    kb_starts_1d = torch.arange(num_k_blocks) * kBlockN                         # [K]
    kb_ends_1d = torch.minimum(kb_starts_1d + kBlockN, torch.tensor(S))         # [K]

    # Causal: K-block starts at or after Q-block end → invisible
    causal_invis = kb_starts_1d.unsqueeze(0) >= qb_ends.unsqueeze(1)            # [Q, K]
    # Causal clear: K-block ends before or at first Q position → no causal boundary
    causal_clear = kb_ends_1d.unsqueeze(0) <= (qb_starts + 1).unsqueeze(1)      # [Q, K]

    visible = any_vis & ~causal_invis  # [Q, K]

    block_mask = torch.zeros(num_q_blocks, num_k_blocks, dtype=torch.uint8)
    # bm=2: fully visible, no causal boundary
    block_mask[visible & all_full & causal_clear] = 2
    # bm=3: fully visible to all nodes, but has causal boundary
    block_mask[visible & all_full & ~causal_clear] = 3
    # bm=1: partially visible (element-level mask needed)
    block_mask[visible & ~all_full] = 1

    # --- Step 5: Compute q_block_n_range (vectorized) ---
    nonzero = block_mask > 0  # [Q, K]
    has_any = nonzero.any(dim=1)  # [Q]
    # For rows with no visible blocks, argmax returns 0 — mask with has_any
    k_indices = torch.arange(num_k_blocks).unsqueeze(0)  # [1, K]
    # Replace invisible positions with large/small sentinel for min/max
    big = num_k_blocks
    first_k = torch.where(nonzero, k_indices, big).min(dim=1).values   # [Q]
    last_k = torch.where(nonzero, k_indices, -1).max(dim=1).values     # [Q]
    q_block_n_range = torch.zeros(num_q_blocks, 2, dtype=torch.int32)
    q_block_n_range[has_any, 0] = first_k[has_any].to(torch.int32)
    q_block_n_range[has_any, 1] = (last_k[has_any] + 1).to(torch.int32)

    return block_mask, q_block_n_range


def precompute_tree_metadata(
    cu_node_lens: torch.Tensor,         # [N+1], int32
    node_parent: torch.Tensor,          # [N], int32
    headdim: int,
    headdim_v: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> dict:
    """Precompute tree attention metadata (block_mask, ranges, etc.).

    Call this once when the tree topology is known, then pass the result
    to flash_attn_tree_func via tree_metadata= to skip recomputation.

    Args:
        cu_node_lens: Cumulative node token lengths [N+1], int32
        node_parent: Parent node IDs [N], int32 (root = -1)
        headdim: Head dimension
        headdim_v: Value head dimension (default: same as headdim)
        device: Target device (default: cuda)

    Returns:
        Dictionary with precomputed metadata tensors on the target device.
    """
    if headdim_v is None:
        headdim_v = headdim
    if device is None:
        device = torch.device("cuda")

    validate_tree_topology(cu_node_lens, node_parent)

    kBlockM, kBlockN = get_tile_size_fwd_sm90(
        headdim, headdim_v, is_causal=True, is_local=False
    )

    node_ranges, node_num_ranges, max_depth = compute_node_attn_ranges(
        cu_node_lens, node_parent
    )
    token_to_node = compute_token_to_node(cu_node_lens)
    block_mask_tensor, q_block_n_range = compute_block_mask(
        cu_node_lens, node_parent, node_ranges, node_num_ranges, token_to_node,
        kBlockM=kBlockM, kBlockN=kBlockN,
    )

    N = len(node_parent)
    S = cu_node_lens[-1].item()

    result = {
        "node_ranges": node_ranges.to(device),
        "node_num_ranges": node_num_ranges.to(device),
        "token_to_node": token_to_node.to(device),
        "block_mask": block_mask_tensor.to(device),
        "q_block_n_range": q_block_n_range.to(device),
        "max_depth": max_depth,
        "num_nodes": N,
    }

    # Precompute forward paged-gather metadata: page_table, cu_seqlens,
    # gather_idx for scratch pages, and pre-allocate K/V buffers.
    # This is reused across all attention layers for the same tree topology.
    cu = cu_node_lens.cpu().tolist()
    par = node_parent.cpu().tolist()

    # Compute per-node visible ranges (reuse already-computed node_ranges)
    nr_cpu = node_ranges.cpu()
    nnr_cpu = node_num_ranges.cpu()
    all_ranges_list = []
    for n in range(N):
        nnr = nnr_cpu[n].item()
        all_ranges_list.append([(nr_cpu[n, r, 0].item(), nr_cpu[n, r, 1].item())
                                for r in range(nnr)])

    # Build page_size=1 page_table: per-node, per visible K position → forest row index
    cu_q_list = [0]
    cu_k_list = [0]
    page_table_rows = []
    max_visible_k = 0
    for n in range(N):
        node_q_len = cu[n + 1] - cu[n]
        if node_q_len == 0:
            cu_q_list.append(cu_q_list[-1])
            cu_k_list.append(cu_k_list[-1])
            page_table_rows.append(torch.empty(0, dtype=torch.int32))
            continue
        idx_parts = []
        total_k = 0
        for (s, e) in all_ranges_list[n]:
            idx_parts.append(torch.arange(s, e, dtype=torch.int32))
            total_k += (e - s)
        page_table_rows.append(torch.cat(idx_parts) if idx_parts else torch.empty(0, dtype=torch.int32))
        max_visible_k = max(max_visible_k, total_k)
        cu_q_list.append(cu_q_list[-1] + node_q_len)
        cu_k_list.append(cu_k_list[-1] + total_k)

    page_table_fwd = torch.zeros(N, max_visible_k, dtype=torch.int32, device=device)
    for n in range(N):
        pt = page_table_rows[n]
        if len(pt) > 0:
            page_table_fwd[n, :len(pt)] = pt.to(device)

    result["fwd_page_table"] = page_table_fwd
    result["fwd_cu_seqlens_q"] = torch.tensor(cu_q_list, dtype=torch.int32, device=device)
    result["fwd_cu_seqlens_k"] = torch.tensor(cu_k_list, dtype=torch.int32, device=device)
    result["fwd_max_seqlen_q"] = max(cu_q_list[i + 1] - cu_q_list[i] for i in range(N))
    result["fwd_max_seqlen_k"] = max(cu_k_list[i + 1] - cu_k_list[i] for i in range(N))

    # Also precompute backward metadata (different tile sizes)
    kBlockM_bwd, kBlockN_bwd = get_tile_size_bwd_sm90(headdim, headdim_v)
    block_mask_bwd, _ = compute_block_mask(
        cu_node_lens, node_parent, node_ranges, node_num_ranges, token_to_node,
        kBlockM=kBlockM_bwd, kBlockN=kBlockN_bwd,
    )
    S = cu_node_lens[-1].item()
    num_q_blocks_bwd = (S + kBlockM_bwd - 1) // kBlockM_bwd
    num_k_blocks_bwd = (S + kBlockN_bwd - 1) // kBlockN_bwd
    n_block_m_range = compute_n_block_m_range(block_mask_bwd, num_q_blocks_bwd, num_k_blocks_bwd)
    # Per-n_block *strictly contiguous* no-mask (bm==2) range for backward's Phase 2.
    # Phase 2 hard-codes current_bm=2 and skips block_mask lookup, so the range must
    # contain ONLY bm==2 blocks. Pick the longest contiguous bm==2 run per n_block;
    # bm==2 blocks outside that run fall back to Phase 1/3 (correct but with the per-
    # iteration block_mask load). Packed after n_block_m_range as [num_n_blocks, 4].
    n_block_nomask_range = compute_n_block_nomask_range(
        block_mask_bwd, n_block_m_range, num_k_blocks_bwd
    )
    # Pack [m_range (N,2), nomask_range (N,2)] along dim=0 → (2N, 2).
    # C++ offsets pointer by N*2 ints to access the nomask_range half.
    n_block_m_range_packed = torch.cat([n_block_m_range, n_block_nomask_range], dim=0).contiguous()
    result["block_mask_bwd"] = block_mask_bwd.to(device)
    result["n_block_m_range"] = n_block_m_range_packed.to(device)

    return result


def flash_attn_tree_func(
    q: torch.Tensor,                    # [1, S, H, D]
    k: torch.Tensor,                    # [1, S, H_kv, D]
    v: torch.Tensor,                    # [1, S, H_kv, D_v]
    cu_node_lens: torch.Tensor,         # [N+1], int32
    node_parent: torch.Tensor,          # [N], int32
    softmax_scale: Optional[float] = None,
    softcap: float = 0.0,
    out: Optional[torch.Tensor] = None,
    tree_metadata: Optional[dict] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tree attention forward using Flash Attention v3 kernel.

    Analogous to flash_attn_varlen_func, but uses TreeTopology (cu_node_lens +
    node_parent) to define a tree-structured causal mask instead of
    block-diagonal causal mask.

    Implementation: for each node N, gathers the visible K/V positions (from
    node_ranges[N]) into a contiguous logical sequence and calls
    flash_attn_varlen_func(causal=True). This ensures the fp32 PV accumulation
    order matches varlen exactly, giving bitwise-identical output.

    Args:
        q: Query tensor, shape [1, S, H, D]
        k: Key tensor, shape [1, S, H_kv, D]
        v: Value tensor, shape [1, S, H_kv, D_v]
        cu_node_lens: Cumulative node token lengths [N+1], int32
        node_parent: Parent node IDs [N], int32 (root = -1)
        softmax_scale: Scaling factor (default: 1/sqrt(D))
        softcap: Softcap value (default: 0.0, disabled)
        out: Optional pre-allocated output tensor
        tree_metadata: Optional precomputed metadata from precompute_tree_metadata().
            When provided, uses cached node_ranges to skip recomputation.

    Returns:
        out: [1, S, H, D_v]
        lse: [1, H, S]
    """
    q, k = maybe_contiguous(q), maybe_contiguous(k)
    v = v.contiguous() if v.stride(-1) != 1 and v.stride(-3) != 1 else v

    B, S, H, D = q.shape
    H_kv = k.shape[2]
    D_v = v.shape[3]
    assert B == 1, "Tree attention requires batch_size=1"

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(D)

    device = q.device
    cu = cu_node_lens.cpu().tolist()
    par = node_parent.cpu().tolist()
    N = len(par)

    # Compute per-node visible ranges (merged ancestor intervals).
    # Reuse from tree_metadata if available; otherwise compute on the fly.
    if tree_metadata is not None and "node_ranges" in tree_metadata:
        nr_tensor = tree_metadata["node_ranges"].cpu()  # [N, max_depth, 2]
        nnr_tensor = tree_metadata["node_num_ranges"].cpu()  # [N]
        all_ranges = []
        for n in range(N):
            nnr = nnr_tensor[n].item()
            ranges = [(nr_tensor[n, r, 0].item(), nr_tensor[n, r, 1].item())
                      for r in range(nnr)]
            all_ranges.append(ranges)
    else:
        validate_tree_topology(cu_node_lens, node_parent)
        all_ranges = []
        for n in range(N):
            intervals = []
            cur = n
            while cur != -1:
                s, e = cu[cur], cu[cur + 1]
                intervals.append((s, e))
                cur = par[cur]
            intervals.sort()
            merged = [intervals[0]]
            for s, e in intervals[1:]:
                if s <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], e))
                else:
                    merged.append((s, e))
            all_ranges.append(merged)

    # Strategy: varlen + paged KV with page_size=1 (cp.async per-row addressing).
    #
    # Each node N becomes a varlen "batch element" with:
    #   - Q = node's own rows from the forest
    #   - K/V accessed via page_table[N][pos] = forest_row (page_size=1)
    #
    # The kernel's PagedKVManager uses cp.async per-row loads to fetch K/V from
    # the mapped forest positions. Zero prefix K/V replication.
    #
    # varlen(causal=True) with seqlen_k > seqlen_q uses right-aligned causal:
    #   query i sees K[0 .. seqlen_k - seqlen_q + i]
    # which matches tree semantics.
    #
    # When tree_metadata is provided (from precompute_tree_metadata), reuses
    # precomputed page_table and cu_seqlens across all attention layers.

    if tree_metadata is not None and "fwd_page_table" in tree_metadata:
        page_table_tensor = tree_metadata["fwd_page_table"]
        cu_q = tree_metadata["fwd_cu_seqlens_q"]
        cu_k = tree_metadata["fwd_cu_seqlens_k"]
        max_q = tree_metadata["fwd_max_seqlen_q"]
        max_k = tree_metadata["fwd_max_seqlen_k"]
    else:
        # Compute on the fly (single-use, no precompute_tree_metadata)
        cu_q_list = [0]
        cu_k_list = [0]
        page_table_rows = []
        max_visible_k = 0
        for n in range(N):
            node_q_len = cu[n + 1] - cu[n]
            if node_q_len == 0:
                cu_q_list.append(cu_q_list[-1])
                cu_k_list.append(cu_k_list[-1])
                page_table_rows.append(torch.empty(0, dtype=torch.int32))
                continue
            idx_parts = []
            total_k = 0
            for (s, e) in all_ranges[n]:
                idx_parts.append(torch.arange(s, e, dtype=torch.int32))
                total_k += (e - s)
            page_table_rows.append(torch.cat(idx_parts) if idx_parts else torch.empty(0, dtype=torch.int32))
            max_visible_k = max(max_visible_k, total_k)
            cu_q_list.append(cu_q_list[-1] + node_q_len)
            cu_k_list.append(cu_k_list[-1] + total_k)

        page_table_tensor = torch.zeros(N, max_visible_k, dtype=torch.int32, device=device)
        for n in range(N):
            pt = page_table_rows[n]
            if len(pt) > 0:
                page_table_tensor[n, :len(pt)] = pt.to(device)
        cu_q = torch.tensor(cu_q_list, dtype=torch.int32, device=device)
        cu_k = torch.tensor(cu_k_list, dtype=torch.int32, device=device)
        max_q = max(cu_q_list[i + 1] - cu_q_list[i] for i in range(N))
        max_k = max(cu_k_list[i + 1] - cu_k_list[i] for i in range(N))

    # K/V: reshape for paged access with page_size=1.
    # [1, S, H_kv, D] → [S, 1, H_kv, D] so page_size = K.size(1) = 1.
    k_paged = k.squeeze(0).unsqueeze(1).contiguous()
    v_paged = v.squeeze(0).unsqueeze(1).contiguous()

    q_packed = q.squeeze(0)  # [S, H, D] — nodes contiguous in forest

    out_flat, softmax_lse_flat, _, _ = _flash_attn_forward(
        q_packed,
        k_paged,           # [S, 1, H_kv, D]
        v_paged,           # [S, 1, H_kv, D_v]
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        page_table=page_table_tensor,
        softmax_scale=softmax_scale,
        causal=True,
        softcap=softcap,
    )

    # Scatter back to forest layout [1, S, H, D_v]
    # Q is packed per-node in forest order: [node0_Q, node1_Q, ..., nodeN_Q]
    # which is just q[0, 0:S] since nodes are contiguous in the forest.
    # So out_flat[i] corresponds to forest position i. No scatter needed!
    if out is not None:
        out_tensor = out
        out_tensor[0] = out_flat
    else:
        out_tensor = out_flat.unsqueeze(0)

    if softmax_lse_flat is not None:
        lse_tensor = softmax_lse_flat.unsqueeze(0) if softmax_lse_flat.dim() == 2 else softmax_lse_flat
    else:
        lse_tensor = torch.full((1, H, S), float('-inf'), device=device, dtype=torch.float32)

    return out_tensor, lse_tensor


def get_tile_size_bwd_sm90(headdim, headdim_v=None, is_causal=False, is_local=False, softcap=0.0):
    """Replicate backward tile sizes from flash_bwd_launch_template.h for SM90.

    Returns (kBlockM, kBlockN).
    """
    if headdim_v is None:
        headdim_v = headdim
    head_size_rounded = max(headdim, headdim_v)
    # round_up_headdim equivalent
    if head_size_rounded <= 32:
        head_size_rounded = 32
    elif head_size_rounded <= 64:
        head_size_rounded = 64
    elif head_size_rounded <= 96:
        head_size_rounded = 96
    elif head_size_rounded <= 128:
        head_size_rounded = 128
    elif head_size_rounded <= 192:
        head_size_rounded = 192
    else:
        head_size_rounded = 256

    if head_size_rounded <= 64:
        kBlockM = 96 if (is_causal and softcap > 0.0) else 128
    elif head_size_rounded <= 96:
        kBlockM = 64
    elif head_size_rounded <= 128:
        kBlockM = 64 if (is_causal or is_local or softcap > 0.0) else 80
    else:
        kBlockM = 64

    if head_size_rounded <= 128:
        kBlockN = 128
    elif head_size_rounded <= 192:
        kBlockN = 96
    else:
        kBlockN = 80

    return kBlockM, kBlockN


def compute_n_block_m_range(block_mask, num_q_blocks, num_k_blocks):
    """Compute per K-block Q-block range from block_mask.

    For each K-block, find the [min, max) range of Q-blocks that have
    non-zero block_mask entries.

    Args:
        block_mask: [num_q_blocks, num_k_blocks], uint8
        num_q_blocks: int
        num_k_blocks: int

    Returns:
        n_block_m_range: [num_k_blocks, 2], int32
    """
    n_block_m_range = torch.zeros(num_k_blocks, 2, dtype=torch.int32)
    for kb in range(num_k_blocks):
        m_min, m_max = num_q_blocks, 0
        for qb in range(num_q_blocks):
            if block_mask[qb, kb] > 0:
                m_min = min(m_min, qb)
                m_max = max(m_max, qb + 1)
        if m_min >= m_max:
            m_min, m_max = 0, 0
        n_block_m_range[kb, 0] = m_min
        n_block_m_range[kb, 1] = m_max
    return n_block_m_range


def compute_n_block_nomask_range(block_mask, n_block_m_range, num_k_blocks):
    """Longest *strictly contiguous* bm==2 run per K-block.

    The backward kernel's Phase-2 bulk loop hard-codes current_bm=2 and skips
    the block_mask lookup, so any non-bm==2 block inside this range is treated
    as unmasked — which silently leaks attention contributions from invisible
    K tokens (bm==1) or does wasted compute on skip blocks (bm==0). To stay
    correct, the range must contain ONLY bm==2.

    Non-contiguous bm==2 patterns (e.g. 2...2, 1...1, 2...2) arise when a
    sibling subtree is packed between two subtrees that both share visibility
    of a K-block. Remaining bm==2 blocks outside the chosen run fall back to
    Phase 1/3 which reads block_mask per iteration (correct, slightly slower).

    Args:
        block_mask: [num_q_blocks, num_k_blocks], uint8
        n_block_m_range: [num_k_blocks, 2], int32 — [m_min, m_max) per K-block
        num_k_blocks: int

    Returns:
        n_block_nomask_range: [num_k_blocks, 2], int32 — [start, end) of the
            longest contiguous bm==2 run within [m_min, m_max). If no bm==2
            block exists, returns [m_max, m_max) (empty range).
    """
    n_block_nomask_range = torch.empty_like(n_block_m_range)
    for n in range(num_k_blocks):
        m_min = int(n_block_m_range[n, 0].item())
        m_max = int(n_block_m_range[n, 1].item())
        best_start = m_max
        best_len = 0
        run_start = -1
        for m in range(m_min, m_max + 1):
            is_two = m < m_max and int(block_mask[m, n].item()) == 2
            if is_two:
                if run_start < 0:
                    run_start = m
            else:
                if run_start >= 0:
                    run_len = m - run_start
                    if run_len > best_len:
                        best_len = run_len
                        best_start = run_start
                    run_start = -1
        n_block_nomask_range[n, 0] = best_start
        n_block_nomask_range[n, 1] = best_start + best_len
        # Defensive: the kernel's Phase-2 correctness depends on this invariant.
        # Cheap (O(best_len) per K-block), and catches any future regression in
        # the loop above before it becomes a silent-huge-dq bug again.
        if best_len > 0:
            seg = block_mask[best_start : best_start + best_len, n]
            if bool((seg != 2).any().item()):
                raise AssertionError(
                    f"compute_n_block_nomask_range invariant violated at n_block={n}: "
                    f"selected run [{best_start},{best_start + best_len}) contains non-bm==2 entries"
                )
    return n_block_nomask_range


def flash_attn_tree_bwd_func(
    dout: torch.Tensor,                 # [1, S, H, D_v]
    q: torch.Tensor,                    # [1, S, H, D]
    k: torch.Tensor,                    # [1, S, H_kv, D]
    v: torch.Tensor,                    # [1, S, H_kv, D_v]
    out: torch.Tensor,                  # [1, S, H, D_v]
    softmax_lse: torch.Tensor,          # [1, H, S]
    cu_node_lens: torch.Tensor,         # [N+1], int32
    node_parent: torch.Tensor,          # [N], int32
    softmax_scale: Optional[float] = None,
    softcap: float = 0.0,
    deterministic: bool = False,
    tree_metadata: Optional[dict] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tree attention backward using Flash Attention v3 kernel.

    Args:
        dout: Gradient of output, shape [1, S, H, D_v]
        q, k, v: Original inputs from forward
        out: Forward output
        softmax_lse: Log-sum-exp from forward, shape [1, H, S]
        cu_node_lens: Cumulative node token lengths [N+1], int32
        node_parent: Parent node IDs [N], int32 (root = -1)
        softmax_scale: Scaling factor (default: 1/sqrt(D))
        softcap: Softcap value (default: 0.0)
        deterministic: Use deterministic backward (default: False)
        tree_metadata: Optional precomputed metadata from precompute_tree_metadata().

    Returns:
        dq: [1, S, H, D]
        dk: [1, S, H_kv, D]
        dv: [1, S, H_kv, D_v]
    """
    q, k = maybe_contiguous(q), maybe_contiguous(k)
    v = v.contiguous() if v.stride(-1) != 1 and v.stride(-3) != 1 else v
    dout = maybe_contiguous(dout)
    out = maybe_contiguous(out)

    headdim = q.shape[-1]
    headdim_v = v.shape[-1]

    if tree_metadata is not None:
        # Use precomputed metadata
        node_ranges_gpu = tree_metadata["node_ranges"]
        node_num_ranges_gpu = tree_metadata["node_num_ranges"]
        token_to_node_gpu = tree_metadata["token_to_node"]
        block_mask_gpu = tree_metadata["block_mask_bwd"]
        n_block_m_range_gpu = tree_metadata["n_block_m_range"]
        max_depth = tree_metadata["max_depth"]
        N = tree_metadata["num_nodes"]
    else:
        validate_tree_topology(cu_node_lens, node_parent)

        # Backward tile sizes (tree = non-causal, non-local)
        kBlockM, kBlockN = get_tile_size_bwd_sm90(headdim, headdim_v)

        # Precompute tree mask data (same as forward but also compute n_block_m_range)
        node_ranges, node_num_ranges, max_depth = compute_node_attn_ranges(
            cu_node_lens, node_parent
        )
        token_to_node = compute_token_to_node(cu_node_lens)

        # We need the forward block_mask (with fwd tile sizes) for correctness,
        # but the backward uses its own tile sizes. Recompute with bwd tile sizes.
        block_mask_tensor, _ = compute_block_mask(
            cu_node_lens, node_parent, node_ranges, node_num_ranges, token_to_node,
            kBlockM=kBlockM, kBlockN=kBlockN,
        )

        S = cu_node_lens[-1].item()
        num_q_blocks = (S + kBlockM - 1) // kBlockM
        num_k_blocks = (S + kBlockN - 1) // kBlockN
        n_block_m_range = compute_n_block_m_range(block_mask_tensor, num_q_blocks, num_k_blocks)
        n_block_nomask_range = compute_n_block_nomask_range(
            block_mask_tensor, n_block_m_range, num_k_blocks
        )
        n_block_m_range = torch.cat([n_block_m_range, n_block_nomask_range], dim=0).contiguous()

        N = len(node_parent)

        # Move to GPU
        device = q.device
        node_ranges_gpu = node_ranges.to(device)
        node_num_ranges_gpu = node_num_ranges.to(device)
        token_to_node_gpu = token_to_node.to(device)
        block_mask_gpu = block_mask_tensor.to(device)
        n_block_m_range_gpu = n_block_m_range.to(device)

    # Call C++ backward kernel
    dq, dk, dv = flash_attn_3_gpu.bwd_tree(
        dout, q, k, v, out, softmax_lse,
        node_ranges_gpu,
        node_num_ranges_gpu,
        token_to_node_gpu,
        block_mask_gpu,
        n_block_m_range_gpu,
        max_depth,
        N,
        None,  # dq
        None,  # dk
        None,  # dv
        softmax_scale,
        softcap,
        deterministic,
    )

    return dq, dk, dv
