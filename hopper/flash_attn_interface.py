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

    Vectorized: all checks run on the input device; the only host-side syncs
    are the per-check Python bool() probes, each O(1).
    """
    if cu_node_lens.dim() != 1:
        raise ValueError(f"cu_node_lens must be 1-D, got shape {tuple(cu_node_lens.shape)}")
    if node_parent.dim() != 1:
        raise ValueError(f"node_parent must be 1-D, got shape {tuple(node_parent.shape)}")
    N = int(node_parent.shape[0])
    if cu_node_lens.shape[0] != N + 1:
        raise ValueError(
            f"cu_node_lens length {cu_node_lens.shape[0]} must equal node_parent length {N} + 1"
        )
    if N == 0:
        return  # empty forest is vacuously valid

    device = node_parent.device
    par = node_parent.to(torch.int64)
    cu = cu_node_lens.to(torch.int64)

    # cu[0] must be 0
    cu0 = int(cu[0].item())
    if cu0 != 0:
        raise ValueError(f"cu_node_lens[0] must be 0, got {cu0}")

    # Non-decreasing cu_node_lens
    diff = cu[1:] - cu[:-1]  # [N]
    neg = diff < 0
    if bool(neg.any().item()):
        i = int(neg.to(torch.int64).argmax().item())
        raise ValueError(
            f"cu_node_lens must be non-decreasing: "
            f"cu[{i+1}]={int(cu[i+1].item())} < cu[{i}]={int(cu[i].item())}"
        )

    # Self-loop: par[i] == i
    arange = torch.arange(N, dtype=torch.int64, device=device)
    self_loop = par == arange
    if bool(self_loop.any().item()):
        i = int(self_loop.to(torch.int64).argmax().item())
        raise ValueError(f"node_parent[{i}]={int(par[i].item())} is a self-loop")

    # Parent range: in {-1} ∪ [0, N)
    oob = (par < -1) | (par >= N)
    if bool(oob.any().item()):
        i = int(oob.to(torch.int64).argmax().item())
        raise ValueError(
            f"node_parent[{i}]={int(par[i].item())} out of range; must be -1 or in [0, {N})"
        )

    # At least one root
    if not bool((par == -1).any().item()):
        raise ValueError("node_parent has no root (no entry == -1); forest must have ≥1 root")

    # Cycle detection: walk the parent chain in lockstep; after at most N steps every
    # node's chain must have reached -1. If any chain is still alive after N steps,
    # there is a cycle reachable from that node. Each step is one GPU op + one sync.
    current = par.clone()
    for _ in range(N):
        alive = current >= 0
        if not bool(alive.any().item()):
            return  # all chains terminated
        safe_cur = torch.where(alive, current, torch.zeros_like(current))
        current = torch.where(alive, par[safe_cur], torch.full_like(current, -1))

    stuck = (current >= 0)
    if bool(stuck.any().item()):
        i = int(stuck.to(torch.int64).argmax().item())
        raise ValueError(
            f"node_parent has a cycle reachable from node {i} "
            f"(chain did not reach -1 in {N} steps)"
        )


def compute_node_attn_ranges(
    cu_node_lens: torch.Tensor,  # [N+1], int32
    node_parent: torch.Tensor,   # [N], int32
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Precompute per-node visible token ranges from TreeTopology.

    Vectorized on the input device. Walks the parent chain level-by-level
    (max_tree_depth rounds, each one parallel op + one sync for early exit),
    then sorts ancestor intervals per node and merges adjacent ones via a
    short sequential scan across the (small) depth axis.

    Returns:
        node_ranges: [N, max_depth, 2], int32 — merged visible intervals per node
        node_num_ranges: [N], int32 — number of valid intervals per node
        max_depth: int — maximum number of intervals across all nodes
    """
    device = cu_node_lens.device
    N = int(node_parent.shape[0])
    if N == 0:
        return (
            torch.zeros(0, 1, 2, dtype=torch.int32, device=device),
            torch.zeros(0, dtype=torch.int32, device=device),
            0,
        )

    # Token positions (S ≤ 2^31) and node indices (N ≤ S) both fit in int32.
    # scatter_reduce_ *indices* require int64, but values and arithmetic can
    # stay int32, which halves every [N, D] and [N × max_groups] scratch
    # tensor vs the earlier int64-throughout version.
    par = node_parent if node_parent.dtype == torch.int32 else node_parent.to(torch.int32)
    cu_i32 = cu_node_lens if cu_node_lens.dtype == torch.int32 else cu_node_lens.to(torch.int32)

    # Level-by-level parent-chain walk. Column d holds the ancestor of each node
    # at depth d (self at d=0). When the chain has terminated for some node, the
    # value is -1. We stop as soon as all nodes are at -1.
    anc_cols: List[torch.Tensor] = [torch.arange(N, dtype=torch.int32, device=device)]
    current = anc_cols[0]
    neg1_i32 = torch.full((1,), -1, dtype=torch.int32, device=device)
    zero_i32 = torch.zeros(1, dtype=torch.int32, device=device)
    for _ in range(N):  # cap: tree depth ≤ N by construction
        alive = current >= 0
        if not bool(alive.any().item()):
            break
        # par requires int64 indexing in torch; cast only at gather time.
        safe_cur = torch.where(alive, current, zero_i32.expand_as(current))
        nxt = torch.where(alive, par[safe_cur.to(torch.int64)], neg1_i32.expand_as(current))
        anc_cols.append(nxt)
        current = nxt

    # Drop the trailing all-(-1) column if present.
    if (anc_cols[-1] == -1).all().item():
        anc_cols.pop()
    if not anc_cols:  # should never happen since col 0 is always valid
        anc_cols.append(torch.arange(N, dtype=torch.int32, device=device))
    anc_stack = torch.stack(anc_cols, dim=1)  # [N, D] int32
    del anc_cols, current
    D = int(anc_stack.shape[1])

    # Gather (start, end) for each ancestor; use INF sentinel for the -1 slots so
    # they sort to the end and can be masked out by a single `< INF` comparison.
    S_total = int(cu_i32[-1].item())
    # INF fits in int32 as long as S_total < 2^31 - 1 (true by contract).
    INF = S_total + 1
    invalid = anc_stack < 0
    safe_anc = torch.where(invalid, zero_i32.expand_as(anc_stack), anc_stack)
    safe_anc_i64 = safe_anc.to(torch.int64)
    starts = cu_i32[safe_anc_i64]        # [N, D] int32
    ends = cu_i32[safe_anc_i64 + 1]      # [N, D] int32
    del safe_anc, safe_anc_i64
    inf_tensor = torch.full((1,), INF, dtype=torch.int32, device=device)
    if invalid.any().item():
        starts = torch.where(invalid, inf_tensor.expand_as(starts), starts)
        ends = torch.where(invalid, inf_tensor.expand_as(ends), ends)

    sorted_starts, sort_idx = starts.sort(dim=1)                # [N, D] int32
    sorted_ends = torch.gather(ends, 1, sort_idx)               # [N, D] int32
    del starts, ends, sort_idx
    sorted_valid = sorted_starts < INF                          # [N, D] bool

    # Merge adjacent / overlapping intervals via a D-round sequential scan
    # (D is small: it equals the max tree depth, typically < 20).
    # new_group_flag[:, d] = 1 iff interval d starts a fresh group.
    new_group_flag = torch.zeros(N, D, dtype=torch.int32, device=device)
    new_group_flag[:, 0] = sorted_valid[:, 0].to(torch.int32)
    running_end = sorted_ends[:, 0].clone()                     # [N] int32
    for d in range(1, D):
        cur_s = sorted_starts[:, d]
        cur_e = sorted_ends[:, d]
        valid_d = sorted_valid[:, d]
        extend = valid_d & (cur_s <= running_end)
        new_group_flag[:, d] = (valid_d & ~extend).to(torch.int32)
        running_end = torch.where(
            extend,
            torch.maximum(running_end, cur_e),
            torch.where(valid_d, cur_e, running_end),
        )
    del running_end

    # Group id per position: cumsum(new_group_flag) - 1. Invalid positions keep a
    # safe-index-0 placeholder; we'll mask them out of the scatter reductions.
    # int32 cumsum stays int32 when dtype= is specified; default would upcast to int64.
    group_id = new_group_flag.cumsum(dim=1, dtype=torch.int32) - 1  # [N, D] int32
    del new_group_flag
    safe_group_id = torch.where(sorted_valid, group_id, zero_i32.expand_as(group_id))
    num_groups_per_row = torch.where(
        sorted_valid, group_id + 1, zero_i32.expand_as(group_id)
    ).amax(dim=1)  # [N] int32
    del group_id
    max_groups = max(int(num_groups_per_row.max().item()), 1)

    # Flatten [N, D] → [N*max_groups] for scatter_reduce. scatter_reduce_
    # requires int64 *indices*, so flat_idx is the one place we pay the 2x.
    n_row = torch.arange(N, dtype=torch.int64, device=device).unsqueeze(1)
    flat_idx = (n_row * max_groups + safe_group_id.to(torch.int64)).view(-1)
    del n_row, safe_group_id
    starts_src = torch.where(
        sorted_valid, sorted_starts, inf_tensor.expand_as(sorted_starts)
    ).view(-1)
    ends_src = torch.where(
        sorted_valid, sorted_ends, zero_i32.expand_as(sorted_ends)
    ).view(-1)
    del sorted_starts, sorted_ends, sorted_valid

    group_starts = torch.full(
        (N * max_groups,), INF, dtype=torch.int32, device=device
    )
    group_ends = torch.zeros(N * max_groups, dtype=torch.int32, device=device)
    group_starts.scatter_reduce_(0, flat_idx, starts_src, reduce="amin", include_self=True)
    group_ends.scatter_reduce_(0, flat_idx, ends_src, reduce="amax", include_self=True)
    del flat_idx, starts_src, ends_src

    group_starts = group_starts.view(N, max_groups)
    group_ends = group_ends.view(N, max_groups)

    # Zero out slots past num_groups_per_row for a clean output.
    col_idx = torch.arange(max_groups, dtype=torch.int32, device=device).unsqueeze(0)
    valid_group = col_idx < num_groups_per_row.unsqueeze(1)  # [N, max_groups] bool
    group_starts = torch.where(valid_group, group_starts, zero_i32.expand_as(group_starts))
    group_ends = torch.where(valid_group, group_ends, zero_i32.expand_as(group_ends))

    node_ranges = torch.stack([group_starts, group_ends], dim=-1).contiguous()  # [N, max_groups, 2] int32
    node_num_ranges = num_groups_per_row.contiguous()
    return node_ranges, node_num_ranges, max_groups


def compute_token_to_node(
    cu_node_lens: torch.Tensor,  # [N+1], int32
) -> torch.Tensor:
    """Expand cu_node_lens into a per-token node mapping.

    Returns:
        token_to_node: [S], int32 on the same device as `cu_node_lens`.
    """
    device = cu_node_lens.device
    cu = cu_node_lens.to(torch.int64)
    N = int(cu.shape[0]) - 1
    if N == 0:
        return torch.empty(0, dtype=torch.int32, device=device)
    node_lens = cu[1:] - cu[:-1]  # [N], int64
    node_ids = torch.arange(N, dtype=torch.int32, device=device)
    return torch.repeat_interleave(node_ids, node_lens)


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

    Runs fully on the input device (CPU or CUDA). The boundary Q-block
    aggregation is vectorized via repeat_interleave + scatter_reduce so there
    is no Python-level loop over nodes.

    Returns:
        block_mask: [num_q_blocks, num_k_blocks], uint8
            0=skip, 1=element mask, 2=fully visible, 3=causal-only
        q_block_n_range: [num_q_blocks, 2], int32
            [min, max) K-block range per Q-block (same device as inputs)
    """
    device = cu_node_lens.device
    S = int(cu_node_lens[-1].item())
    N = int(node_num_ranges.shape[0])
    num_q_blocks = (S + kBlockM - 1) // kBlockM
    num_k_blocks = (S + kBlockN - 1) // kBlockN

    # All indices fit in int32: S ≤ cu_node_lens[-1] < 2^31 by contract, and
    # node_ranges / node_num_ranges / token_to_node are already int32 from the
    # caller. Staying int32 avoids the 2x memory cost of the int64 copies.
    nr = node_ranges if node_ranges.dtype == torch.int32 else node_ranges.to(torch.int32)
    nnr = node_num_ranges if node_num_ranges.dtype == torch.int32 else node_num_ranges.to(torch.int32)
    t2n = token_to_node if token_to_node.dtype == torch.int32 else token_to_node.to(torch.int32)
    max_depth = int(nr.shape[1])

    # --- Step 1: node_vis_count[N, num_k_blocks], streamed over depth ---
    # Materializing [N, max_depth, K] int64 (the previous approach) was the
    # dominant scratch allocation here. Streaming over d keeps peak at [N, K]
    # int32 per iter, which is ~(max_depth × int64/int32) = ~100x smaller for
    # pg1-style trees (N=6000, max_depth≈20, K≈300).
    kb_starts_row = torch.arange(num_k_blocks, dtype=torch.int32, device=device) * kBlockN  # [K]
    kb_ends_row = torch.clamp(kb_starts_row + kBlockN, max=S)  # [K]
    kb_sizes = kb_ends_row - kb_starts_row  # [K]

    node_vis_count = torch.zeros(N, num_k_blocks, dtype=torch.int32, device=device)
    kb_lo_row = kb_starts_row.view(1, num_k_blocks)
    kb_hi_row = kb_ends_row.view(1, num_k_blocks)
    for d in range(max_depth):
        rs = nr[:, d, 0].unsqueeze(1)  # [N, 1]
        re = nr[:, d, 1].unsqueeze(1)  # [N, 1]
        # Invalid slots (d >= nnr[n]) are stored as (0, 0) by compute_node_attn_ranges,
        # which yields overlap=0 for every k-block — no explicit mask needed.
        ov = (torch.minimum(re, kb_hi_row) - torch.maximum(rs, kb_lo_row)).clamp_(min=0)
        node_vis_count.add_(ov)
        del ov

    # --- Step 2: Per-node boolean masks ---
    # Pack full/any into one int8 tensor so there's only one [N, K] live
    # instead of two bool [N, K]. Bit 0 = sees_any, bit 1 = sees_full.
    node_class = torch.where(
        node_vis_count == kb_sizes.unsqueeze(0),
        torch.full((1,), 3, dtype=torch.int8, device=device),
        torch.where(
            node_vis_count > 0,
            torch.full((1,), 1, dtype=torch.int8, device=device),
            torch.zeros(1, dtype=torch.int8, device=device),
        ),
    )  # [N, K] int8: 0=none, 1=partial, 3=full
    del node_vis_count  # free [N, K] int32 (~4NK bytes) eagerly

    # --- Step 3: Per-Q-block node aggregation ---
    qb_first_pos = torch.arange(num_q_blocks, dtype=torch.int32, device=device) * kBlockM
    qb_last_pos = torch.clamp(qb_first_pos + (kBlockM - 1), max=S - 1)
    # Index tensors must be int64 for advanced indexing; the [Q]-size tensors
    # are tiny (kBlockM×Q = S elements once expanded) so the int64 cost is moot.
    qb_first_nid = t2n[qb_first_pos.to(torch.int64)]  # [Q] int32
    qb_last_nid = t2n[qb_last_pos.to(torch.int64)]    # [Q] int32

    # Expand each Q-block into one entry per node it touches, then reduce
    # any_vis with amax (=OR) and all_full with amin (=AND) over those entries.
    # Total entries = sum_q (last_nid[q] - first_nid[q] + 1) ≤ 2·num_q_blocks·avg_span,
    # which in production is O(max(N, num_q_blocks)) — small.
    span = (qb_last_nid - qb_first_nid + 1)  # [Q] int32
    q_arange_i32 = torch.arange(num_q_blocks, dtype=torch.int32, device=device)
    q_expanded = torch.repeat_interleave(q_arange_i32, span)  # [total] int32
    cum_span = span.cumsum(0, dtype=torch.int32) - span  # [Q] int32
    total = int(span.sum().item())
    local_idx = (
        torch.arange(total, dtype=torch.int32, device=device)
        - cum_span[q_expanded.to(torch.int64)]
    )
    n_expanded = qb_first_nid[q_expanded.to(torch.int64)] + local_idx  # [total] int32
    del span, cum_span, local_idx, qb_first_nid, qb_last_nid

    # Single [total, K] gather, then split on-the-fly into any/full int8
    # sources. Avoids materializing [N, K] bool × 2 which the previous
    # variant kept alive through the scatter_reduce.
    n_expanded_i64 = n_expanded.to(torch.int64)
    src_class = node_class[n_expanded_i64]                # [total, K] int8
    del node_class, n_expanded_i64, n_expanded
    src_any = (src_class & 1)                              # [total, K] int8: 0/1
    # sees_full = (class >> 1). Use shift; int8 shift is well-defined here.
    src_full = (src_class >> 1)                            # [total, K] int8: 0/1
    del src_class

    idx2d = q_expanded.to(torch.int64).unsqueeze(1).expand(-1, num_k_blocks)
    del q_expanded
    any_vis_i = torch.zeros(num_q_blocks, num_k_blocks, dtype=torch.int8, device=device)
    all_full_i = torch.ones(num_q_blocks, num_k_blocks, dtype=torch.int8, device=device)
    any_vis_i.scatter_reduce_(0, idx2d, src_any, reduce="amax", include_self=True)
    all_full_i.scatter_reduce_(0, idx2d, src_full, reduce="amin", include_self=True)
    del idx2d, src_any, src_full
    any_vis = any_vis_i.bool()    # [Q, K]
    all_full = all_full_i.bool()  # [Q, K]
    del any_vis_i, all_full_i

    # --- Step 4: Classify block_mask ---
    qb_starts = qb_first_pos
    qb_ends = torch.clamp(qb_first_pos + kBlockM, max=S)

    causal_invis = kb_starts_row.unsqueeze(0) >= qb_ends.unsqueeze(1)          # [Q, K]
    causal_clear = kb_ends_row.unsqueeze(0) <= (qb_starts + 1).unsqueeze(1)    # [Q, K]

    visible = any_vis & ~causal_invis  # [Q, K]

    # Single-pass classification: 0 = skip, 1 = element mask, 2 = full, 3 = causal
    block_mask = torch.where(
        visible,
        torch.where(all_full, torch.where(causal_clear, 2, 3), 1),
        0,
    ).to(torch.uint8)

    # --- Step 5: Compute q_block_n_range (vectorized) ---
    nonzero = block_mask > 0  # [Q, K]
    has_any = nonzero.any(dim=1)  # [Q]
    k_indices = torch.arange(num_k_blocks, dtype=torch.int32, device=device).unsqueeze(0)
    big = torch.full((1,), num_k_blocks, dtype=torch.int32, device=device)
    neg = torch.full((1,), -1, dtype=torch.int32, device=device)
    first_k = torch.where(nonzero, k_indices, big).min(dim=1).values   # [Q] int32
    last_k = torch.where(nonzero, k_indices, neg).max(dim=1).values    # [Q] int32
    q_block_n_range = torch.zeros(num_q_blocks, 2, dtype=torch.int32, device=device)
    q_block_n_range[:, 0] = torch.where(has_any, first_k, torch.zeros_like(first_k))
    q_block_n_range[:, 1] = torch.where(has_any, last_k + 1, torch.zeros_like(last_k))

    return block_mask, q_block_n_range


# Compile-disable helper: keep `precompute_tree_metadata` outside any
# torch.compile trace region. Without this, different per-micro-batch trie
# geometries (varying N / max_depth / max_visible_k) were triggering Dynamo
# guard misses and per-geometry cudagraph recaptures, whose private pools
# pinned ~20 GB worst-case workspaces on pg4-intra (§11 of
# FA3_TREE_PRECOMPUTE_MEMORY_REGRESSION.md). Combined with the
# page_table_fwd.clone() below, this lands pg1 + pg4-intra + pg8-intra
# (one rank each aside) back to the iter-3 baseline; see handoff
# FA3_PG4_INTRA_EXPERIMENT_WHEELS.md for the 10-wheel bisect matrix.
try:
    _fa3_compiler_disable = torch.compiler.disable
except AttributeError:  # pragma: no cover — older torch without torch.compiler
    try:
        import torch._dynamo as _dyn
        _fa3_compiler_disable = _dyn.disable
    except Exception:
        def _fa3_compiler_disable(fn, **_):
            return fn


@_fa3_compiler_disable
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
    device = torch.device(device) if not isinstance(device, torch.device) else device

    # Move topology to the target device up-front so every downstream op runs
    # there (eliminates the per-call CPU tensor-dispatch tax that dominated
    # the pre-refactor 4.2 s / call cost).
    cu_node_lens = cu_node_lens.to(device=device, dtype=torch.int32)
    node_parent = node_parent.to(device=device, dtype=torch.int32)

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

    N = int(node_parent.shape[0])

    result = {
        "node_ranges": node_ranges,
        "node_num_ranges": node_num_ranges,
        "token_to_node": token_to_node,
        "block_mask": block_mask_tensor,
        "q_block_n_range": q_block_n_range,
        "max_depth": max_depth,
        "num_nodes": N,
    }

    # Precompute forward paged-gather metadata: page_table, cu_seqlens.
    # Reused across all attention layers for the same tree topology.
    page_table_fwd, cu_q_tensor, cu_k_tensor, fwd_max_q, fwd_max_k = _build_fwd_page_table(
        cu_node_lens, node_ranges, node_num_ranges, device
    )
    # Clone page_table_fwd so the returned storage is a fresh allocation not
    # carved from _build_fwd_page_table's scratch lineage. Empirically: with
    # the @compiler.disable above, cloning the GB-scale page_table_fwd keeps
    # pg8-intra peak at the iter-3 baseline; without the clone pg8-intra
    # regresses by +20 GB (see FA3_PG4_INTRA_EXPERIMENT_WHEELS handoff note,
    # 10-wheel bisect matrix). Memcpy cost is O(N × max_visible_k × 4) bytes
    # per call — ~100 μs on pg8-intra (6 MB), ~400 μs on pg4-intra (320 MB),
    # ~1.5 ms on pg1 (1 GB); only pg1 is noticeable at rollout level (~1.4 s).
    result["fwd_page_table"] = page_table_fwd.clone()
    del page_table_fwd
    result["fwd_cu_seqlens_q"] = cu_q_tensor
    result["fwd_cu_seqlens_k"] = cu_k_tensor
    result["fwd_max_seqlen_q"] = fwd_max_q
    result["fwd_max_seqlen_k"] = fwd_max_k

    # Also precompute backward metadata (different tile sizes)
    kBlockM_bwd, kBlockN_bwd = get_tile_size_bwd_sm90(headdim, headdim_v)
    block_mask_bwd, _ = compute_block_mask(
        cu_node_lens, node_parent, node_ranges, node_num_ranges, token_to_node,
        kBlockM=kBlockM_bwd, kBlockN=kBlockN_bwd,
    )
    S = int(cu_node_lens[-1].item())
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
    del n_block_m_range, n_block_nomask_range
    result["block_mask_bwd"] = block_mask_bwd
    result["n_block_m_range"] = n_block_m_range_packed

    return result


def _build_fwd_page_table(
    cu_node_lens: torch.Tensor,   # [N+1], int32 on device
    node_ranges: torch.Tensor,    # [N, max_depth, 2], int32 on device
    node_num_ranges: torch.Tensor,  # [N], int32 on device
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Vectorized builder for the per-node forward page_table and cu_seqlens.

    For each node n, the visible K positions are the union of its ancestor
    token ranges (stored as node_ranges[n]). We assign each visible K slot a
    column 0..num_visible-1 and set page_table[n, col] = forest_row (page_size=1).

    Nodes whose own Q length is zero contribute zero rows in both cu_q and cu_k.
    """
    N = int(node_num_ranges.shape[0])

    if N == 0:
        empty1 = torch.zeros(1, dtype=torch.int32, device=device)
        return (
            torch.zeros(0, 0, dtype=torch.int32, device=device),
            empty1,
            empty1,
            0,
            0,
        )

    # All indices fit in int32: forest rows ≤ S, columns ≤ max_visible_k ≤ S,
    # and total_entries ≤ N × max_visible_k stays well under 2^31 for realistic
    # trees (S ≲ 10^5, N ≲ 10^4). Keeping int32 end-to-end cuts scratch in half.
    cu = cu_node_lens if cu_node_lens.dtype == torch.int32 else cu_node_lens.to(torch.int32)
    nr = node_ranges if node_ranges.dtype == torch.int32 else node_ranges.to(torch.int32)
    nnr = node_num_ranges if node_num_ranges.dtype == torch.int32 else node_num_ranges.to(torch.int32)

    q_len = cu[1:] - cu[:-1]  # [N] int32
    has_q = q_len > 0
    D = int(nr.shape[1])

    d_arange = torch.arange(D, dtype=torch.int32, device=device).unsqueeze(0)  # [1, D]
    valid_d = (d_arange < nnr.unsqueeze(1)) & has_q.unsqueeze(1)                # [N, D]

    range_lens = torch.where(
        valid_d, nr[:, :, 1] - nr[:, :, 0], torch.zeros_like(nr[:, :, 0])
    )  # [N, D] int32
    per_node_visible = range_lens.sum(dim=1)  # [N] int32
    max_visible_k = int(per_node_visible.max().item())

    # Offset of d-th range within its node's row: exclusive cumsum along D.
    # torch.cumsum upcasts integer inputs to int64 unless dtype is specified;
    # pass dtype=torch.int32 explicitly to keep the scratch footprint halved.
    off_per_range = torch.cat(
        [
            torch.zeros(N, 1, dtype=torch.int32, device=device),
            range_lens.cumsum(dim=1, dtype=torch.int32)[:, :-1],
        ],
        dim=1,
    )  # [N, D] int32

    page_table_fwd = torch.zeros(N, max_visible_k, dtype=torch.int32, device=device)

    # Stream over D to bound peak scratch at O(entries_at_depth_d) instead of
    # O(total_entries). For N×max_visible_k-sized trees this turns a ~10GB
    # allocation into a ~(10GB / D) one that churns through the caching
    # allocator. D is small (≤ max tree depth, typically ≤ 50), so the Python
    # overhead of the loop is negligible on CUDA.
    n_arange = torch.arange(N, dtype=torch.int32, device=device)
    for d in range(D):
        lens_d = range_lens[:, d]  # [N] int32
        total_d = int(lens_d.sum().item())
        if total_d == 0:
            continue

        starts_d = nr[:, d, 0]        # [N] int32
        offs_d = off_per_range[:, d]  # [N] int32
        # Exclusive cumsum of lens_d along nodes: local_idx[e] within node n.
        # (cumsum dtype=torch.int32 to avoid the default int64 upcast.)
        cum_lens = lens_d.cumsum(0, dtype=torch.int32) - lens_d  # [N] int32

        # Expand [N]-sized per-node quantities to [total_d] via repeat_interleave.
        # Keep everything int32; this is the whole point of the refactor.
        n_exp = torch.repeat_interleave(n_arange, lens_d)        # [total_d] int32
        starts_exp = torch.repeat_interleave(starts_d, lens_d)   # [total_d] int32
        offs_exp = torch.repeat_interleave(offs_d, lens_d)       # [total_d] int32
        cum_lens_exp = torch.repeat_interleave(cum_lens, lens_d) # [total_d] int32
        del cum_lens

        local_idx_d = (
            torch.arange(total_d, dtype=torch.int32, device=device) - cum_lens_exp
        )
        del cum_lens_exp
        forest_row_d = starts_exp + local_idx_d  # [total_d] int32
        del starts_exp
        col_d = offs_exp + local_idx_d           # [total_d] int32
        del offs_exp, local_idx_d

        # Advanced indexing requires int64 — cast only at scatter time, after
        # all the scratch arithmetic has been done in int32.
        n_exp_i64 = n_exp.to(torch.int64)
        col_d_i64 = col_d.to(torch.int64)
        del n_exp, col_d
        page_table_fwd[n_exp_i64, col_d_i64] = forest_row_d
        del n_exp_i64, col_d_i64, forest_row_d

    zero1 = torch.zeros(1, dtype=torch.int32, device=device)
    cu_q_tensor = torch.cat([zero1, q_len.cumsum(0, dtype=torch.int32)])
    cu_k_tensor = torch.cat([zero1, per_node_visible.cumsum(0, dtype=torch.int32)])
    fwd_max_q = int(q_len.max().item())
    fwd_max_k = max_visible_k
    return page_table_fwd, cu_q_tensor, cu_k_tensor, fwd_max_q, fwd_max_k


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
    non-zero block_mask entries. Vectorized on the input device.

    Args:
        block_mask: [num_q_blocks, num_k_blocks], uint8
        num_q_blocks: int
        num_k_blocks: int

    Returns:
        n_block_m_range: [num_k_blocks, 2], int32
    """
    device = block_mask.device
    # Q-block indices fit in int32 (num_q_blocks ≤ S/kBlockM < 2^31). The
    # previous int64 scratch doubled every [Q, K] intermediate for no gain.
    nonzero = block_mask > 0                                                       # [Q, K]
    has_any = nonzero.any(dim=0)                                                   # [K]
    m_idx = torch.arange(num_q_blocks, dtype=torch.int32, device=device).unsqueeze(1)  # [Q, 1]
    big = torch.full((1, 1), num_q_blocks, dtype=torch.int32, device=device)
    neg = torch.full((1, 1), -1, dtype=torch.int32, device=device)
    first_m = torch.where(nonzero, m_idx, big).amin(dim=0)                         # [K] int32
    last_m = torch.where(nonzero, m_idx, neg).amax(dim=0)                          # [K] int32
    del nonzero
    n_block_m_range = torch.zeros(num_k_blocks, 2, dtype=torch.int32, device=device)
    zero_i32 = torch.zeros(1, dtype=torch.int32, device=device)
    n_block_m_range[:, 0] = torch.where(has_any, first_m, zero_i32.expand_as(first_m))
    n_block_m_range[:, 1] = torch.where(has_any, last_m + 1, zero_i32.expand_as(last_m))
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

    Vectorized: group consecutive bm==2 rows (per column) with a cumsum-based
    run-id, scatter_add the per-(row-group, column) lengths, argmax over rows
    per column to pick the best run, then recover the start via the first-True
    position within that run.

    Args:
        block_mask: [num_q_blocks, num_k_blocks], uint8
        n_block_m_range: [num_k_blocks, 2], int32 — [m_min, m_max) per K-block
        num_k_blocks: int

    Returns:
        n_block_nomask_range: [num_k_blocks, 2], int32 — [start, end) of the
            longest contiguous bm==2 run within [m_min, m_max). If no bm==2
            block exists, returns [m_max, m_max) (empty range).
    """
    device = block_mask.device
    num_q_blocks, K = block_mask.shape
    assert K == num_k_blocks

    # Every [Q, K] scratch stays int32 — Q-block indices and run lengths fit
    # comfortably in int32 (num_q_blocks ≤ S/kBlockM < 2^31). scatter_add_
    # *indices* require int64, so flat_idx is the sole int64 intermediate.
    m_min = n_block_m_range[:, 0]  # [K] int32
    m_max = n_block_m_range[:, 1]  # [K] int32
    m_arange = torch.arange(num_q_blocks, dtype=torch.int32, device=device).unsqueeze(1)  # [Q, 1]
    in_range = (m_arange >= m_min.unsqueeze(0)) & (m_arange < m_max.unsqueeze(0))         # [Q, K]
    is_two = (block_mask == 2) & in_range                                                 # [Q, K]
    del in_range

    # Per-column "run id": cumsum of reset flag (= not-is_two). Rows with the
    # same run id inside one column form a contiguous block; the last reset
    # before a run of trues starts the run. Force int32 cumsum (default would
    # upcast to int64 and double the [Q, K] scratch).
    reset = (~is_two).to(torch.int32)
    grp = reset.cumsum(dim=0, dtype=torch.int32)  # [Q, K] int32
    del reset
    # Per-column max run id (upper bound on the number of distinct groups).
    max_groups = int(grp.max().item()) + 1 if num_q_blocks > 0 else 1

    # Flatten (row_group, col) → linear index for scatter_add of per-group lengths.
    # grp × K can exceed int32 when Q × K > 2^31; use int64 only at the scatter
    # boundary to cover that worst case safely. Below K = num_k_blocks: for
    # S=40960 and kBlockN=128 → K=320, so max_groups×K stays tiny. For much
    # larger trees (S>4M, K>4M) the int64 is genuinely needed.
    k_arange_i32 = torch.arange(K, dtype=torch.int32, device=device)
    flat_idx = (grp.to(torch.int64) * K + k_arange_i32.unsqueeze(0).to(torch.int64)).view(-1)
    del grp  # flat_idx no longer needs grp; next uses run on is_two
    counts = torch.zeros(max_groups * K, dtype=torch.int32, device=device)
    counts.scatter_add_(0, flat_idx, is_two.to(torch.int32).view(-1))
    del flat_idx
    counts = counts.view(max_groups, K)

    # best_len: [K] int32; best_grp: [K] int64 from torch.max index convention.
    best_len, best_grp = counts.max(dim=0)
    del counts

    # Recover the start row of the best group per column. Rebuild grp lazily:
    # we need it only for the `grp == best_grp` compare. Recomputing trades
    # one extra cumsum against keeping [Q, K] int32 alive across the scatter.
    grp = (~is_two).to(torch.int32).cumsum(dim=0, dtype=torch.int32)
    is_best = (grp == best_grp.to(torch.int32).unsqueeze(0)) & is_two  # [Q, K]
    del grp, is_two
    sentinel_val = torch.full((1,), num_q_blocks, dtype=torch.int32, device=device)
    row_idx = m_arange.expand(num_q_blocks, K)
    best_start = torch.where(is_best, row_idx, sentinel_val.expand_as(row_idx)).amin(dim=0)  # [K] int32
    del is_best

    has_run = best_len > 0
    start_out = torch.where(has_run, best_start, m_max)
    end_out = torch.where(has_run, best_start + best_len, m_max)
    result = torch.stack([start_out, end_out], dim=-1)  # [K, 2] int32

    # Defensive invariant check: every block in the selected run must be bm==2.
    if bool(has_run.any().item()):
        zero_i32 = torch.zeros(1, dtype=torch.int32, device=device)
        sel_rows = best_start.unsqueeze(0) + torch.arange(
            num_q_blocks, dtype=torch.int32, device=device
        ).unsqueeze(1)  # [Q, K] int32
        sel_within = sel_rows < (best_start + best_len).unsqueeze(0)
        sel_valid_row = sel_rows < num_q_blocks
        safe_rows = torch.where(sel_valid_row, sel_rows, zero_i32.expand_as(sel_rows))
        k_idx = k_arange_i32.unsqueeze(0).expand_as(safe_rows)
        vals = block_mask[safe_rows.to(torch.int64), k_idx.to(torch.int64)]
        bad = sel_within & sel_valid_row & (vals != 2)
        del sel_rows, sel_within, sel_valid_row, safe_rows, k_idx, vals
        if bool(bad.any().item()):
            bad_k = int(bad.any(dim=0).to(torch.int64).argmax().item())
            s = int(best_start[bad_k].item())
            e = int((best_start + best_len)[bad_k].item())
            raise AssertionError(
                f"compute_n_block_nomask_range invariant violated at n_block={bad_k}: "
                f"selected run [{s},{e}) contains non-bm==2 entries"
            )
    return result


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
