# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Triangle Multiplicative Update operation.

Two backends compute the same update:
  * Triton fast path (forward-only) using the fused kernels in ``_kernels.trimul``.
  * Pure-torch fallback that is fully autograd-differentiable.

Dispatch picks the torch path when a backward could run (grad is enabled and
some input requires it), the tensor is not on CUDA, its dtype has no kernel, or
Triton is unavailable; otherwise the Triton path runs.
"""

import torch

from ._kernels.trimul import TRITON_AVAILABLE, TritonStages, trimul_triton
from ._torch.trimul import TorchStages, trimul_torch
from ._trimul_chunked import add_update_

# Dtypes the Triton kernels compile for. Anything else takes the torch path.
_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def _has_kernel(x: torch.Tensor) -> bool:
    return TRITON_AVAILABLE and x.is_cuda and x.dtype in _TRITON_DTYPES


def _requires_grad(x: torch.Tensor, weights) -> bool:
    return torch.is_grad_enabled() and (
        x.requires_grad or any(w is not None and w.requires_grad for w in weights)
    )


def _needs_torch_path(x: torch.Tensor, weights) -> bool:
    return not _has_kernel(x) or _requires_grad(x, weights)


def triangle_multiplicative_update(
    x: torch.Tensor,
    direction: str = "outgoing",
    mask: torch.Tensor | None = None,
    norm_in_weight: torch.Tensor | None = None,
    norm_in_bias: torch.Tensor | None = None,
    p_in_weight: torch.Tensor | None = None,
    p_in_bias: torch.Tensor | None = None,
    g_in_weight: torch.Tensor | None = None,
    g_in_bias: torch.Tensor | None = None,
    norm_out_weight: torch.Tensor | None = None,
    norm_out_bias: torch.Tensor | None = None,
    p_out_weight: torch.Tensor | None = None,
    p_out_bias: torch.Tensor | None = None,
    g_out_weight: torch.Tensor | None = None,
    g_out_bias: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Triangle multiplicative update, outgoing or incoming edges.

    Args:
        x: pair representation, ``[*, N, N, C_z]``.
        direction: ``"outgoing"`` or ``"incoming"``.
        mask: optional boolean pair mask, broadcastable to ``[*, N, N]``,
            ``True`` = keep. It zeroes the projected ``a`` and ``b`` at masked
            pairs, so they drop out of the sum over ``k``. The update is still
            computed at masked pairs.
        norm_in_weight, norm_in_bias: input LayerNorm affine parameters,
            ``[C_z]``.
        p_in_weight, p_in_bias: the projections to ``a`` and ``b``, stacked
            along the output dim, ``a`` first (the cuequivariance / Boltz
            layout): weight ``[2 * C_hidden, C_z]``, bias ``[2 * C_hidden]``.
        g_in_weight, g_in_bias: the gates on ``a`` and ``b``, stacked the same
            way.
        norm_out_weight, norm_out_bias: affine parameters of the LayerNorm on
            the triangle sum, before the output projection, ``[C_hidden]``.
        p_out_weight, p_out_bias: output projection, weight
            ``[C_z, C_hidden]``, bias ``[C_z]``.
        g_out_weight, g_out_bias: output gate, weight ``[C_z, C_z]``, bias
            ``[C_z]``.
        eps: LayerNorm epsilon.

    Any bias or LayerNorm parameter may be ``None``.

    Returns:
        The update, ``[*, N, N, C_z]``, not added to ``x``.

    fp32 matmuls follow ``torch.backends.cuda.matmul.fp32_precision``.
    """
    weights = dict(
        norm_in_weight=norm_in_weight,
        norm_in_bias=norm_in_bias,
        p_in_weight=p_in_weight,
        p_in_bias=p_in_bias,
        g_in_weight=g_in_weight,
        g_in_bias=g_in_bias,
        norm_out_weight=norm_out_weight,
        norm_out_bias=norm_out_bias,
        p_out_weight=p_out_weight,
        p_out_bias=p_out_bias,
        g_out_weight=g_out_weight,
        g_out_bias=g_out_bias,
    )

    impl = trimul_torch if _needs_torch_path(x, weights.values()) else trimul_triton
    return impl(x, direction, mask, eps=eps, **weights)


def triangle_multiplicative_update_(
    x: torch.Tensor,
    direction: str = "outgoing",
    mask: torch.Tensor | None = None,
    norm_in_weight: torch.Tensor | None = None,
    norm_in_bias: torch.Tensor | None = None,
    p_in_weight: torch.Tensor | None = None,
    p_in_bias: torch.Tensor | None = None,
    g_in_weight: torch.Tensor | None = None,
    g_in_bias: torch.Tensor | None = None,
    norm_out_weight: torch.Tensor | None = None,
    norm_out_bias: torch.Tensor | None = None,
    p_out_weight: torch.Tensor | None = None,
    p_out_bias: torch.Tensor | None = None,
    g_out_weight: torch.Tensor | None = None,
    g_out_bias: torch.Tensor | None = None,
    eps: float = 1e-5,
    *,
    chunk_size: int | None = None,
) -> torch.Tensor:
    """In-place residual triangle multiplicative update, for inference.

    Adds :func:`triangle_multiplicative_update` of ``x`` to ``x`` in place and
    returns ``x``. Takes the same arguments, plus ``chunk_size``.

    With ``chunk_size``, the update is computed ``chunk_size`` columns at a time
    and written into ``x`` as it goes. Besides ``x`` this holds the ``a``
    projection (``C_hidden / C_z`` the size of ``x``), and chunk-sized
    intermediates. For outgoing, it also keeps a copy of half of ``x``. Smaller
    chunks use less memory. Without ``chunk_size``, peak memory is the same as
    :func:`triangle_multiplicative_update`; adding in place only avoids
    allocating ``x + update`` afterwards.

    Forward only: raises if autograd would record the update, since it
    overwrites ``x``. Use it under ``torch.no_grad()`` or
    ``torch.inference_mode()``.

    ``x`` must not have elements that share memory; as with torch's own in-place
    ops, it is up to the caller to ensure that. A stride-0 dim, as after
    ``expand``, is rejected as a safety net for that common case, but other
    overlapping layouts are not detected and give wrong results.
    """
    weights = dict(
        norm_in_weight=norm_in_weight,
        norm_in_bias=norm_in_bias,
        p_in_weight=p_in_weight,
        p_in_bias=p_in_bias,
        g_in_weight=g_in_weight,
        g_in_bias=g_in_bias,
        norm_out_weight=norm_out_weight,
        norm_out_bias=norm_out_bias,
        p_out_weight=p_out_weight,
        p_out_bias=p_out_bias,
        g_out_weight=g_out_weight,
        g_out_bias=g_out_bias,
    )
    if _requires_grad(x, weights.values()):
        raise RuntimeError(
            "triangle_multiplicative_update_ overwrites its input and has no "
            "backward; call it under torch.no_grad() or torch.inference_mode()"
        )
    sizes_and_strides = zip(x.shape, x.stride(), strict=True)
    if any(size > 1 and stride == 0 for size, stride in sizes_and_strides):
        raise ValueError(
            "triangle_multiplicative_update_ writes into x, but x has a "
            f"stride-0 dim (shape {tuple(x.shape)}, strides {x.stride()})"
        )

    if chunk_size is not None and chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    stages = (TritonStages if _has_kernel(x) else TorchStages)(eps=eps, **weights)
    add_update_(stages, x, direction, mask, chunk_size)
    return x
