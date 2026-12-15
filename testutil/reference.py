# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reference implementations, the oracles the tests check the ops against.

Written to be obviously correct rather than fast, and sharing as little code as
possible with the implementations they check.
"""

import torch
import torch.nn.functional as F

from geometric_nn_ops_torch.triangle._masking import masked_key_bias

_TRIANGLE_SUMS = {
    "outgoing": "...ikc,...jkc->...ijc",  # sum_k a_ik * b_jk
    "incoming": "...kic,...kjc->...ijc",  # sum_k a_ki * b_kj
}


def trimul_reference(
    x,
    direction="outgoing",
    mask=None,
    *,
    p_in_weight,
    g_in_weight,
    p_out_weight,
    g_out_weight,
    eps=1e-5,
    norm_in_weight=None,
    norm_in_bias=None,
    p_in_bias=None,
    g_in_bias=None,
    norm_out_weight=None,
    norm_out_bias=None,
    p_out_bias=None,
    g_out_bias=None,
):
    """Triangle multiplicative update, from Algorithms 11 and 12 of the
    AlphaFold 2 supplementary information (Jumper et al., 2021).

    Takes the arguments of ``triangle_multiplicative_update``. The paper has no
    mask; here it zeroes ``a`` and ``b`` at masked pairs, so they drop out of
    the sum over ``k``.
    """
    triangle_sum = _TRIANGLE_SUMS[direction]

    # Comments show line numbers from the algorithm in the paper
    # 1: z_ij <- LayerNorm(z_ij)
    z = F.layer_norm(x, x.shape[-1:], norm_in_weight, norm_in_bias, eps)

    # 2: a_ij, b_ij = sigmoid(Linear(z_ij)) * Linear(z_ij)
    ab = torch.sigmoid(F.linear(z, g_in_weight, g_in_bias)) * F.linear(
        z, p_in_weight, p_in_bias
    )
    if mask is not None:
        ab = ab * mask.unsqueeze(-1)
    a, b = ab.chunk(2, dim=-1)

    # 3: g_ij = sigmoid(Linear(z_ij))
    g = torch.sigmoid(F.linear(z, g_out_weight, g_out_bias))

    # 4: z~_ij = g_ij * Linear(LayerNorm(sum_k ...))
    s = torch.einsum(triangle_sum, a, b)
    s = F.layer_norm(s, s.shape[-1:], norm_out_weight, norm_out_bias, eps)
    return g * F.linear(s, p_out_weight, p_out_bias)


def triangle_attention_reference(q, k, v, bias=None, mask=None, scale=None):
    """Triangle attention, materializing the attention scores.

    Args:
        q, k, v: ``[B, N_seq, N_res, H, D]``.
        bias: broadcastable to ``[B, 1, H, N_res, N_res]``, or ``None`` for no
            bias.
        mask: boolean, broadcastable to ``[B, N_seq, 1, 1, N_res]``; ``True``
            keeps. ``None`` means all-keep.
        scale: softmax scale; ``None`` -> ``D ** -0.5``.

    Returns:
        Tensor of the same shape and dtype as ``q``.
    """
    dim = q.shape[-1]
    if scale is None:
        scale = dim**-0.5
    acc = torch.float64 if q.dtype == torch.float64 else torch.float32

    qs = q.transpose(-2, -3).to(acc)  # [B, N_seq, H, N_res, D]
    ks = k.transpose(-2, -3).to(acc)
    vs = v.transpose(-2, -3).to(acc)

    logits = torch.einsum("bshid,bshjd->bshij", qs * scale, ks)
    if bias is not None:
        logits = logits + bias.to(acc)
    if mask is not None:
        # TODO(#24): For now, we reuse masked_key_bias from the production
        # implementation so that the numerics match. When we re-investigate
        # fully-masked row handling this should be revisited.
        logits = logits + masked_key_bias(mask, acc).to(acc)

    probs = torch.softmax(logits, dim=-1)
    o = torch.einsum("bshij,bshjd->bshid", probs, vs)
    return o.transpose(-2, -3).to(q.dtype)
