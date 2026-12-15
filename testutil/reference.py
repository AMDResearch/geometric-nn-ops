# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reference implementations, the oracles the tests check the ops against.

Written to be obviously correct rather than fast, and sharing as little code as
possible with the implementations they check.
"""

import torch
import torch.nn.functional as F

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
