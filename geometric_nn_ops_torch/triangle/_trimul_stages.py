# Copyright 2026 AlQuraishi Laboratory
# Copyright 2021 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The triangle multiplicative update, composed from stages each backend
provides.

The torch and Triton implementations differ only in how they normalize and
project. :class:`TrimulStages` is that interface, and :func:`compute_update`
and the chunked in-place update in ``_trimul_chunked`` build the update from
it, so both backends share one composition.
"""

import abc

import torch

from geometric_nn_ops_torch.triangle._masking import check_bool_mask

DIRECTIONS = ("outgoing", "incoming")


def is_outgoing(direction: str) -> bool:
    """Validate ``direction`` and reduce it to the combine's orientation."""
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
    return direction == "outgoing"


def _permute_final_dims(t: torch.Tensor, inds: tuple[int, ...]) -> torch.Tensor:
    """Permute the last ``len(inds)`` dims of ``t`` (mirrors OF3's helper)."""
    zero_index = -1 * len(inds)
    first_inds = list(range(len(t.shape[:zero_index])))
    return t.permute(first_inds + [zero_index + i for i in inds])


def combine_projections(
    a: torch.Tensor, b: torch.Tensor, outgoing: bool
) -> torch.Tensor:
    if outgoing:
        a = _permute_final_dims(a, (2, 0, 1))
        b = _permute_final_dims(b, (2, 1, 0))
    else:
        a = _permute_final_dims(a, (2, 1, 0))
        b = _permute_final_dims(b, (2, 0, 1))
    p = torch.einsum("...ij,...jk->...ik", a, b)
    return _permute_final_dims(p, (1, 2, 0))


class TrimulStages(abc.ABC):
    """The LayerNorm and projection parameters of one update, and the stages
    that apply them.

    ``p_in_weight`` and ``g_in_weight`` are the concatenated ``[a; b]``
    projections, ``[2 * C_hidden, C_z]``. Subclasses implement the stages for
    one backend.
    """

    def __init__(
        self,
        *,
        eps=1e-5,
        norm_in_weight=None,
        norm_in_bias=None,
        p_in_weight=None,
        p_in_bias=None,
        g_in_weight=None,
        g_in_bias=None,
        norm_out_weight=None,
        norm_out_bias=None,
        p_out_weight=None,
        p_out_bias=None,
        g_out_weight=None,
        g_out_bias=None,
    ):
        self.eps = eps
        self.norm_in_weight, self.norm_in_bias = norm_in_weight, norm_in_bias
        self.p_in_weight, self.p_in_bias = p_in_weight, p_in_bias
        self.g_in_weight, self.g_in_bias = g_in_weight, g_in_bias
        self.norm_out_weight, self.norm_out_bias = norm_out_weight, norm_out_bias
        self.p_out_weight, self.p_out_bias = p_out_weight, p_out_bias
        self.g_out_weight, self.g_out_bias = g_out_weight, g_out_bias
        self.c_hidden = p_in_weight.shape[0] // 2

    @abc.abstractmethod
    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """The input LayerNorm."""

    @abc.abstractmethod
    def project(
        self, z_n: torch.Tensor, mask: torch.Tensor | None, channels: slice
    ) -> torch.Tensor:
        """Output ``channels`` of the gated input projection of the normalized
        ``z_n``, ``sigmoid(z_n @ g_in^T) * (z_n @ p_in^T)``, zeroed where
        ``mask`` is ``False``. ``mask`` has a trailing singleton dim and
        broadcasts against the output, or is ``None``."""

    @abc.abstractmethod
    def output(
        self, o: torch.Tensor, z_n: torch.Tensor, add: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``sigmoid(z_n @ g_out^T) * (LayerNorm(o) @ p_out^T)``, plus ``add``
        if given, where ``z_n`` is the normalized input at the same positions as
        ``o``."""


def compute_update(
    stages: TrimulStages,
    x: torch.Tensor,
    direction: str,
    mask: torch.Tensor | None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """The update of all of ``x`` at once, plus ``residual`` if given."""
    outgoing = is_outgoing(direction)
    check_bool_mask(mask)
    z_n = stages.normalize(x)
    p = stages.project(z_n, None if mask is None else mask.unsqueeze(-1), slice(None))
    c_hidden = stages.c_hidden
    o = combine_projections(p[..., :c_hidden], p[..., c_hidden:], outgoing)
    return stages.output(o, z_n, add=residual)
