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

"""Pure-torch triangle_multiplicative_update.

Adapted from OpenFold-3.
"""

import torch
import torch.nn.functional as F

from geometric_nn_ops_torch.triangle._trimul_stages import (
    TrimulStages,
    compute_update,
)


def _rows(t: torch.Tensor | None, rows: slice) -> torch.Tensor | None:
    return None if t is None else t[rows]


class TorchStages(TrimulStages):
    """The update's stages in stock PyTorch. Differentiable."""

    def normalize(self, x):
        return F.layer_norm(
            x, x.shape[-1:], self.norm_in_weight, self.norm_in_bias, self.eps
        )

    def project(self, z_n, mask, channels):
        p = F.linear(
            z_n, self.p_in_weight[channels], _rows(self.p_in_bias, channels)
        ) * torch.sigmoid(
            F.linear(z_n, self.g_in_weight[channels], _rows(self.g_in_bias, channels))
        )
        return p if mask is None else p * mask

    def output(self, o, z_n, add=None):
        o = F.layer_norm(
            o, o.shape[-1:], self.norm_out_weight, self.norm_out_bias, self.eps
        )
        o = F.linear(o, self.p_out_weight, self.p_out_bias)
        g = torch.sigmoid(F.linear(z_n, self.g_out_weight, self.g_out_bias))
        out = o * g
        return out if add is None else out + add


def trimul_torch(x, direction="outgoing", mask=None, *, residual=None, **params):
    """Triangle multiplicative update in stock PyTorch.

    ``x`` is ``[*, N, N, C_z]`` and ``mask`` is an optional boolean
    ``[*, N, N]`` (``True`` = keep). ``params`` are the arguments of
    :class:`TrimulStages`. A ``residual`` is added to the update.
    """
    return compute_update(TorchStages(**params), x, direction, mask, residual)
