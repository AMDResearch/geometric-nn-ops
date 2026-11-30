# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0

"""pytest-only helpers that need Triton.

Kept apart from ``utils`` so tests that don't use Triton can import that
without it.
"""

import contextlib

import pytest

from geometric_nn_ops_torch.triangle._kernels import dot_precision
from testutil.precision import fast_reduced_precision_dot


@contextlib.contextmanager
def require_reduced_precision_dot():
    """Skip if no reduced-precision fp32 dot is available.

    If one is, assume it is fast. This is so that we can test reduced-precision
    numerics even on systems where it's not necessarily fast.
    """
    mode = dot_precision.resolve(
        dot_precision.TF32, dot_precision._allowed_dot_precisions()
    )
    if mode == dot_precision.IEEE:
        pytest.skip("no reduced-precision fp32 dot on this target")
    with fast_reduced_precision_dot(True):
        yield
