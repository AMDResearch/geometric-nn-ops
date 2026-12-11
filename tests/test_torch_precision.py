# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests for reading torch's fp32 matmul precision setting."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from geometric_nn_ops_torch import _torch_precision
from testutil.precision import torch_matmul_precision


@pytest.mark.parametrize("precision", ["ieee", "tf32"])
def test_follows_the_torch_setting(precision):
    with torch_matmul_precision(precision):
        assert _torch_precision.torch_fp32_precision() == precision


def test_reads_ieee_when_torch_has_no_setting():
    """torch reports "none" until something is set, which is full precision."""
    unset = SimpleNamespace(
        backends=SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace(fp32_precision="none"))
        )
    )
    with mock.patch.object(_torch_precision, "torch", unset):
        assert _torch_precision.torch_fp32_precision() == "ieee"


@pytest.mark.parametrize(("allow_tf32", "expected"), [(True, "tf32"), (False, "ieee")])
def test_reads_allow_tf32_on_torch_without_fp32_precision(allow_tf32, expected):
    """torch before 2.9 has only ``matmul.allow_tf32``. Stubbing the module is
    the only way to reach that branch on a newer torch."""
    legacy = SimpleNamespace(
        backends=SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=allow_tf32))
        )
    )
    with mock.patch.object(_torch_precision, "torch", legacy):
        assert _torch_precision.torch_fp32_precision() == expected


def test_reading_the_torch_setting_leaves_the_legacy_getters_working():
    """Reading must not break a caller still using the legacy getters. Only
    writing trips torch's mixed-API check."""
    with torch_matmul_precision("ieee"):
        assert _torch_precision.torch_fp32_precision() == "ieee"
        assert torch.get_float32_matmul_precision() == "highest"
        assert torch.backends.cuda.matmul.allow_tf32 is False
