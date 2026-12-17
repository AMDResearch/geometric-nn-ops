# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests for triangle_multiplicative_update_, the in-place inference variant.

test_trimul.py tests the core logic through the functional implementations.
Here, we check in-place entrypoint and that the chunked and unchunked paths
produce identical output.
"""

import functools

import pytest
import torch

triton = pytest.importorskip("triton")
# ruff: noqa: E402

from geometric_nn_ops_torch.triangle import triangle_multiplicative_update_
from geometric_nn_ops_torch.triangle._kernels.trimul import TritonStages
from geometric_nn_ops_torch.triangle._torch.trimul import TorchStages
from geometric_nn_ops_torch.triangle._trimul_chunked import (
    _COL,
    _ROW,
    _IncomingChunks,
    _OutgoingChunks,
    add_update_,
)
from testutil import assert_equal, cast_tree
from testutil.metrics import TRIMUL_TOL
from testutil.precision import torch_matmul_precision
from testutil.trimul import (
    assert_forward_agrees_with_oracle,
    make_pair_input,
    make_projection_biases,
    make_weights,
)
from utils import DIRECTIONS_PARAM, DTYPE_PRECISION_PARAM, requires_gpu

# The two implementations of the in-place update. The public op picks one.
IMPLEMENTATION_PARAM = pytest.mark.parametrize(
    "stages", [TorchStages, TritonStages], ids=["torch", "triton"]
)


def make_case(batch, n, device, dtype, *, c_z=32, c_hidden=16, seed=0):
    """Inputs with projection biases. The default hidden width is narrower
    than ``c_z``, so a channel slice in the wrong place cannot line up by
    accident."""
    weights = make_weights(c_z, c_hidden, device, dtype, seed=seed) | (
        make_projection_biases(c_z, c_hidden, device, dtype, seed=seed + 1)
    )
    x, mask = make_pair_input(batch, n, c_z, device, dtype, seed=seed + 2)
    return x, mask, weights


def run_inplace(stages, x, mask, weights, direction, chunk_size):
    """The in-place update with ``stages`` on a copy of ``x``."""
    out = x.detach().clone()
    with torch.no_grad():
        add_update_(stages(**weights), out, direction, mask, chunk_size)
    return out


def inplace(stages, chunk_size):
    """The in-place update as an ``impl`` for
    ``assert_forward_agrees_with_oracle`` with ``adds_input=True``."""

    def impl(x, direction, mask, **weights):
        return run_inplace(stages, x, mask, weights, direction, chunk_size)

    return impl


# Absolute tolerance in each compute dtype. Ops see differently shaped inputs
# chunked and unchunked and may accumulate in a different order, so the results
# differ by rounding that scales with the absolute value of the intermediate
# values. In fp32 we've seen up to 2e-6. In bf16 and fp16 rounding the output
# hides it and we haven't seen any actual diffs, but allow two units in the last
# place at the largest intermediate values (|x| up to about 4).
_CHUNKING_ATOL = {
    torch.float32: 1e-5,
    torch.bfloat16: 2 * 2**-7 * 4,
    torch.float16: 2 * 2**-10 * 4,
}


def assert_matches_unchunked(chunked, unchunked, compute_dtype):
    torch.testing.assert_close(
        chunked, unchunked, rtol=0, atol=_CHUNKING_ATOL[compute_dtype]
    )


def assert_chunked_matches_unchunked(
    stages, x, mask, weights, direction, chunk_size, compute_dtype=None
):
    """``compute_dtype`` defaults to the dtype of ``x``."""
    unchunked = run_inplace(stages, x, mask, weights, direction, chunk_size=None)
    chunked = run_inplace(stages, x, mask, weights, direction, chunk_size)
    assert_matches_unchunked(chunked, unchunked, compute_dtype or x.dtype)


def run_public(x, mask, weights, direction, chunk_size):
    """The public in-place op on a copy of ``x``, checking it returns that
    copy."""
    out = x.detach().clone()
    with torch.no_grad():
        result = triangle_multiplicative_update_(
            out, direction, mask, **weights, chunk_size=chunk_size
        )
    assert result is out
    return out


@requires_gpu
@IMPLEMENTATION_PARAM
@DIRECTIONS_PARAM
@DTYPE_PRECISION_PARAM
def test_matches_oracle(stages, direction, dtype, precision):
    """Unchunked in-place vs oracle. Other tests check chunked output is identical."""
    x, mask, weights = make_case(1, 32, "cuda", dtype, seed=3)
    with torch_matmul_precision(precision):
        assert_forward_agrees_with_oracle(
            x,
            mask,
            weights,
            direction,
            impl=inplace(stages, chunk_size=None),
            adds_input=True,
            precision=precision,
            label=f"{direction}/{dtype}/{precision}",
        )


@requires_gpu
@IMPLEMENTATION_PARAM
@DIRECTIONS_PARAM
def test_autocast(stages, direction):
    x, mask, weights = make_case(1, 12, "cuda", torch.float32, seed=9)

    def impl(x, direction, mask, **weights):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = run_inplace(stages, x, mask, weights, direction, chunk_size=None)
        assert out.dtype == torch.float32
        return out

    assert_forward_agrees_with_oracle(
        x,
        mask,
        weights,
        direction,
        impl=impl,
        adds_input=True,
        tol=TRIMUL_TOL[torch.bfloat16, "ieee"],
        label=direction,
    )


# The Triton linear kernels tile rows by up to 128 and channels by up to 64,
# and the chunked path calls them on ``chunk_size * N`` rows at a time. These
# shapes put the rows per call below, across and on multiples of a tile, and
# the channels within one tile and across several, with a partial last tile.
# (batch, N, C_z, C_hidden).
CHUNKED_SHAPES = [
    pytest.param((), 9, 32, 16, id="N9"),
    pytest.param((2,), 16, 32, 16, id="batched_N16"),
    pytest.param((2, 3), 12, 32, 16, id="5D_N12"),
    pytest.param((), 21, 96, 80, id="N21_C96"),
]


@functools.cache
def _unchunked_case(stages, direction, batch, n, c_z, c_hidden):
    """Inputs and the unchunked result, computed once for all chunk sizes."""
    x, mask, weights = make_case(
        batch, n, "cuda", torch.float32, c_z=c_z, c_hidden=c_hidden, seed=15
    )
    return (
        x,
        mask,
        weights,
        run_inplace(stages, x, mask, weights, direction, chunk_size=None),
    )


CHUNK_SIZES = {
    "one": lambda n: 1,
    # Leaves a one-column chunk just before the midpoint, where outgoing
    # switches to its copies of the bottom half.
    "below_midpoint": lambda n: (n + 1) // 2 - 1,
    "midpoint": lambda n: (n + 1) // 2,
    "whole": lambda n: n,
}


@requires_gpu
@IMPLEMENTATION_PARAM
@DIRECTIONS_PARAM
@pytest.mark.parametrize(("batch", "n", "c_z", "c_hidden"), CHUNKED_SHAPES)
@pytest.mark.parametrize("chunk", list(CHUNK_SIZES))
def test_chunked_matches_unchunked(stages, direction, batch, n, c_z, c_hidden, chunk):
    """In fp32; test_chunked_matches_unchunked_low_precision covers the other
    dtypes."""
    x, mask, weights, unchunked = _unchunked_case(
        stages, direction, batch, n, c_z, c_hidden
    )
    chunked = run_inplace(
        stages, x, mask, weights, direction, chunk_size=CHUNK_SIZES[chunk](n)
    )
    assert_matches_unchunked(chunked, unchunked, torch.float32)


def _mask_variant(mask, kind):
    if kind == "none":
        return None
    if kind == "all_masked":
        return torch.zeros_like(mask)
    if kind == "leading_broadcast":
        return mask[0]
    rows, cols = {
        "row_broadcast": (1, None),
        "col_broadcast": (None, 1),
        "scalar": (1, 1),
    }[kind]
    return mask[0, :rows, :cols]


@requires_gpu
@IMPLEMENTATION_PARAM
@DIRECTIONS_PARAM
@pytest.mark.parametrize(
    "mask_kind",
    [
        "none",
        "all_masked",
        "leading_broadcast",
        "row_broadcast",
        "col_broadcast",
        "scalar",
    ],
)
def test_chunked_matches_unchunked_masks(stages, direction, mask_kind):
    """Masks that are absent, all false, or broadcast over leading or pair
    dims, which the chunked path has to expand before slicing them."""
    x, mask, weights = make_case((2,), 12, "cuda", torch.float32, seed=5)
    mask = _mask_variant(mask, mask_kind)
    assert_chunked_matches_unchunked(stages, x, mask, weights, direction, chunk_size=5)


@requires_gpu
@IMPLEMENTATION_PARAM
@DIRECTIONS_PARAM
def test_chunked_matches_unchunked_under_autocast(stages, direction):
    """fp32 inputs under bf16 autocast, where the chunked path's own combine
    matmul runs in bf16."""
    x, mask, weights = make_case(1, 12, "cuda", torch.float32, seed=8)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert_chunked_matches_unchunked(
            stages,
            x,
            mask,
            weights,
            direction,
            chunk_size=5,
            compute_dtype=torch.bfloat16,
        )


@requires_gpu
@IMPLEMENTATION_PARAM
@DIRECTIONS_PARAM
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_chunked_matches_unchunked_low_precision(stages, direction, dtype):
    """Inputs in ``dtype``, which the chunked path's own buffers (``a`` and,
    for outgoing, the copies of ``x``) take."""
    x, mask, weights = make_case(1, 12, "cuda", dtype, seed=8)
    assert_chunked_matches_unchunked(stages, x, mask, weights, direction, chunk_size=5)


@requires_gpu
@IMPLEMENTATION_PARAM
@DIRECTIONS_PARAM
def test_chunked_bf16_parameters_under_fp32_autocast(stages, direction):
    """fp32 inputs with bf16 parameters under fp32 autocast, as OpenFold3 runs
    the confidence head of a bf16 model."""
    x, mask, weights = make_case(1, 12, "cuda", torch.float32, seed=8)
    bf16_weights = cast_tree(weights, torch.bfloat16, requires_grad=False)
    with torch.autocast("cuda", dtype=torch.float32):
        assert_chunked_matches_unchunked(
            stages, x, mask, bf16_weights, direction, chunk_size=5
        )


@pytest.mark.parametrize("chunk_size", [None, 2])
@pytest.mark.parametrize(
    "which", ["input", "weights"], ids=["input_requires_grad", "weights_require_grad"]
)
def test_rejects_autograd(which, chunk_size):
    """It overwrites ``x`` and has no backward, so it must not run where
    autograd would record it. ``x`` is left untouched."""
    x, mask, weights = make_case(1, 6, "cpu", torch.float32, seed=9)
    if which == "input":
        x.requires_grad_()
    else:
        weights["p_in_weight"].requires_grad_()
    before = x.detach().clone()

    with pytest.raises(RuntimeError, match="no backward"):
        triangle_multiplicative_update_(
            x, "outgoing", mask, **weights, chunk_size=chunk_size
        )

    assert_equal(x.detach(), before)


@DIRECTIONS_PARAM
@pytest.mark.parametrize("chunk_size", [None, 1, 2])
def test_rejects_overlapping_input(direction, chunk_size):
    """An ``x`` expanded along a pair dim has columns sharing memory. A
    one-column chunk is too narrow for the write itself to notice, and every
    write would land in all of them. It must be rejected without performing any
    updates."""
    x, mask, weights = make_case((), 6, "cpu", torch.float32, seed=9)
    expanded = x[:, :1].expand_as(x)
    before = x.clone()

    with torch.no_grad(), pytest.raises(ValueError, match="stride-0"):
        triangle_multiplicative_update_(
            expanded, direction, mask, **weights, chunk_size=chunk_size
        )

    assert_equal(x, before)


@requires_gpu
@pytest.mark.parametrize(
    "no_backward", [torch.no_grad, torch.inference_mode], ids=["no_grad", "inference"]
)
def test_no_grad_modes_accept_parameters(no_backward):
    """Parameters keep ``requires_grad`` in a model, which is fine wherever no
    graph is recorded, and changes nothing about the result."""
    x, mask, weights = make_case(1, 12, "cuda", torch.float32, seed=9)
    expected = run_public(x, mask, weights, "outgoing", chunk_size=2)
    weights = cast_tree(weights, torch.float32, requires_grad=True)
    with no_backward():
        triangle_multiplicative_update_(x, "outgoing", mask, **weights, chunk_size=2)
    assert_equal(x, expected)


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_rejects_nonpositive_chunk_size(chunk_size):
    x, mask, weights = make_case(1, 6, "cpu", torch.float32, seed=9)
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        triangle_multiplicative_update_(
            x, "outgoing", mask, **weights, chunk_size=chunk_size
        )


@DIRECTIONS_PARAM
@pytest.mark.parametrize("chunk_size", [None, 2])
def test_cpu(direction, chunk_size):
    """The public op on CPU, where it takes the torch implementation."""
    x, mask, weights = make_case(1, 6, "cpu", torch.float32, seed=9)

    def impl(x, direction, mask, **weights):
        return run_public(x, mask, weights, direction, chunk_size)

    assert_forward_agrees_with_oracle(
        x, mask, weights, direction, impl=impl, adds_input=True, label=direction
    )


# How much the chunk iterator tests add into each yielded columns chunk.
_WRITTEN = 1000.0


@DIRECTIONS_PARAM
@pytest.mark.parametrize("n", [1, 6, 7])
@pytest.mark.parametrize("chunk_size", [1, 2, 4, 16])
@pytest.mark.parametrize("contiguous", [True, False], ids=["contiguous", "strided"])
def test_chunks_yield_the_original_input(direction, n, chunk_size, contiguous):
    """The chunk iterators alone, on CPU: each ``b_input`` is the original
    input even though every earlier ``columns`` chunk has been written, and the
    ``columns`` chunks cover ``x`` exactly once, left to right."""
    generator = torch.Generator().manual_seed(n)
    base = torch.randn(2, n, n, 3, generator=generator, dtype=torch.float64)
    x = base if contiguous else base.transpose(_ROW, _COL)
    original = x.clone()
    outgoing = direction == "outgoing"
    chunks = (_OutgoingChunks if outgoing else _IncomingChunks)(x, None, chunk_size)

    start = 0
    for columns, b_input, _ in chunks:
        length = columns.shape[_COL]
        if outgoing:
            expected = original.narrow(_ROW, start, length).transpose(_ROW, _COL)
        else:
            expected = original.narrow(_COL, start, length)
        assert_equal(b_input, expected, msg=f"b_input at column {start}")
        columns.add_(_WRITTEN)
        start += length

    assert start == n
    assert_equal(x, original + _WRITTEN)


def peak_bytes_above_baseline(fn) -> int:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline


@requires_gpu
@IMPLEMENTATION_PARAM
@DIRECTIONS_PARAM
def test_chunking_bounds_peak_memory(stages, direction):
    """With small chunks, the memory beyond ``x`` approaches ``a`` (the size of
    ``x`` here, as ``C_hidden == C_z``) plus, for outgoing, the copies of half
    of ``x``. Unchunked, it is several times ``x``."""
    n, c = 32, 16
    weights = make_weights(c, c, "cuda", torch.float32, seed=11)
    x, mask = make_pair_input((), n, c, "cuda", torch.float32, seed=12)
    x_bytes = x.numel() * x.element_size()

    def run(chunk_size):
        add_update_(stages(**weights), x, direction, mask, chunk_size)

    with torch.no_grad():
        # The first call also allocates one-time state such as the BLAS
        # workspace.
        run(None)
        unchunked = peak_bytes_above_baseline(lambda: run(None)) / x_bytes
        chunked = peak_bytes_above_baseline(lambda: run(n // 16)) / x_bytes

    bound = 2.25 if direction == "outgoing" else 1.75
    assert chunked < bound, f"chunked peak {chunked:.2f}x x, unchunked {unchunked:.2f}x"
    assert unchunked > 2 * chunked, (
        f"chunking saved little: {chunked:.2f}x x vs {unchunked:.2f}x unchunked"
    )
