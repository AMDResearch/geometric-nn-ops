# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Pure-torch implementations.

These may be optimized, but are constrained to eager pytorch execution. We may
use them when other optimized implementations are not available (including
because they haven't been written yet) or when eager execution is actually
faster on a given input.
"""
