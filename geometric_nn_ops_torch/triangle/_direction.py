# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared triangle multiplication direction validation."""

DIRECTIONS = ("outgoing", "incoming")


def is_outgoing(direction: str) -> bool:
    """Validate ``direction`` and reduce it to the combine's orientation."""
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
    return direction == "outgoing"
