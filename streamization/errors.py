"""Exceptions raised by streamization."""
from __future__ import annotations


class StreamizationError(Exception):
    """Base class for all streamization errors."""


class UnsupportedOpError(StreamizationError):
    """An op in the graph cannot be streamed along the time axis."""

    def __init__(self, node: str, reason: str):
        self.node = node
        self.reason = reason
        super().__init__(f"node '{node}': {reason}")


class AxisTrackingError(StreamizationError):
    """The position of the time axis could not be tracked through a node."""

    def __init__(self, node: str, reason: str):
        self.node = node
        self.reason = reason
        super().__init__(f"node '{node}': {reason}")


class AlignmentError(StreamizationError):
    """Inputs of a multi-input node have incompatible frame rates."""

    def __init__(self, node: str, reason: str):
        self.node = node
        self.reason = reason
        super().__init__(f"node '{node}': {reason}")


class StaleResultError(StreamizationError):
    """A tensor that streamize() computed with has changed since: the result would stream the old values."""

    def __init__(self, node: str, reason: str):
        self.node = node
        self.reason = reason
        super().__init__(f"node '{node}': {reason}")
