"""Serving backend adapters."""

from inferbench.adapters.base import BackendAdapter
from inferbench.adapters.vllm import VllmAdapter

__all__ = ["BackendAdapter", "VllmAdapter"]
