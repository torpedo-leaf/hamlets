"""Adapter registry and seam exports for Hamlets."""

from __future__ import annotations

from hamlets.adapters.base import (
    FocusProvider,
    FocusRequest,
    GenericAdapter,
    RegistryEntry,
    RepoConventions,
)
from hamlets.adapters.sglang import AttentionFactoryEntry, SGLangAdapter


def create_adapter(
    name: str = "sglang",
    *,
    extra_model_dirs: tuple[str, ...] = (),
    extra_attn_registries: tuple[str, ...] = (),
) -> RepoConventions:
    if name == "sglang":
        return SGLangAdapter(
            extra_model_dirs=extra_model_dirs,
            extra_attn_registries=extra_attn_registries,
        )
    if name == "generic":
        return GenericAdapter()
    raise ValueError(f"Unknown adapter: {name!r} (expected 'sglang' or 'generic')")


__all__ = [
    "AttentionFactoryEntry",
    "FocusProvider",
    "FocusRequest",
    "GenericAdapter",
    "RegistryEntry",
    "RepoConventions",
    "SGLangAdapter",
    "create_adapter",
]
