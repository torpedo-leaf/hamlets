"""Adapter registry and seam exports for Hamlets."""

from __future__ import annotations

from collections.abc import Iterable

from hamlets.adapters.base import (
    FocusProvider,
    FocusRequest,
    GenericAdapter,
    RegistryEntry,
    RepoConventions,
)
from hamlets.adapters.sglang import AttentionFactoryEntry, SGLangAdapter

VALID_ADAPTER_NAMES: tuple[str, ...] = ("auto", "sglang", "generic")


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
    raise ValueError(
        f"Unknown adapter: {name!r} (expected 'auto', 'sglang', or 'generic')"
    )


def resolve_adapter_for_paths(
    name: str,
    paths: Iterable[str],
    *,
    extra_model_dirs: tuple[str, ...] = (),
    extra_attn_registries: tuple[str, ...] = (),
) -> RepoConventions:
    if name == "auto":
        root_prefix = SGLangAdapter.detect_root_prefix(
            paths,
            extra_model_dirs=extra_model_dirs,
            extra_attn_registries=extra_attn_registries,
        )
        if root_prefix is not None:
            return SGLangAdapter(
                extra_model_dirs=extra_model_dirs,
                extra_attn_registries=extra_attn_registries,
                root_prefix=root_prefix,
            )
        return GenericAdapter()
    return create_adapter(
        name,
        extra_model_dirs=extra_model_dirs,
        extra_attn_registries=extra_attn_registries,
    )


__all__ = [
    "AttentionFactoryEntry",
    "FocusProvider",
    "FocusRequest",
    "GenericAdapter",
    "RegistryEntry",
    "RepoConventions",
    "SGLangAdapter",
    "VALID_ADAPTER_NAMES",
    "create_adapter",
    "resolve_adapter_for_paths",
]
