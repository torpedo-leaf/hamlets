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
    fallback_paths: Iterable[str] | None = None,
    extra_model_dirs: tuple[str, ...] = (),
    extra_attn_registries: tuple[str, ...] = (),
) -> RepoConventions:
    path_list = list(paths)
    fallback_list = list(fallback_paths) if fallback_paths is not None else path_list
    if name == "auto":
        # Determine framework identity across fallback (e.g. base U head), but pick the
        # active root prefix from `paths` first so cross-root migrations keep each side accurate.
        own_prefix = SGLangAdapter.detect_root_prefix(
            path_list,
            extra_model_dirs=extra_model_dirs,
            extra_attn_registries=extra_attn_registries,
        )
        fallback_prefix = (
            own_prefix
            if own_prefix is not None
            else SGLangAdapter.detect_root_prefix(
                fallback_list,
                extra_model_dirs=extra_model_dirs,
                extra_attn_registries=extra_attn_registries,
            )
        )
        if fallback_prefix is not None:
            return SGLangAdapter(
                extra_model_dirs=extra_model_dirs,
                extra_attn_registries=extra_attn_registries,
                root_prefix=own_prefix or fallback_prefix,
            )
        return GenericAdapter()
    if name == "sglang":
        own_prefix = SGLangAdapter.detect_root_prefix(
            path_list,
            extra_model_dirs=extra_model_dirs,
            extra_attn_registries=extra_attn_registries,
        )
        fallback_prefix = (
            own_prefix
            if own_prefix is not None
            else SGLangAdapter.detect_root_prefix(
                fallback_list,
                extra_model_dirs=extra_model_dirs,
                extra_attn_registries=extra_attn_registries,
            )
        )
        return SGLangAdapter(
            extra_model_dirs=extra_model_dirs,
            extra_attn_registries=extra_attn_registries,
            root_prefix=own_prefix or fallback_prefix or "python/sglang/srt",
        )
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
