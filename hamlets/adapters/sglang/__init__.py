"""SGLang adapter package (repository conventions + 4-subsystem Focus analyzers)."""

from hamlets.adapters.sglang.adapter import AttentionFactoryEntry, SGLangAdapter
from hamlets.adapters.sglang.focus import analyze_sglang_focus

__all__ = ["AttentionFactoryEntry", "SGLangAdapter", "analyze_sglang_focus"]
