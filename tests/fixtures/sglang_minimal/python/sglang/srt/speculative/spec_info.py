from enum import IntEnum, auto

from sglang.srt.speculative.spec_registry import _RESERVED_ALIASES


class SpeculativeAlgorithm(IntEnum):
    NONE = auto()
    EAGLE = auto()
    EAGLE3 = auto()
    NGRAM = auto()

    @classmethod
    def from_string(cls, name):
        if name is None:
            return cls.NONE
        upper = name.upper()
        try:
            return cls[upper]
        except KeyError:
            pass
        if upper in _RESERVED_ALIASES:
            return cls.EAGLE
        raise ValueError(f"Unknown speculative algorithm: {name}")

    def is_none(self):
        return self == SpeculativeAlgorithm.NONE

    def is_eagle(self):
        return self in (SpeculativeAlgorithm.EAGLE, SpeculativeAlgorithm.EAGLE3)

    def is_ngram(self):
        return self == SpeculativeAlgorithm.NGRAM

    def create_worker(self, server_args):
        if self.is_ngram():
            from sglang.srt.speculative.workers import MiniNgramWorker

            return MiniNgramWorker
        if self.is_eagle():
            from sglang.srt.speculative.workers import MiniEagleWorker

            return MiniEagleWorker
        return None
