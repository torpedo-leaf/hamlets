from enum import IntEnum, auto


class SpeculativeAlgorithm(IntEnum):
    NONE = auto()
    EAGLE = auto()
    EAGLE3 = auto()
    NGRAM = auto()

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
