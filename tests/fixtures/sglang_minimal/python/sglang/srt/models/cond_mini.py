import os


class CondMiniModel:
    def __init__(self, config):
        self.config = config


if os.getenv("ENABLE_COND_MINI"):
    EntryClass = CondMiniModel
