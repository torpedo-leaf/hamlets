def register_attention_backend(name):
    def dec(fn):
        return fn

    return dec


@register_attention_backend("mini")
def create_mini_backend(runner):
    from sglang.srt.layers.attention.mini_backend import MiniBackend

    return MiniBackend(runner)
