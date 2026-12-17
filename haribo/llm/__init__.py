"""One interface over every co-scientist model the paper uses.

    llm = make_llm("qwen2.5-32b", base_url="http://localhost:8001/v1")
    llm = make_llm("sonnet-5")                       # needs ANTHROPIC_API_KEY
    text = llm.chat(prompt, system=None, usage=per_task_usage)

`model` is a preset name below or a raw model id. Raw ids starting with "claude" go to the
Anthropic API, "gpt-"/"o<digit>" to the OpenAI API, anything else to an OpenAI-compatible
server (vLLM) at --base-url / $HARIBO_VLLM_URL (default http://localhost:8000/v1).
"""
import os
import re

from .base import Refused, Usage

PRESETS = {
    # open models served by vLLM (scripts/serve_vllm.sh)
    "qwen2.5-7b":  dict(backend="vllm", model="Qwen/Qwen2.5-7B-Instruct"),
    "qwen2.5-32b": dict(backend="vllm", model="Qwen/Qwen2.5-32B-Instruct"),
    "qwen3-8b":    dict(backend="vllm", model="Qwen/Qwen3-8B", disable_thinking=True),
    "qwen3-32b":   dict(backend="vllm", model="Qwen/Qwen3-32B", disable_thinking=True),
    # Claude (Anthropic API)
    "sonnet-5":    dict(backend="anthropic", model="claude-sonnet-5"),
    "sonnet-5.5":  dict(backend="anthropic", model="claude-sonnet-5-5"),
    "opus-5":      dict(backend="anthropic", model="claude-opus-5"),
    "opus-5.5":    dict(backend="anthropic", model="claude-opus-5-5"),
    "haiku-4.5":   dict(backend="anthropic", model="claude-haiku-4-5"),
}


def resolve(model):
    if model in PRESETS:
        return dict(PRESETS[model])
    if model.startswith("claude"):
        return dict(backend="anthropic", model=model)
    if model.startswith("gpt-") or re.match(r"o\d", model):
        return dict(backend="openai", model=model)
    return dict(backend="vllm", model=model)


def tag_of(model):
    """Directory-safe name for priors/<domain>/<tag>/ ("Qwen/Qwen2.5-7B-Instruct" -> ...)."""
    return model if model in PRESETS else re.sub(r"[^A-Za-z0-9._-]+", "_", model.split("/")[-1]).lower()


class LLM:
    def __init__(self, backend, model, tag):
        self.backend = backend
        self.model = model
        self.tag = tag
        self.usage = Usage()

    def chat(self, prompt, system=None, max_tokens=None, temperature=None, usage=None):
        """Text of one request. Raises `Refused` when the model declines."""
        try:
            text, tin, tout = self.backend.complete(prompt, system=system,
                                                    max_tokens=max_tokens,
                                                    temperature=temperature)
        except Refused as e:
            for u in (self.usage, usage):
                if u is not None:
                    u.add(e.input_tokens, e.output_tokens, refused=True)
            raise
        for u in (self.usage, usage):
            if u is not None:
                u.add(tin, tout)
        return text

    @property
    def is_api(self):
        return not hasattr(self.backend, "ping")


def make_llm(model, base_url=None, temperature=None, max_tokens=None, effort=None,
             disable_thinking=None):
    cfg = resolve(model)
    kind = cfg.pop("backend")
    mid = cfg.pop("model")
    if kind == "anthropic":
        from .anthropic_backend import AnthropicBackend
        be = AnthropicBackend(mid, effort=effort or os.environ.get("HARIBO_EFFORT", "high"),
                              max_tokens=max_tokens or 32000, temperature=temperature)
    else:
        from .openai_backend import OpenAICompatBackend
        if kind == "openai":
            url, key = base_url, os.environ.get("OPENAI_API_KEY")
        else:
            url = base_url or os.environ.get("HARIBO_VLLM_URL", "http://localhost:8000/v1")
            key = os.environ.get("VLLM_API_KEY", "EMPTY")
        dt = cfg.get("disable_thinking", False) if disable_thinking is None else disable_thinking
        be = OpenAICompatBackend(mid, base_url=url, api_key=key,
                                 temperature=0.5 if temperature is None else temperature,
                                 max_tokens=max_tokens or 2000, disable_thinking=dt)
    return LLM(be, mid, tag_of(model))


__all__ = ["make_llm", "LLM", "PRESETS", "Refused", "Usage", "tag_of", "resolve"]
