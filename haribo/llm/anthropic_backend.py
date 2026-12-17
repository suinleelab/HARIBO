"""Claude backend (Anthropic Messages API).

Current Claude models (Sonnet 5 / 5.5, Opus 5 / 5.5, ...) take adaptive thinking with an
`output_config.effort` level, reject sampling parameters, and share `max_tokens` between
thinking and the visible answer, so the budget must cover both. Requests are streamed so a
long thinking turn cannot hit the HTTP timeout.

A safety-classifier refusal comes back as HTTP 200 with stop_reason == "refusal". It is
raised as `Refused` rather than retried on another model: a prior must come from exactly one
model, and a silently substituted fallback would break that provenance.
"""
import os
import time

import anthropic

from .base import Refused

# Models that take sampling parameters (temperature) -- everything newer rejects them.
SAMPLING_OK = ("claude-3", "claude-sonnet-4-5", "claude-haiku-4-5", "claude-opus-4-5",
               "claude-sonnet-4-6", "claude-opus-4-6")
# Models without adaptive thinking.
NO_ADAPTIVE = ("claude-3", "claude-haiku-4-5", "claude-sonnet-4-5", "claude-opus-4-5")


class AnthropicBackend:
    def __init__(self, model, effort="high", max_tokens=32000, temperature=None,
                 retries=3, timeout=900):
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.retries = retries
        self.client = anthropic.Anthropic(timeout=timeout, max_retries=8)

    def complete(self, prompt, system=None, max_tokens=None, temperature=None):
        """Returns (text, input_tokens, output_tokens). Raises Refused."""
        req = {"model": self.model, "max_tokens": max_tokens or self.max_tokens,
               "messages": [{"role": "user", "content": prompt}]}
        if system:
            req["system"] = system
        if not self.model.startswith(NO_ADAPTIVE):
            req["thinking"] = {"type": "adaptive"}
            req["output_config"] = {"effort": self.effort}
        t = temperature if temperature is not None else self.temperature
        if t is not None and self.model.startswith(SAMPLING_OK):
            req["temperature"] = t
        tin = tout = 0
        for attempt in range(self.retries):
            with self.client.messages.stream(**req) as stream:
                msg = stream.get_final_message()
            tin += msg.usage.input_tokens
            tout += msg.usage.output_tokens
            if msg.stop_reason == "refusal":
                cat = getattr(getattr(msg, "stop_details", None), "category", None)
                print(f"  [refusal] {self.model} declined (category={cat}), "
                      f"attempt {attempt + 1}/{self.retries}", flush=True)
                time.sleep(3)
                continue
            text = "".join(b.text for b in msg.content if b.type == "text")
            if not text and msg.stop_reason == "max_tokens":
                print(f"  [empty] thinking used all max_tokens={req['max_tokens']}; "
                      "raise max_tokens or lower effort", flush=True)
            return text, tin, tout
        raise Refused(f"{self.model} declined {self.retries} times", tin, tout)


def has_credentials():
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
