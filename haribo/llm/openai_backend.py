"""OpenAI-compatible backend: a local vLLM server (Qwen) or the OpenAI API.

Several servers can be given (comma-separated base URLs) to spread parallel requests; they
are used round-robin. Hybrid-reasoning models such as Qwen3 emit <think> blocks by default;
`disable_thinking` turns that off through the chat template, and any leaked block is
stripped so it never reaches a parser.
"""
import itertools
import re
import threading

from openai import OpenAI


class OpenAICompatBackend:
    def __init__(self, model, base_url=None, api_key="EMPTY", temperature=0.5,
                 max_tokens=2000, disable_thinking=False, extra_body=None, timeout=900):
        urls = [u.strip() for u in (base_url or "").split(",") if u.strip()] or [None]
        self.clients = [OpenAI(base_url=u, api_key=api_key, timeout=timeout, max_retries=3)
                        for u in urls]
        self._rr = itertools.cycle(range(len(self.clients)))
        self._lock = threading.Lock()
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_body = dict(extra_body or {})
        if disable_thinking:
            self.extra_body["chat_template_kwargs"] = {"enable_thinking": False}

    def _client(self):
        with self._lock:
            return self.clients[next(self._rr)]

    def complete(self, prompt, system=None, max_tokens=None, temperature=None):
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
        r = self._client().chat.completions.create(
            model=self.model, messages=msgs,
            max_tokens=max_tokens or self.max_tokens,
            temperature=self.temperature if temperature is None else temperature,
            extra_body=self.extra_body or None)
        text = r.choices[0].message.content or ""
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        u = r.usage
        return text, (u.prompt_tokens if u else 0), (u.completion_tokens if u else 0)

    def ping(self):
        for c in self.clients:
            c.models.list()
