"""An haribo.llm.LLM whose backend spreads requests over several OpenAI-compatible (vLLM)
servers: a comma-separated $HARIBO_VLLM_URL, or else one URL per line in the file
$HARIBO_ENDPOINTS (default common/pool/endpoints.txt), re-read as servers come and go.

    export HARIBO_VLLM_URL=http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1
    from pool_llm import make_llm_any
    llm = make_llm_any("qwen2.5-32b", "pool")      # or a normal --base_url / preset

A request that hits a dead or vanished server is retried on another one; with no server up the
request waits (up to `wait_s`) instead of failing, so jobs survive the pool losing a GPU.
"""
import itertools
import os
import re
import sys
import threading
import time

from openai import (APIConnectionError, APITimeoutError, InternalServerError, NotFoundError,
                    OpenAI)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
from haribo.llm import LLM, make_llm, resolve, tag_of  # noqa: E402

ENDPOINTS = os.environ.get("HARIBO_ENDPOINTS") or os.path.join(HERE, "pool", "endpoints.txt")
RETRYABLE = (APIConnectionError, APITimeoutError, InternalServerError, NotFoundError)


class PoolBackend:
    def __init__(self, model, temperature=0.5, max_tokens=2000, disable_thinking=False,
                 wait_s=3 * 86400, timeout=1800):
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if disable_thinking else None
        self.wait_s, self.timeout = wait_s, timeout
        self._lock = threading.Lock()
        self._clients, self._bad, self._urls, self._read = {}, {}, [], 0.0
        self._rr = itertools.count()

    def urls(self):
        with self._lock:
            if time.time() - self._read > 10:
                env = os.environ.get("HARIBO_VLLM_URL", "")
                if env:
                    self._urls = [u.strip() for u in env.split(",") if u.strip()]
                else:
                    try:
                        self._urls = [l.strip() for l in open(ENDPOINTS) if l.strip()]
                    except FileNotFoundError:
                        self._urls = []
                self._read = time.time()
            now = time.time()
            return [u for u in self._urls if self._bad.get(u, 0) < now]

    def _client(self, url):
        with self._lock:
            if url not in self._clients:
                self._clients[url] = OpenAI(base_url=url, api_key="EMPTY", timeout=self.timeout,
                                            max_retries=0)
            return self._clients[url]

    def complete(self, prompt, system=None, max_tokens=None, temperature=None):
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
        t0 = time.time()
        while True:
            urls = self.urls()
            if urls:
                k = next(self._rr)
                for url in urls[k % len(urls):] + urls[:k % len(urls)]:
                    try:
                        r = self._client(url).chat.completions.create(
                            model=self.model, messages=msgs,
                            max_tokens=max_tokens or self.max_tokens,
                            temperature=self.temperature if temperature is None else temperature,
                            extra_body=self.extra_body)
                    except RETRYABLE:
                        with self._lock:
                            self._bad[url] = time.time() + 60
                            self._read = 0.0
                        continue
                    text = r.choices[0].message.content or ""
                    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
                    u = r.usage
                    return text, (u.prompt_tokens if u else 0), (u.completion_tokens if u else 0)
            if time.time() - t0 > self.wait_s:
                raise RuntimeError("no vLLM server reachable (set HARIBO_VLLM_URL)")
            time.sleep(20)

    def ping(self):          # presence marks the backend as a local server (not an API)
        while not self.urls():
            time.sleep(20)


def make_llm_any(model, base_url=None, **kw):
    if base_url != "pool":
        return make_llm(model, base_url=base_url, **kw)
    cfg = resolve(model)
    mid = cfg["model"]
    be = PoolBackend(mid, temperature=0.5 if kw.get("temperature") is None else kw["temperature"],
                     max_tokens=kw.get("max_tokens") or 2000,
                     disable_thinking=cfg.get("disable_thinking", False))
    return LLM(be, mid, tag_of(model))
