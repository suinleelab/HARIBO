"""Backend-independent pieces: the refusal exception and usage accounting."""
import threading


class Refused(Exception):
    """The model declined the request. Callers must exclude the task, not random-fill it."""

    def __init__(self, msg, input_tokens=0, output_tokens=0):
        super().__init__(msg)
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class Usage:
    """Thread-safe request/token counter, written into every prior and agent record."""

    def __init__(self):
        self._lock = threading.Lock()
        self.requests = self.input_tokens = self.output_tokens = self.refusals = 0

    def add(self, tin, tout, refused=False):
        with self._lock:
            self.requests += 1
            self.input_tokens += tin
            self.output_tokens += tout
            self.refusals += int(refused)

    def as_dict(self):
        return {"requests": self.requests, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "refusals": self.refusals}

    def snapshot(self):
        return dict(self.as_dict())


def diff(after, before):
    return {k: after[k] - before.get(k, 0) for k in after}
