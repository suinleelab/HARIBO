"""Scripted stand-in for the LLM (CPU smoke test of the agent harnesses; never used for results)."""
import json
import random
import re

from haribo.llm import Usage


class FakeLLM:
    model, tag, is_api = "fake", "fake", False

    def __init__(self, seed=0):
        self.usage, self.rng = Usage(), random.Random(seed)
        self._genes = None

    def genes(self):
        if self._genes is None:
            import glob
            import os
            import pandas as pd
            here = os.path.dirname(os.path.abspath(__file__))
            fs = glob.glob(os.path.join(here, "..", "raw", "gene", "ground_truth_*.csv"))
            self._genes = sorted(set().union(*[set(pd.read_csv(f, index_col=0).index) for f in fs[:3]]))
        return self._genes

    def chat(self, prompt, system=None, max_tokens=None, temperature=None, usage=None):
        for u in (self.usage, usage):
            if u is not None:
                u.add(len(prompt) // 4, 50)
        r = self.rng
        if "Generate a shorter list" in prompt:
            return ", ".join(r.sample(self.genes(), 20))
        tools = re.findall(r"^- ([A-Za-z ]+): (<[^>]+>)", prompt, re.M)
        if tools and prompt.count("Tool results") < 2 and r.random() < 0.8:
            calls = []
            for name, arg in r.sample(tools, min(len(tools), 3)):
                calls.append(f"{name}: {self.arg(arg, prompt)}")
            return "1. Reflection: thinking\n2. Research Plan: plan\n3. Tool Calls:\n" + "\n".join(calls) + \
                   "\n4. Solution: Pending\nAnswer: Pending"
        if "genome-wide CRISPR" in prompt:
            return "1. Reflection: r\n2. Research Plan: p\n3. Tool Calls: None\n4. Solution: " + \
                   ", ".join(f"{i + 1}. {g}" for i, g in enumerate(r.sample(self.genes(), 140)))
        if "Deep mutational scan" in prompt:
            pool = re.search(r"Candidate pool \(\d+[^\n]*\n(.*?)\n", prompt).group(1).split(", ")
            return "Tool Calls: None\nAnswer:\n" + "\n".join(r.sample(pool, min(len(pool), 15)))
        if "Antibody developability" in prompt:
            ids = re.findall(r"^(Ab\d{4})", prompt, re.M)
            return "Tool Calls: None\nAnswer:\n" + "\n".join(r.sample(ids, min(len(ids), 8)))
        if "hyperparameter optimization" in prompt:
            k = int(re.search(r"Propose (\d+) NEW", prompt).group(1))
            cfg = lambda: {"batch_size": r.randint(16, 512), "learning_rate": 10 ** r.uniform(-4, -1),  # noqa
                           "momentum": r.uniform(0.1, 0.99), "weight_decay": 10 ** r.uniform(-5, -1),
                           "num_layers": r.randint(1, 5), "max_units": r.randint(64, 1024),
                           "max_dropout": r.uniform(0, 1)}
            return "Tool Calls: None\nAnswer: " + json.dumps([cfg() for _ in range(k)])
        return "nothing"

    def arg(self, a, prompt):
        r = self.rng
        if a == "<N>":
            return str(r.randint(5, 30))
        if a == "<gene>":
            return r.choice(["STAT1", "IRF1", "JAK1", "IL2RA", "CD28"])
        if a == "<variant>":
            m = re.findall(r"\b([A-Z]\d{1,4}[A-Z])\b", prompt)
            return r.choice(m) if m else "A1V"
        if a == "<position number>":
            m = re.findall(r"\b[A-Z](\d{1,4})[A-Z]\b", prompt)
            return r.choice(m) if m else "10"
        if a == "<id>":
            return r.choice(re.findall(r"\bAb\d{4}\b", prompt) or ["Ab0001"])
        if a == "<config id>":
            return f"C{r.randint(0, 1999):04d}"
        if a == "<hyperparameter name>":
            return r.choice(["learning_rate", "batch_size", "momentum"])
        return "x"
