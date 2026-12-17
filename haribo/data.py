"""Tasks, priors and agent streams on disk.

Layout under the repo root (override with $HARIBO_ROOT or the `root=` argument):

  data/<domain>/<task>.npz          one closed-loop task
      Xp        float32 [n, d]   candidate features phi (PCA-50; z-scored on load)
      y         float32 [n]      measured outcome (higher is better)
      is_hit    bool    [n]      evaluation target only, never used for scoring
      names     str     [n]      gene symbol / mutant / antibody id
      batch     int              per-round batch (gene: 128; otherwise n // 20)
      prior_esm float32 [n]      (protein, antibody) foundation-model prior
      ...                        domain extras (is_ess, heavy, light, task text, ...)

  priors/<domain>/<source>/<task>.json   an AI co-scientist prior, elicited once
      {"kind": "nomination", "nominated": [gene, ...]}   sparse list (gene)
      {"kind": "dense", "values": [float, ...]}          one score per candidate
      plus "model", "usage" {requests, input_tokens, output_tokens}

  agents/<domain>/<model>/<task>.json    a re-querying closed-loop agent run (baseline)
      {"rounds": [[candidate index, ...], ...], "curve": [...], "usage": {...}}
"""
import glob
import json
import os
from dataclasses import dataclass, field

import numpy as np

from .methods import zs

DOMAINS = ("gene", "protein", "antibody")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def root_dir(root=None):
    return root or os.environ.get("HARIBO_ROOT", REPO)


def batch_for(n, bfrac=20, floor=4):
    """Protein/antibody batch: a fixed fraction of the pool, so ten rounds screen n/2."""
    return max(floor, n // bfrac)


@dataclass
class Task:
    name: str
    domain: str
    Xp: np.ndarray
    y: np.ndarray
    is_hit: np.ndarray
    names: list
    batch: int
    extra: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.y)

    @property
    def n_hit(self):
        return int(self.is_hit.sum())

    def eligible(self, min_hits=5, min_rounds=3):
        """Paper filter: at least five hits and a pool that holds three batches."""
        return self.n_hit >= min_hits and self.n >= min_rounds * self.batch


def task_path(domain, name, root=None):
    return os.path.join(root_dir(root), "data", domain, f"{name}.npz")


def list_tasks(domain, root=None):
    return sorted(os.path.basename(f)[:-4]
                  for f in glob.glob(os.path.join(root_dir(root), "data", domain, "*.npz")))


def load_task(domain, name, root=None):
    """Load one task. Gene hits exclude CEGv2 core-essentials."""
    z = np.load(task_path(domain, name, root), allow_pickle=False)
    y = np.asarray(z["y"], np.float32)
    is_hit = np.asarray(z["is_hit"]).astype(bool)
    n = len(y)
    batch = int(z["batch"]) if "batch" in z else batch_for(n)
    extra = {k: z[k] for k in z.files if k not in ("Xp", "y", "is_hit", "names", "batch")}
    names = [str(s) for s in z["names"]] if "names" in z else [str(i) for i in range(n)]
    return Task(name, domain, zs(np.asarray(z["Xp"], np.float32)), y, is_hit, names, batch,
                extra)


def load_tasks(domain, root=None, eligible_only=True, names=None, **kw):
    out = []
    for nm in (names or list_tasks(domain, root)):
        t = load_task(domain, nm, root, **kw)
        if not eligible_only or t.eligible():
            out.append(t)
    return out


# ------------------------------------------------------------------ priors
def prior_path(domain, source, name, root=None):
    return os.path.join(root_dir(root), "priors", domain, source, f"{name}.json")


def list_prior_sources(domain, root=None):
    d = os.path.join(root_dir(root), "priors", domain)
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


def has_prior(task, source, root=None):
    return f"prior_{source}" in task.extra or os.path.exists(
        prior_path(task.domain, source, task.name, root))


def raw_prior(task, source, root=None):
    """The prior as stored (before standardization).

    source: "esm" (or any `prior_<source>` array inside the task file), or the name of a
            directory under priors/<domain>/ (e.g. "qwen2.5-32b", "sonnet-5").
    A nomination prior is 1 for a nominated gene and 0 elsewhere.
    """
    if f"prior_{source}" in task.extra:
        return np.nan_to_num(np.asarray(task.extra[f"prior_{source}"], np.float32))
    rec = json.load(open(prior_path(task.domain, source, task.name, root)))
    if rec["kind"] == "dense":
        v = np.asarray([np.nan if x is None else x for x in rec["values"]], np.float32)
        if len(v) != task.n:
            raise ValueError(f"{source}/{task.name}: {len(v)} values for {task.n} candidates")
        return np.nan_to_num(v)
    nominated = set(rec["nominated"])
    return np.array([g in nominated for g in task.names], np.float32)


def load_prior(task, source, root=None, adversarial=False):
    """Standardized prior ready for the loop; `adversarial` flips its sign (the -ESM stress)."""
    p = zs(raw_prior(task, source, root))
    return -p if adversarial else p


def save_prior(domain, source, name, rec, root=None):
    p = prior_path(domain, source, name, root)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(rec, open(p, "w"))
    return p


# ------------------------------------------------------------------ agent runs
def agent_path(domain, model, name, root=None):
    return os.path.join(root_dir(root), "agents", domain, model, f"{name}.json")


def load_agent(domain, model, name, root=None):
    p = agent_path(domain, model, name, root)
    return json.load(open(p)) if os.path.exists(p) else None


def save_agent(domain, model, name, rec, root=None):
    p = agent_path(domain, model, name, root)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(rec, open(p, "w"))
    return p


def agent_curve(task, rec):
    """Cumulative hit recall of everything the agent has proposed by each round."""
    taken, out = set(), []
    for batch in rec["rounds"]:
        taken.update(int(i) for i in batch)
        out.append(float(task.is_hit[list(taken)].sum()) / task.n_hit if taken else 0.0)
    return out
