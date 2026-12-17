"""The closed loop: propose a batch, measure it, refit, repeat.

Rounds here are measurement rounds. The prior is computed once, before round one, and only
the surrogate is refit each round. The metric is cumulative hit recall after each round.
"""
import numpy as np

from .methods import score


def run_curve(Xp, prior, y, is_hit, method, batch, rounds=10, seed=0, n_hit=None,
              c=0.7, alpha=0.5):
    """Recall after every round for one (method, seed) -> list of length `rounds`."""
    n = len(y)
    n_hit = int(is_hit.sum()) if n_hit is None else n_hit
    rng = np.random.default_rng(seed)
    sel = np.zeros(n, bool)
    rec = []
    for r in range(rounds):
        cand = np.where(~sel)[0]
        obs = np.where(sel)[0]
        if len(cand) == 0:
            rec.append(rec[-1] if rec else 0.0)
            continue
        s = score(method, Xp, prior, obs, cand, y, rng, batch, r, rounds, c=c, alpha=alpha)
        pick = cand[np.argsort(s + rng.normal(0, 1e-9, len(cand)))[::-1][:batch]]
        sel[pick] = True
        rec.append(int(is_hit[np.where(sel)[0]].sum()) / n_hit)
    return rec


def run_task(task, prior, method, seeds=range(20), rounds=10, **kw):
    """Mean recall curve over seeds for one task (a `haribo.data.Task`)."""
    curves = [run_curve(task.Xp, prior, task.y, task.is_hit, method, task.batch,
                        rounds=rounds, seed=s, n_hit=task.n_hit, **kw) for s in seeds]
    return np.mean(curves, axis=0)

