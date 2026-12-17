"""Acquisition scores for HARIBO and every prior-augmented BO baseline.

All methods share one surrogate, one loop and one cold start convention, and differ only in
how the prior's weight is set:

  bo           no prior; ridge surrogate mean on phi (random in round one)
  prior        the prior alone (the "agent arm" / "FM arm")
  blend        fixed 50/50 blend of standardized surrogate mean and prior
  pibo         piBO (Hvarfner+ 2022): prior weight decays with the round, beta/t
  bopro        BOPrO (Souza+ 2021): prior weight decays with data, n0/(n0+|obs|)
  lgbo         LLM-guided BO (Yuan+ 2026): weight = the model's self-reported confidence c
  lam_learned  blend whose weight is refit from the labels each round (sign-free)
  haribo       ours: prior is a surrogate feature with an unpenalized, learned coefficient

Priors and surrogate means are standardized before being combined.
"""
import numpy as np
from sklearn.model_selection import KFold

from .surrogate import haribo_fit, make_ridge, ridge_predict

METHODS = ["bo", "prior", "blend", "pibo", "bopro", "lgbo", "lam_learned", "haribo"]


def zs(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-9)


def cold_start(prior_c, rng, batch, alpha):
    """Round one: the top `alpha * batch` candidates by prior, the rest uniformly at random.

    alpha = 1/2 is the design that identifies w_pi fastest (paper Eq. 4).
    """
    s = rng.normal(0, 1, len(prior_c))
    k = int(round(alpha * batch))
    top = np.argsort(prior_c)[::-1][:k]
    s[top] = 1e6 + prior_c[top]
    return s


def _oof_mu(Xp, y, obs, folds=5):
    """Out-of-fold ridge prediction on observed rows (for lam_learned), plus a full fit."""
    k = min(folds, max(2, len(obs) // 8))
    mu = np.empty(len(obs))
    for tr, te in KFold(n_splits=k, shuffle=True, random_state=0).split(obs):
        m = make_ridge().fit(Xp[obs][tr], y[obs][tr])
        mu[te] = m.predict(Xp[obs][te])
    return mu, make_ridge().fit(Xp[obs], y[obs])


def score(method, Xp, prior, obs, cand, y, rng, batch, r, rounds, c=0.7, alpha=0.5):
    """Acquisition score for candidates `cand` at round `r` (0-indexed)."""
    cold = len(obs) < batch

    def bo_mean():
        return np.zeros(len(cand)) if cold else ridge_predict(Xp, y, obs, cand)

    if method == "prior":
        return prior[cand]
    if method == "bo":
        return rng.normal(0, 1, len(cand)) if cold else ridge_predict(Xp, y, obs, cand)
    if method == "blend":
        return 0.5 * zs(bo_mean()) + 0.5 * zs(prior[cand])
    if method == "pibo":
        return zs(bo_mean()) + (float(rounds) / (r + 1)) * zs(prior[cand])
    if method == "bopro":
        n0 = float(batch)
        return zs(bo_mean()) + n0 / (n0 + len(obs)) * zs(prior[cand])
    if method == "lgbo":
        return zs(bo_mean()) + c * zs(prior[cand])
    if method in ("haribo", "lam_learned"):
        if cold:
            return cold_start(prior[cand], rng, batch, alpha)
        if method == "haribo":
            return haribo_fit(Xp, prior, obs, cand, y)[0]
        mo, full = _oof_mu(Xp, y, obs)
        A = np.column_stack([np.ones(len(obs)), zs(mo), zs(prior[obs])])
        w, *_ = np.linalg.lstsq(A, y[obs], rcond=None)
        return w[1] * zs(full.predict(Xp[cand])) + w[2] * zs(prior[cand])
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


__all__ = ["METHODS", "score", "zs", "cold_start"]
