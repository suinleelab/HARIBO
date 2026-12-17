"""Ridge surrogate and the HARIBO partial-ridge fit.

The BO surrogate is a ridge regression on the candidate features phi. Its penalty is chosen
every round by efficient leave-one-out CV over a log grid on [1e0, 1e5] (sklearn RidgeCV).

HARIBO adds the prior pi as one more column whose coefficient is NOT penalized. Since ridge is
linear in the response, for any gamma the fit is

    y_hat(x) = ridge(y | phi)(x) + gamma * (pi(x) - ridge(pi | phi)(x)),

with both ridge fits sharing the penalty selected for the y-fit. `gamma` is the learned trust
w_pi (Prop. 1): positive -> exploit, ~0 -> ignore, negative -> invert. It is estimated by
regressing the y-residual on the pi-residual, as in the paper's code.
"""
import numpy as np
from sklearn.linear_model import Ridge, RidgeCV

CV_GRID = np.logspace(0, 5, 11)


def make_ridge():
    return RidgeCV(alphas=CV_GRID)


def ridge_predict(Xp, y, obs, cand):
    """No-prior surrogate mean on `cand`, fit on the observed rows `obs`."""
    return make_ridge().fit(Xp[obs], y[obs]).predict(Xp[cand])


def haribo_fit(Xp, prior, obs, cand, y):
    """Score `cand` with the features penalized and the prior's coefficient free.

    Returns (scores, gamma).
    """
    my = make_ridge().fit(Xp[obs], y[obs])
    mp = Ridge(alpha=float(my.alpha_)).fit(Xp[obs], prior[obs])
    y_res = y[obs] - my.predict(Xp[obs])
    pi_res = prior[obs] - mp.predict(Xp[obs])
    v = float(pi_res @ pi_res)
    gamma = float(pi_res @ y_res) / v if v > 1e-12 else 0.0
    return my.predict(Xp[cand]) + gamma * (prior[cand] - mp.predict(Xp[cand])), gamma
