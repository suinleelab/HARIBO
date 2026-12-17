"""HARIBO: Harnessing AI co-scientist priors Robustly Into Bayesian Optimization.

The prior is one extra feature of the BO surrogate; its unpenalized coefficient w_pi is the
learned trust (exploit / ignore / invert), refit from the labels every round.
"""
from .data import Task, load_prior, load_task, load_tasks
from .loop import run_curve, run_task
from .methods import METHODS, score
from .surrogate import haribo_fit

__version__ = "1.0.0"
__all__ = ["Task", "load_task", "load_tasks", "load_prior", "run_curve", "run_task",
           "score", "METHODS", "haribo_fit"]
