"""LightGBM configuration and actual tree counts for benchmark workers."""

import sys
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from unittest.mock import patch

import lightgbm as lgb

TREE_BUDGET = 96


def objective(task):
    return {
        "classification": "binary",
        "regression": "regression",
        "poisson": "poisson",
    }[task]


def parameters(task, seed):
    return {
        "objective": objective(task),
        "num_leaves": 7,
        "max_depth": 3,
        "min_data_in_leaf": 3,
        "min_data_in_bin": 1,
        "num_threads": 1,
        "verbosity": -1,
        "seed": seed,
    }


def default_parameters(task, seed):
    """The settings GrootCV passes to LightGBM by default, on one thread."""
    return {
        "objective": objective(task),
        "num_threads": 1,
        "verbosity": -1,
        "seed": seed,
    }


def estimator(task, seed, trees, params=None):
    cls = lgb.LGBMClassifier if task == "classification" else lgb.LGBMRegressor
    params = parameters(task, seed) if params is None else params
    return cls(n_estimators=trees, n_jobs=1, random_state=seed, **params)


def peak_rss_bytes():
    if sys.platform == "linux":
        # Linux's getrusage high-water mark can carry over from before exec.
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
        raise RuntimeError("Linux did not report VmHWM for the benchmark worker.")
    value = getrusage(RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


@contextmanager
def tree_counts(*, fixed_rounds=False, training_shapes=None):
    """Count fitted trees and optionally enforce the supplied boosting-round limit."""
    fitted = []
    early_stopping_callback = type(lgb.early_stopping(1, verbose=False))

    def monitor(train):
        @wraps(train)
        def fit(*args, callbacks=None, **kwargs):
            maximum = 0
            if training_shapes is not None:
                train_set = args[1] if len(args) > 1 else kwargs["train_set"]
                training_shapes.add(train_set.data.shape)

            def count(env):
                nonlocal maximum
                maximum = max(maximum, env.model.num_trees())

            count.order = -1
            active_callbacks = [
                callback
                for callback in callbacks or ()
                if not fixed_rounds or not isinstance(callback, early_stopping_callback)
            ]
            model = train(*args, callbacks=[count, *active_callbacks], **kwargs)
            fitted.append(max(maximum, model.num_trees()))
            return model

        return fit

    with (
        patch.object(lgb, "train", monitor(lgb.train)),
        patch.object(lgb.sklearn, "train", monitor(lgb.sklearn.train)),
    ):
        yield fitted
