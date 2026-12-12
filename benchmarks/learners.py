"""LightGBM configuration and actual tree counts for benchmark workers."""

import sys
from contextlib import contextmanager
from functools import wraps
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


def estimator(task, seed, trees):
    cls = lgb.LGBMClassifier if task == "classification" else lgb.LGBMRegressor
    return cls(
        n_estimators=trees, n_jobs=1, random_state=seed, **parameters(task, seed)
    )


def peak_rss_bytes():
    value = getrusage(RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


@contextmanager
def tree_counts():
    """Count trees before early stopping truncates the returned model."""
    fitted = []

    def monitor(train):
        @wraps(train)
        def fit(*args, callbacks=None, **kwargs):
            maximum = 0

            def count(env):
                nonlocal maximum
                maximum = max(maximum, env.model.num_trees())

            count.order = -1
            model = train(*args, callbacks=[count, *(callbacks or ())], **kwargs)
            fitted.append(max(maximum, model.num_trees()))
            return model

        return fit

    with (
        patch.object(lgb, "train", monitor(lgb.train)),
        patch.object(lgb.sklearn, "train", monitor(lgb.sklearn.train)),
    ):
        yield fitted
