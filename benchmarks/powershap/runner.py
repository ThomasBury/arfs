"""Run PowerShap in the isolated benchmark environment."""

import json
import sys
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from powershap import PowerShap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learners import TREE_BUDGET, estimator, peak_rss_bytes, tree_counts


class FixedFolds:
    def __init__(self, folds):
        self.folds = folds

    def split(self, X, y=None, groups=None):
        return iter(
            (np.asarray(train), np.asarray(valid)) for train, valid in self.folds
        )


def main():
    request = json.load(sys.stdin)
    task, seed = request["task"], request["seed"]
    X = pd.DataFrame(request["data"], columns=request["columns"])
    y = np.asarray(request["target"])
    np.random.seed(seed)
    iterations = 12
    selection = PowerShap(
        model=estimator(task, seed, TREE_BUDGET // iterations),
        automatic=False,
        power_iterations=iterations,
        cv=FixedFolds(request["folds"]),
        show_progress=False,
    )
    with redirect_stdout(sys.stderr), tree_counts() as counts:
        started = perf_counter()
        selection.fit(X, y)
        elapsed = perf_counter() - started
    json.dump(
        {
            "selected": X.columns[selection.get_support()].tolist(),
            "wall_seconds": elapsed,
            "peak_rss_bytes": peak_rss_bytes(),
            "trees_fitted": sum(counts),
            "packages": {
                name: version(name)
                for name in ("powershap", "shap", "numpy", "lightgbm", "scikit-learn")
            },
            "python": sys.version,
        },
        sys.stdout,
    )


if __name__ == "__main__":
    main()
