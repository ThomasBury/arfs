"""M01 acceptance tests B1-B4: pipeline reproducibility contract."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Callable, NamedTuple

import joblib
import lightgbm
import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from arfs.feature_selection import (
    BoostAGroota,
    CardinalityThreshold,
    CollinearityThreshold,
    GrootCV,
    LassoFeatureSelection,
    Leshy,
    MinRedundancyMaxRelevance,
    MissingValueThreshold,
    StepwiseFeatureSelection,
    UniqueValuesThreshold,
    VariableImportance,
)
from arfs.preprocessing import (
    IntervalToMidpoint,
    OrdinalEncoderPandas,
    PatsyTransformer,
    TreeDiscretizer,
    TreeGrouper,
)

N_A, N_B = 100, 200
N = N_A + N_B
LGB_PARAMS = {"num_threads": 1, "seed": 0}


# --------------------------------------------------------------------------- data
def _tiny_weights():
    """Full weight on the first N_A rows, almost none on the rest."""
    return np.r_[np.ones(N_A), np.full(N_B, 1e-6)]


def _noise_target(rng):
    return pd.Series(rng.normal(size=N), name="y")


def _switch():
    """y follows x1 on the first N_A rows and x2 (more strongly) on the rest."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(N, 4)), columns=["x1", "x2", "x3", "x4"])
    signal = np.where(np.arange(N) < N_A, 2.0 * X["x1"], 3.0 * X["x2"])
    y = pd.Series(signal + 0.1 * rng.normal(size=N), name="y")
    return X, y, _tiny_weights()


def _missing():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"x0": rng.normal(size=N), "m": rng.normal(size=N)})
    X["m"] = X["m"].where(np.arange(N) < N_A)  # missing only on low-weight rows
    return X, _noise_target(rng), _tiny_weights()


def _unique():
    rng = np.random.default_rng(2)
    X = pd.DataFrame(
        {
            "x0": rng.normal(size=N),
            "const": np.ones(N),
            "x1": rng.integers(0, 5, N).astype(float),
        }
    )
    return X, _noise_target(rng), rng.uniform(0.5, 2.0, N)


def _cardinality():
    rng = np.random.default_rng(3)
    X = pd.DataFrame(
        {
            "x0": rng.normal(size=N),
            "low": rng.choice(list("abc"), N),
            "high": [f"id{i}" for i in range(N)],
        }
    )
    return X, _noise_target(rng), rng.uniform(0.5, 2.0, N)


def _collinear():
    """a and b are collinear on the high-weight rows only."""
    rng = np.random.default_rng(4)
    a = rng.normal(size=N)
    b = np.r_[a[:N_A] + 0.05 * rng.normal(size=N_A), rng.normal(size=N_B)]
    c = rng.normal(size=N)
    X = pd.DataFrame({"a": a, "b": b, "c": c})
    y = pd.Series(a + c + 0.1 * rng.normal(size=N), name="y")
    return X, y, _tiny_weights()


def _ordinal():
    rng = np.random.default_rng(5)
    X = pd.DataFrame({"x0": rng.normal(size=N), "c": rng.choice(list("abc"), N)})
    return X, _noise_target(rng), rng.uniform(0.5, 2.0, N)


def _grouper():
    """The level pattern driving y differs between high- and low-weight rows."""
    rng = np.random.default_rng(6)
    levels = [f"l{i}" for i in range(10)]
    idx = rng.integers(0, 10, N)
    X = pd.DataFrame(
        {
            "c1": pd.Categorical([levels[i] for i in idx], categories=levels),
            "c2": pd.Categorical(rng.choice(list("pqrs"), N)),
        }
    )
    signal = np.where(np.arange(N) < N_A, 10.0 * (idx < 5), 10.0 * (idx % 2 == 0))
    y = pd.Series(signal + 0.1 * rng.normal(size=N), name="y")
    return X, y, _tiny_weights()


def _interval():
    rng = np.random.default_rng(7)
    x = rng.normal(size=N).clip(-5, 5)
    X = pd.DataFrame(
        {"iv": pd.cut(x, bins=[-6.0, -1.0, 0.0, 1.0, 6.0]), "x0": rng.normal(size=N)}
    )
    return X, _noise_target(rng), rng.uniform(0.5, 2.0, N)


# -------------------------------------------------------------------------- cases
def _lgbm():
    return lightgbm.LGBMRegressor(n_estimators=25, n_jobs=1, random_state=0, verbose=-1)


class Case(NamedTuple):
    make: Callable
    data: Callable
    weighted: bool = True  # fit accepts sample_weight
    sensitive: bool = False  # data chosen so that weights change the fit
    random: bool = False  # step has a random state


CASES = {
    "MissingValueThreshold": Case(
        lambda: MissingValueThreshold(threshold=0.2), _missing
    ),
    "UniqueValuesThreshold": Case(lambda: UniqueValuesThreshold(threshold=1), _unique),
    "CardinalityThreshold": Case(
        lambda: CardinalityThreshold(threshold=50), _cardinality
    ),
    "CollinearityThreshold": Case(
        lambda: CollinearityThreshold(threshold=0.8, n_jobs=1),
        _collinear,
        sensitive=True,
    ),
    "VariableImportance": Case(
        lambda: VariableImportance(threshold=0.9, lgb_kwargs=dict(LGB_PARAMS)),
        _switch,
        sensitive=True,
        random=True,
    ),
    "MinRedundancyMaxRelevance": Case(
        lambda: MinRedundancyMaxRelevance(
            n_features_to_select=1,
            n_jobs=1,
            show_progress=False,
            sample_size=250,
            random_state=0,
        ),
        _switch,
        sensitive=True,
        random=True,
    ),
    "Leshy": Case(
        lambda: Leshy(_lgbm(), max_iter=20, random_state=0),
        _switch,
        sensitive=True,
        random=True,
    ),
    "BoostAGroota": Case(
        lambda: BoostAGroota(_lgbm(), iters=3, max_rounds=5, random_state=0),
        _switch,
        sensitive=True,
        random=True,
    ),
    "GrootCV": Case(
        lambda: GrootCV(
            objective="rmse", n_folds=3, n_iter=2, n_jobs=1, random_state=0
        ),
        _switch,
        sensitive=True,
        random=True,
    ),
    "LassoFeatureSelection": Case(
        lambda: LassoFeatureSelection(n_iterations=5, n_jobs=1),
        _switch,
        sensitive=True,
    ),
    "StepwiseFeatureSelection": Case(StepwiseFeatureSelection, _switch, sensitive=True),
    "OrdinalEncoderPandas": Case(OrdinalEncoderPandas, _ordinal, weighted=False),
    "TreeDiscretizer": Case(
        lambda: TreeDiscretizer(n_bins=4, boost_params=dict(LGB_PARAMS)),
        _switch,
        sensitive=True,
        random=True,
    ),
    "TreeGrouper": Case(
        lambda: TreeGrouper(n_groups=3, boost_params=dict(LGB_PARAMS)),
        _grouper,
        sensitive=True,
        random=True,
    ),
    "IntervalToMidpoint": Case(
        lambda: IntervalToMidpoint(cols=["iv"]), _interval, weighted=False
    ),
    "PatsyTransformer": Case(
        lambda: PatsyTransformer(formula="x1 + x2 + x1:x2"), _switch, weighted=False
    ),
}
RANDOM_CASES = [name for name, case in CASES.items() if case.random]


# ------------------------------------------------------------------------ helpers
def _as_frame(out):
    return out if isinstance(out, pd.DataFrame) else pd.DataFrame(np.asarray(out))


def _outputs(est, X):
    """(support or None, transform output as DataFrame) of a fitted step or pipeline."""
    step = est[-1] if isinstance(est, Pipeline) else est
    support = step.get_support() if hasattr(step, "get_support") else None
    return support, _as_frame(est.transform(X))


def _assert_same(a, b, exact=True):
    (support_a, frame_a), (support_b, frame_b) = a, b
    if support_a is not None or support_b is not None:
        np.testing.assert_array_equal(support_a, support_b)
    pd.testing.assert_frame_equal(frame_a, frame_b, check_exact=exact)


def _differs(a, b):
    try:
        _assert_same(a, b, exact=False)
    except AssertionError:
        return True
    return False


def _params_repr(est):
    return {k: repr(v) for k, v in est.get_params(deep=False).items()}


def _fingerprint(est, X):
    support, frame = _outputs(est, X)
    payload = frame.to_csv() + repr(None if support is None else support.tolist())
    return hashlib.sha256(payload.encode()).hexdigest()


def _process_fingerprints(directory, result_file):
    """Entry point for the fresh-process test: fit, then dump or load and compare."""
    result = {}
    for name in RANDOM_CASES:
        case = CASES[name]
        X, y, _ = case.data()
        pipe = Pipeline([("step", case.make())])
        pipe.fit(X, y)
        entry = {"fit": _fingerprint(pipe, X)}
        path = Path(directory) / f"{name}.joblib"
        if path.exists():
            entry["loaded"] = _fingerprint(joblib.load(path), X)
        else:
            joblib.dump(pipe, path)
        result[name] = entry
    Path(result_file).write_text(json.dumps(result))


# -------------------------------------------------------------------------- B1
@pytest.mark.parametrize("name", list(CASES))
def test_clone_and_params_round_trip(name):
    est = CASES[name].make()
    params = est.get_params(deep=False)

    cloned = clone(est)
    assert type(cloned) is type(est)
    assert _params_repr(cloned) == _params_repr(est)

    assert est.set_params(**params) is est
    assert _params_repr(est) == {k: repr(v) for k, v in params.items()}
    other = clone(CASES[name].make()).set_params(**params)
    assert _params_repr(other) == _params_repr(est)


# -------------------------------------------------------------------------- B2
@pytest.mark.parametrize("name", list(CASES))
def test_pandas_output_columns_equal_feature_names_out(name):
    case = CASES[name]
    X, y, _ = case.data()
    pipe = Pipeline([("step", case.make())]).set_output(transform="pandas")
    pipe.fit(X, y)
    out = pipe.transform(X)
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == list(pipe.named_steps["step"].get_feature_names_out())


# -------------------------------------------------------------------------- B3
@pytest.mark.parametrize("name", list(CASES))
def test_metadata_routing_of_sample_weight(name):
    case = CASES[name]
    X, y, w = case.data()
    with sklearn.config_context(enable_metadata_routing=True):
        step = case.make()
        if case.weighted:
            step.set_fit_request(sample_weight=True)
            pipe = Pipeline([("step", step)])
        else:
            model = DummyRegressor().set_fit_request(sample_weight=True)
            pipe = Pipeline([("step", step), ("model", model)])
        pipe.fit(X, y, sample_weight=w)

        direct = case.make()
        if case.weighted:
            direct.fit(X, y, sample_weight=w)
        else:
            direct.fit(X, y)
        routed = _outputs(pipe.named_steps["step"], X)
        _assert_same(routed, _outputs(direct, X))

        if not case.weighted:
            np.testing.assert_allclose(
                np.ravel(pipe.named_steps["model"].constant_),
                [np.average(y, weights=w)],
            )
        if case.sensitive:
            unweighted = case.make()
            unweighted.fit(X, y)
            assert _differs(routed, _outputs(unweighted, X))


# -------------------------------------------------------------------------- B4
@pytest.mark.parametrize("name", RANDOM_CASES)
def test_same_seed_reproduces_fit_and_joblib_round_trip(name, tmp_path):
    case = CASES[name]
    X, y, _ = case.data()

    first, second = case.make(), case.make()
    first.fit(X, y)
    second.fit(X, y)
    _assert_same(_outputs(first, X), _outputs(second, X))

    pipe = Pipeline([("step", case.make())])
    pipe.fit(X, y)
    path = tmp_path / "pipeline.joblib"
    joblib.dump(pipe, path)
    loaded = joblib.load(path)
    pd.testing.assert_frame_equal(
        _as_frame(loaded.transform(X)), _as_frame(pipe.transform(X)), check_exact=True
    )


def test_fresh_processes_reproduce_fits_and_loaded_pipelines(tmp_path):
    runner = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('arfs_pipeline_contract', sys.argv[1])\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules[spec.name] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "mod._process_fingerprints(sys.argv[2], sys.argv[3])\n"
    )
    results = []
    for run in range(2):
        result_file = tmp_path / f"run{run}.json"
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                runner,
                str(Path(__file__).resolve()),
                str(tmp_path),
                str(result_file),
            ],
            capture_output=True,
            check=False,
            text=True,
            timeout=900,
        )
        assert proc.returncode == 0, proc.stderr[-4000:]
        results.append(json.loads(result_file.read_text()))

    first, second = results
    assert set(first) == set(second) == set(RANDOM_CASES)
    for name in RANDOM_CASES:
        assert second[name]["fit"] == first[name]["fit"], name
        assert second[name]["loaded"] == first[name]["fit"], name
