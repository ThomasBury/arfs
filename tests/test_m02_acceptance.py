"""Independent acceptance tests for milestone M02, criteria A-D.

``test_preserved_*`` guards merged M01 behavior and must pass on the base commit.
``test_new_*`` covers M02 requirements and must fail there, because ``groups``,
``evidence_``, ``exploratory_reasons_`` and the documents do not exist yet.

Shadows are observed through the public ``lightgbm.Dataset`` constructor: every
column is built so that a value identifies its source column and source row. The
checks therefore do not depend on shadow names, column order or container type.
"""

import copy
import inspect
import re
import subprocess
import sys
import warnings
from collections import Counter
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import sklearn
from scipy.stats import binom
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from arfs.feature_selection import GrootCV, Leshy, UniqueValuesThreshold

ROOT = Path(__file__).resolve().parents[1]
MODES = ["leshy", "grootcv"]
N_FOLDS, N_ITER = 3, 2
ALPHA = 0.05
METRICS = [
    "decision",
    "importance",
    "shadow_reference",
    "selection_frequency",
    "p_value",
    "n_resamples",
    "exploratory",
]


# --------------------------------------------------------------------- helpers
def _learner(cls=lgb.LGBMRegressor, **params):
    defaults = {
        "n_estimators": 20,
        "n_jobs": 1,
        "random_state": 0,
        "deterministic": True,
        "verbose": -1,
    }
    return cls(**{**defaults, **params})


def _selector(mode, *, learner=None, lgbm_params=None, **params):
    if mode == "leshy":
        defaults = {"max_iter": 20, "random_state": 0}
        return Leshy(
            _learner() if learner is None else learner, **{**defaults, **params}
        )
    defaults = {
        "objective": "rmse",
        "n_folds": N_FOLDS,
        "n_iter": N_ITER,
        "n_jobs": 1,
        "random_state": 0,
        "lgbm_params": {"deterministic": True, "seed": 0, **(lgbm_params or {})},
    }
    return GrootCV(**{**defaults, **params})


def _fit(estimator, X, y, **fit_params):
    """Fit and return the estimator with the text of its UserWarnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimator.fit(X, y, **fit_params)
    messages = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    return estimator, messages


def _signal_data(seed=0, n=300, n_noise=6):
    """s1 and s2 drive y strongly; the other columns are independent noise."""
    rng = np.random.default_rng(seed)
    names = ["s1", "s2"] + [f"n{i}" for i in range(n_noise)]
    X = pd.DataFrame(rng.normal(size=(n, len(names))), columns=names)
    y = pd.Series(3 * X["s1"] + 2 * X["s2"] + 0.3 * rng.normal(size=n), name="y")
    return X, y


def _units(X, groups):
    """Expected {unit name: members}, ordered by first fitted member."""
    position = {column: i for i, column in enumerate(X.columns)}
    listed = {member for members in groups.values() for member in members}
    units = {
        name: tuple(sorted(members, key=position.__getitem__))
        for name, members in groups.items()
    }
    units.update({c: (c,) for c in X.columns if c not in listed})
    return dict(sorted(units.items(), key=lambda item: position[item[1][0]]))


def _random_groups(seed, columns):
    """Random disjoint groups of one to three columns; some columns stay unlisted."""
    rng = np.random.default_rng(seed)
    left = list(rng.permutation(columns))
    groups = {}
    while left:
        size = int(rng.integers(1, 4))
        chunk, left = [str(c) for c in left[:size]], left[size:]
        if rng.random() < 0.7:
            groups[f"group_{len(groups)}"] = chunk
    return groups


def _by_unit(selector):
    evidence = selector.evidence_
    key = "group" if "group" in evidence.columns else "feature"
    return evidence.set_index(key)


def _check_evidence(selector, X, groups=None, exploratory=False):
    """Check the table against its definitions and against the public support."""
    evidence = selector.evidence_
    assert isinstance(evidence, pd.DataFrame)
    if groups is None:
        assert list(evidence.columns) == ["feature", *METRICS]
        assert list(evidence["feature"]) == list(X.columns)
        members = [(c,) for c in X.columns]
    else:
        units = _units(X, groups)
        assert list(evidence.columns) == ["group", "members", *METRICS]
        assert list(evidence["group"]) == list(units)
        members = list(evidence["members"])
        assert all(type(m) is tuple for m in members)
        assert members == list(units.values())

    assert list(evidence["exploratory"]) == [exploratory] * len(evidence)
    assert bool(selector.exploratory_reasons_) is exploratory

    decision = evidence["decision"].to_numpy()
    importance = evidence["importance"].to_numpy(dtype=float)
    reference = evidence["shadow_reference"].to_numpy(dtype=float)
    frequency = evidence["selection_frequency"].to_numpy(dtype=float)
    resamples = evidence["n_resamples"].to_numpy(dtype=float)
    p_value = evidence["p_value"].to_numpy(dtype=float)
    assert np.isfinite(importance).all() and np.isfinite(reference).all()
    if getattr(selector, "importance", "shap") == "shap":
        assert (importance >= 0).all() and (reference >= 0).all()
    assert ((frequency >= 0) & (frequency <= 1)).all()
    hits = np.rint(frequency * resamples)
    np.testing.assert_allclose(frequency * resamples, hits, rtol=0, atol=1e-9)

    widths = np.array([len(m) for m in members])
    if isinstance(selector, Leshy):
        assert set(decision) <= {"confirmed", "tentative", "rejected"}
        assert ((resamples >= 1) & (resamples <= selector.max_iter)).all()
        np.testing.assert_allclose(
            p_value, binom.sf(hits - 1, resamples, 0.5), rtol=1e-12, atol=0
        )
        confirmed = decision == "confirmed"
        limit = selector.alpha / (resamples if selector.two_step else 1)
        assert (p_value <= limit)[confirmed].all()
        tentative = decision == "tentative"
        assert (importance >= reference)[tentative].all()
        # Equal width and equal window imply the same reference series.
        for key in set(zip(widths, resamples)):
            same = (widths == key[0]) & (resamples == key[1])
            assert np.ptp(reference[same]) <= 1e-12
        kept = confirmed | (tentative & bool(selector.keep_weak))
    else:
        assert np.isnan(p_value).all()
        assert len(set(resamples)) == 1
        kept = (importance > 0) & (importance >= reference)
        assert list(decision) == ["confirmed" if k else "rejected" for k in kept]
        # A strict majority of folds on one side fixes the side of the median.
        assert kept[frequency > 0.5].all()
        assert not kept[frequency < 0.5].any()
        for width in set(widths):
            assert np.ptp(reference[widths == width]) <= 1e-12

    selected = {c for m, k in zip(members, kept) if k for c in m}
    _check_support(selector, X, [c for c in X.columns if c in selected])


def _check_support(selector, X, expected=None):
    support = np.asarray(selector.get_support())
    assert support.dtype == bool and support.shape == (X.shape[1],)
    names = list(X.columns[support])
    assert list(selector.get_feature_names_out()) == names
    selected = list(selector.selected_features_)
    if isinstance(selector, GrootCV) and getattr(selector, "groups", None) is None:
        # selected_features_ keeps its historical order. The transform, support
        # mask, and output names follow fitted input order.
        assert Counter(selected) == Counter(names)
        if names:
            assert list(selector.transform(X).columns) == names
    else:
        assert selected == names
    if expected is not None:
        assert names == expected
    if names:
        # A copy keeps the caller's output configuration unchanged.
        out = copy.deepcopy(selector).set_output(transform="pandas").transform(X)
        assert list(out.columns) == names


# ------------------------------------------------------------- shadow recorder
@pytest.fixture
def recorded(monkeypatch):
    """Copies of the matrices and targets handed to LightGBM."""
    frames = []
    original = lgb.Dataset.__init__

    def spy(self, *args, **kwargs):
        data = args[0] if args else kwargs.get("data")
        if len(getattr(data, "shape", ())) == 2:
            target = args[1] if len(args) > 1 else kwargs.get("label")
            frames.append((data.copy(), np.asarray(target).copy()))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(lgb.Dataset, "__init__", spy)
    return frames


def _coded_data(seed=0, n=120, p=6):
    """Column j holds a permutation of [j * n, (j + 1) * n)."""
    rng = np.random.default_rng(seed)
    codes = np.array([rng.permutation(n) for _ in range(p)])
    X = pd.DataFrame({f"x{j}": (codes[j] + j * n).astype(float) for j in range(p)})
    X["x1"] = X["x1"].astype("int64")
    y = pd.Series((codes[0] + codes[1]) / n + 0.1 * rng.normal(size=n), name="y")
    return X, y, np.argsort(codes, axis=1)


def _decode(data, X, real, row_of_code, check_dtypes):
    """Return the real rows and each shadow's source rows for one matrix."""
    n = len(X)
    sources = {}
    for k in range(data.shape[1]):
        column = data.iloc[:, k] if isinstance(data, pd.DataFrame) else data[:, k]
        values = np.asarray(column, dtype=float).astype(int)
        origin = np.unique(values // n)
        assert len(origin) == 1, "a column mixes values of several features"
        name = X.columns[origin[0]]
        if check_dtypes and isinstance(data, pd.DataFrame):
            assert column.dtype == X[name].dtype
        rows = tuple(row_of_code[origin[0]][values % n].tolist())
        assert len(set(rows)) == len(rows), "rows are resampled, not permuted"
        sources.setdefault(name, []).append(rows)
    for shadows in sources.values():
        assert real in shadows, "an observed column does not match the target rows"
        shadows.remove(real)
        assert real not in shadows, "a shadow equals its source column"
    return real, sources


def _decoded_frames(recorded, X, y, row_of_code, check_dtypes=False):
    row_by_target = {target: row for row, target in enumerate(y)}
    assert len(row_by_target) == len(X), "fixture targets must identify rows uniquely"
    frames = [
        _decode(
            data, X, tuple(row_by_target[v] for v in targets), row_of_code, check_dtypes
        )
        for data, targets in recorded
    ]
    assert frames
    return frames


def test_shadow_recorder_keeps_matrices_with_shared_shadow_draws():
    X, y, row_of_code = _coded_data(n=8, p=2)
    draw = tuple(range(len(X) - 1, -1, -1))
    augmented = np.column_stack([X, X.iloc[list(draw)]])
    frames = _decoded_frames([(augmented, y.to_numpy())], X, y, row_of_code)
    assert frames == [(tuple(range(len(X))), {"x0": [draw], "x1": [draw]})]


def _check_single_draw(frames, *, feature_mode=True):
    """Recover each draw by matching its slices on overlapping input rows."""
    draws = {}
    # Start with the larger training slices so the validation slices overlap.
    for rows, shadows in sorted(frames, key=lambda frame: -len(frame[0])):
        for name, columns in shadows.items():
            assert columns
            if feature_mode:
                assert len(columns) == 1
            slices = [dict(zip(rows, column)) for column in columns]
            if name not in draws:
                draws[name] = slices
                continue
            overlap = sorted(draws[name][0].keys() & slices[0].keys())
            by_overlap = {tuple(part[row] for row in overlap): part for part in slices}
            assert len(by_overlap) == len(slices) == len(draws[name])
            for draw in draws[name]:
                key = tuple(draw[row] for row in overlap)
                assert key in by_overlap, "a shadow copy was redrawn between folds"
                draw.update(by_overlap.pop(key))
    for copies in draws.values():
        for draw in copies:
            assert len(set(draw.values())) == len(draw)
    return draws


# ============================================================ preserved behavior
SIGNATURES = {
    Leshy: [
        ("estimator", inspect.Parameter.empty),
        ("n_estimators", None),
        ("perc", 90),
        ("alpha", 0.05),
        ("importance", "shap"),
        ("two_step", True),
        ("max_iter", 100),
        ("random_state", None),
        ("verbose", 0),
        ("keep_weak", False),
        ("early_stopping_rounds", None),
    ],
    GrootCV: [
        ("objective", None),
        ("cutoff", 1),
        ("n_folds", 5),
        ("folds", None),
        ("n_iter", 5),
        ("silent", True),
        ("rf", False),
        ("n_jobs", 0),
        ("lgbm_params", None),
        ("random_state", 2652124),
        ("max_shap_rows", 2000),
    ],
}


@pytest.mark.parametrize("cls", [Leshy, GrootCV])
def test_preserved_constructor_and_fit_signatures(cls):
    parameters = list(inspect.signature(cls).parameters.values())
    existing = [p for p in parameters if p.name != "groups"]
    assert [(p.name, p.default) for p in existing] == SIGNATURES[cls]
    assert all(p.kind is p.POSITIONAL_OR_KEYWORD for p in existing)

    fit = list(inspect.signature(cls.fit).parameters.values())
    assert [p.name for p in fit] == ["self", "X", "y", "sample_weight"]
    assert fit[-1].default is None


LESHY_BACKENDS = {
    "shap": {},
    "permutation": {"importance": "pimp"},
    "native": {"importance": "native"},
    "single_correction": {"two_step": False},
    "early_stopping": {"early_stopping_rounds": 10},
    "other_learner": {"importance": "native"},
    "multiclass": {},
}


@pytest.mark.parametrize("backend", list(LESHY_BACKENDS))
def test_preserved_leshy_backends_recover_signal_and_repeat(backend):
    X, y = _signal_data()
    learner = _learner()
    if backend == "other_learner":
        learner = RandomForestRegressor(
            n_estimators=20, max_depth=5, n_jobs=1, random_state=0
        )
    elif backend == "multiclass":
        y = pd.Series(pd.qcut(y, 3, labels=False).astype(int), name="y")
        learner = _learner(lgb.LGBMClassifier)

    fits = []
    for _ in range(2):
        selector = _selector("leshy", learner=clone(learner), **LESHY_BACKENDS[backend])
        fits.append(_fit(selector, X, y)[0])
    first, second = fits
    _check_support(first, X)
    assert {"s1", "s2"} <= set(first.selected_features_)
    np.testing.assert_array_equal(first.get_support(), second.get_support())
    np.testing.assert_array_equal(first.ranking_, second.ranking_)
    np.testing.assert_array_equal(first.support_weak_, second.support_weak_)


@pytest.mark.parametrize("seed", range(3))
def test_preserved_grootcv_recovers_signal_and_repeats(seed):
    X, y = _signal_data(seed)
    first, _ = _fit(_selector("grootcv", random_state=seed), X, y)
    second, _ = _fit(_selector("grootcv", random_state=seed), X, y)
    _check_support(first, X)
    assert {"s1", "s2"} <= set(first.selected_features_)
    np.testing.assert_array_equal(first.get_support(), second.get_support())


def test_preserved_leshy_redraws_row_permutations(recorded):
    X, y, row_of_code = _coded_data()
    _fit(_selector("leshy"), X, y)
    draw, redrawn = {}, False
    for rows, shadows in _decoded_frames(recorded, X, y, row_of_code):
        assert all(len(columns) >= 1 for columns in shadows.values())
        if len(shadows.get("x0", ())) != 1:
            continue
        # A row keeps its shadow source across matrices only without a redraw.
        for row, source in zip(rows, shadows["x0"][0]):
            redrawn |= draw.setdefault(row, source) != source
    assert redrawn


def test_preserved_grootcv_slices_one_shadow_draw_per_fit(recorded):
    X, y, row_of_code = _coded_data()
    _fit(_selector("grootcv"), X, y)
    _check_single_draw(_decoded_frames(recorded, X, y, row_of_code))


def _switch_data():
    """The low-weight rows follow x2, the others follow x1."""
    rng = np.random.default_rng(0)
    heavy = np.arange(300) < 100
    X = pd.DataFrame(rng.normal(size=(300, 5)), columns=["x1", "x2", "x3", "x4", "x5"])
    signal = np.where(heavy, 2.0 * X["x1"], 3.0 * X["x2"])
    y = pd.Series(signal + 0.1 * rng.normal(size=300), name="y")
    return X, y, np.where(heavy, 1.0, 1e-6)


def _check_pipeline_contract(mode, params, tmp_path):
    X, y, w = _switch_data()
    selector = _selector(mode, **params)
    cloned = clone(selector)
    assert {k: repr(v) for k, v in cloned.get_params(deep=False).items()} == {
        k: repr(v) for k, v in selector.get_params(deep=False).items()
    }
    current = selector.get_params(deep=False)
    assert selector.set_params(**current) is selector

    with sklearn.config_context(enable_metadata_routing=True):
        step = cloned.set_fit_request(sample_weight=True)
        pipe = Pipeline([("step", step)]).set_output(transform="pandas")
        _fit(pipe, X, y, sample_weight=w)
        out = pipe.transform(X)
    step = pipe.named_steps["step"]
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == list(step.get_feature_names_out())

    direct, _ = _fit(_selector(mode, **params), X, y, sample_weight=w)
    np.testing.assert_array_equal(step.get_support(), direct.get_support())

    path = tmp_path / "pipeline.joblib"
    joblib.dump(pipe, path)
    loaded = joblib.load(path)
    pd.testing.assert_frame_equal(loaded.transform(X), out, check_exact=True)
    return loaded.named_steps["step"], step, direct


@pytest.mark.parametrize("mode", MODES)
def test_preserved_pipeline_contract_in_feature_mode(mode, tmp_path):
    _check_pipeline_contract(mode, {}, tmp_path)


# =============================================================== new: interface
@pytest.mark.parametrize("cls", [Leshy, GrootCV])
def test_new_groups_is_the_last_keyword_only_argument(cls):
    parameter = list(inspect.signature(cls).parameters.values())[-1]
    assert parameter.name == "groups"
    assert parameter.kind is parameter.KEYWORD_ONLY
    assert parameter.default is None


# ======================================================== new: B evidence table
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize(
    ("mode", "params"),
    [
        ("leshy", {}),
        ("leshy", {"perc": 60, "keep_weak": True}),
        ("leshy", {"two_step": False}),
        ("leshy", {"importance": "native"}),
        ("leshy", {"importance": "pimp"}),
        ("grootcv", {}),
        ("grootcv", {"cutoff": 1.5}),
    ],
)
def test_new_feature_evidence_matches_definitions_and_support(mode, params, seed):
    X, y = _signal_data(seed)
    selector, _ = _fit(_selector(mode, random_state=seed, **params), X, y)
    _check_evidence(selector, X)
    assert list(_by_unit(selector).loc[["s1", "s2"], "decision"]) == ["confirmed"] * 2
    if mode == "grootcv":
        assert set(selector.evidence_["n_resamples"]) == {N_FOLDS * N_ITER}


def _exact_data(n=120):
    """A binary x reproduces y exactly; constant columns can never be split."""
    x = np.random.default_rng(0).permutation(np.repeat([0.0, 1.0], n // 2))
    X = pd.DataFrame({"x": x, **{f"c{j}": np.full(n, float(j)) for j in range(5)}})
    return X, pd.Series(10.0 * x, name="y")


def _exact_selector(mode, **params):
    """One split per tree, always on x, so every shadow scores exactly zero."""
    if mode == "leshy":
        learner = _learner(num_leaves=2, min_split_gain=1e-6)
        return _selector(mode, learner=learner, **params)
    stump = {
        "num_leaves": 2,
        "min_gain_to_split": 1e-6,
        "feature_fraction": 1.0,
        "bagging_fraction": 1.0,
    }
    return _selector(mode, lgbm_params=stump, **params)


def _first_decision(n_candidates, n_tied, two_step):
    """First iteration at which ``n_tied`` units with extreme counts are decided."""
    for n in range(1, 100):
        p = 0.5**n
        if two_step:
            decided = p <= ALPHA * n_tied / n_candidates and p <= ALPHA / n
        else:
            decided = p <= ALPHA / n_candidates
        if decided:
            return n
    raise AssertionError("no decision")


@pytest.mark.parametrize("two_step", [True, False])
@pytest.mark.parametrize("groups", [None, {"block": ["c0", "x"]}])
def test_new_leshy_rule_matches_reference_with_zero_ties(groups, two_step):
    X, y = _exact_data()
    params = {} if groups is None else {"groups": groups}
    selector, _ = _fit(_exact_selector("leshy", two_step=two_step, **params), X, y)
    _check_evidence(selector, X, groups, exploratory=groups is not None)

    evidence = _by_unit(selector)
    signal = "x" if groups is None else "block"
    noise = evidence.drop(index=signal)
    accepted = _first_decision(len(evidence), 1, two_step)
    rejected = _first_decision(len(evidence), len(noise), two_step)
    row = evidence.loc[signal]
    assert row["decision"] == "confirmed"
    assert row["importance"] > 0
    assert row["selection_frequency"] == 1
    assert row["n_resamples"] == accepted
    assert row["p_value"] == pytest.approx(0.5**accepted, rel=1e-12)
    # Zero against a zero reference is a tie, and a tie is not a hit.
    assert (evidence["shadow_reference"] == 0).all()
    assert (noise["importance"] == 0).all()
    assert (noise["selection_frequency"] == 0).all()
    assert (noise["p_value"] == 1).all()
    assert (noise["n_resamples"] == rejected).all()
    assert (noise["decision"] == "rejected").all()


@pytest.mark.parametrize("keep_weak", [False, True])
@pytest.mark.parametrize("groups", [None, {"block": ["c0", "x"]}])
def test_new_undecided_units_passing_the_median_check_are_tentative(groups, keep_weak):
    # With at most five iterations 0.5**n > alpha / n: no formal decision exists.
    X, y = _exact_data()
    params = {} if groups is None else {"groups": groups}
    selector = _exact_selector("leshy", max_iter=5, keep_weak=keep_weak, **params)
    _fit(selector, X, y)
    _check_evidence(selector, X, groups, exploratory=groups is not None)

    evidence = _by_unit(selector)
    signal = "x" if groups is None else "block"
    assert evidence.loc[signal, "decision"] == "tentative"
    assert (evidence.drop(index=signal)["decision"] == "rejected").all()
    assert evidence["n_resamples"].nunique() == 1
    weak = [True] + [False] * 5 if groups is None else [True, True] + [False] * 4
    assert np.asarray(selector.support_weak_).tolist() == weak
    assert selector.get_support().tolist() == (weak if keep_weak else [False] * 6)


@pytest.mark.parametrize("groups", [None, {"block": ["c0", "x"]}])
def test_new_grootcv_rule_rejects_zero_importance_at_zero_reference(groups):
    X, y = _exact_data()
    params = {} if groups is None else {"groups": groups}
    selector, _ = _fit(_exact_selector("grootcv", **params), X, y)
    _check_evidence(selector, X, groups, exploratory=groups is not None)

    evidence = _by_unit(selector)
    signal = "x" if groups is None else "block"
    noise = evidence.drop(index=signal)
    assert (evidence["shadow_reference"] == 0).all()
    assert evidence.loc[signal, "decision"] == "confirmed"
    assert evidence.loc[signal, "selection_frequency"] == 1
    assert (noise["importance"] == 0).all()
    assert (noise["selection_frequency"] == 0).all()
    assert (noise["decision"] == "rejected").all()
    if groups is not None:  # the only nonzero score is the whole fold total
        assert evidence.loc[signal, "importance"] == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("groups", [None, {"pair": ["n0", "n1"]}])
def test_new_grootcv_cutoff_divides_the_reference_only(groups):
    X, y = _signal_data()
    params = {} if groups is None else {"groups": groups}
    one, _ = _fit(_selector("grootcv", cutoff=1, **params), X, y)
    two, _ = _fit(_selector("grootcv", cutoff=2, **params), X, y)
    a, b = one.evidence_, two.evidence_
    np.testing.assert_allclose(a["importance"], b["importance"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        a["shadow_reference"] / 2, b["shadow_reference"], rtol=0, atol=1e-12
    )
    assert (a["shadow_reference"] > 0).any()
    assert not (one.get_support() & ~two.get_support()).any()


@pytest.mark.parametrize("groups", [None, {"pair": ["n0", "n3"]}])
@pytest.mark.parametrize("mode", MODES)
def test_new_same_seed_gives_identical_evidence(mode, groups):
    X, y = _signal_data()
    params = {} if groups is None else {"groups": groups}
    first, _ = _fit(_selector(mode, **params), X, y)
    second, _ = _fit(_selector(mode, **params), X, y)
    pd.testing.assert_frame_equal(first.evidence_, second.evidence_, check_exact=True)
    assert first.exploratory_reasons_ == second.exploratory_reasons_


# ============================================================== new: C groups
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("mode", MODES)
def test_new_generated_groups_agree_with_evidence_and_support(mode, seed):
    X, y = _signal_data(seed, n_noise=8)
    groups = _random_groups(seed, X.columns)
    before = copy.deepcopy(groups)
    selector, _ = _fit(_selector(mode, random_state=seed, groups=groups), X, y)

    assert selector.get_params(deep=False)["groups"] is groups
    assert groups == before and list(groups) == list(before)

    units = _units(X, groups)
    unequal = len({len(members) for members in units.values()}) > 1
    _check_evidence(selector, X, groups, exploratory=unequal)
    unit_of = {c: name for name, members in units.items() for c in members}
    assert {unit_of["s1"], unit_of["s2"]} <= set(
        _by_unit(selector).query("decision == 'confirmed'").index
    )

    position = {c: i for i, c in enumerate(X.columns)}
    ranking = np.asarray(selector.ranking_)
    assert ranking.shape == (X.shape[1],)
    for members in units.values():
        assert len({ranking[position[c]] for c in members}) == 1
    if mode == "leshy":
        decision = _by_unit(selector)["decision"]
        weak = [decision[unit_of[c]] == "tentative" for c in X.columns]
        assert np.asarray(selector.support_weak_).tolist() == weak


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("mode", MODES)
def test_new_all_singleton_groups_reproduce_feature_support(mode, seed):
    X, y = _signal_data(seed)
    individual, _ = _fit(_selector(mode, random_state=seed), X, y)
    for groups in ({}, {"first": ["s1"], "last": ("n5",)}):
        grouped, _ = _fit(_selector(mode, random_state=seed, groups=groups), X, y)
        np.testing.assert_array_equal(grouped.get_support(), individual.get_support())
        _check_evidence(grouped, X, groups)


@pytest.mark.parametrize("mode", MODES)
def test_new_group_members_move_together(mode, recorded):
    X, y, row_of_code = _coded_data(p=8)
    # Shadows are positional: an unordered index must not realign them.
    X.index = y.index = np.random.default_rng(1).permutation(len(X)) + 1000
    # Fitted order differs from the mapping order; x1 is an integer column.
    groups = {"pair": ["x4", "x1"], "triple": ["x7", "x2", "x5"]}
    _fit(_selector(mode, groups=groups), X, y)
    units = _units(X, groups)
    frames = _decoded_frames(recorded, X, y, row_of_code, check_dtypes=True)
    for _, shadows in frames:
        draws, per_width = [], {}
        for members in units.values():
            present = [c for c in members if c in shadows]
            if not present:  # Leshy already rejected this unit
                continue
            assert present == list(members)
            expected = Counter(shadows[members[0]])
            assert all(Counter(shadows[c]) == expected for c in members)
            draws.extend(expected.elements())
            per_width.setdefault(len(members), []).append(len(shadows[members[0]]))
        assert len(set(draws)) == len(draws)  # one separate draw per shadow group
        for copies in per_width.values():
            assert len(set(copies)) == 1
            needed = 1
            while len(copies) * needed < 5:
                needed *= 2
            assert copies[0] == needed
    if mode == "grootcv":
        _check_single_draw(frames, feature_mode=False)


def test_new_group_score_sums_signed_member_contributions():
    # y = 10 (a - b) + 10 c with a == b on 90% of the rows. Signed contributions
    # of a and b cancel there: the group scores about 1 and c about 5, a share of
    # 1/6. Adding absolute member scores would give the group more than half.
    ab = [(1, 1)] * 18 + [(0, 0)] * 18 + [(1, 0)] * 2 + [(0, 1)] * 2
    block = np.array([(a, b, i % 2) for i, (a, b) in enumerate(ab)], dtype=float)
    rows = np.random.default_rng(0).permutation(np.tile(block, (30, 1)))
    X = pd.DataFrame(rows, columns=["a", "b", "c"])
    y = pd.Series(10 * (X["a"] - X["b"]) + 10 * X["c"], name="y")
    selector, _ = _fit(_selector("grootcv", groups={"ab": ["a", "b"]}), X, y)
    importance = _by_unit(selector)["importance"]
    assert 0 < importance["ab"] < 0.35
    assert importance["c"] > 0.6


@pytest.mark.parametrize("cutoff", [1, 2])
def test_new_grootcv_normalizes_by_the_combined_fold_total(
    cutoff, monkeypatch, recorded
):
    from tests.test_m03c_acceptance import check_grootcv_fold_scores

    X, y, row_of_code = _coded_data()
    groups = {"all": list(X.columns)}
    selector = _selector(
        "grootcv", cutoff=cutoff, groups=groups, lgbm_params={"num_iterations": 2}
    )
    counts = check_grootcv_fold_scores(
        selector, X, y, row_of_code, monkeypatch, recorded
    )
    _check_evidence(selector, X, groups)
    assert counts == {X.shape[1]: 8}


@pytest.mark.parametrize("mode", MODES)
def test_new_group_scores_stay_finite_zero_without_any_split(mode):
    X, y = _signal_data()
    params = {"groups": {"pair": ["s1", "n0"]}}
    if mode == "leshy":
        params["learner"] = _learner(min_split_gain=1e12)
    else:
        params["lgbm_params"] = {"min_gain_to_split": 1e12}
    selector, _ = _fit(_selector(mode, **params), X, y)
    evidence = selector.evidence_
    for column in ("importance", "shadow_reference", "selection_frequency"):
        assert (evidence[column] == 0).all()
    assert (evidence["decision"] == "rejected").all()
    assert not selector.get_support().any()


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("mode", MODES)
def test_new_large_noise_group_does_not_mask_signal_singletons(mode, seed):
    X, y = _signal_data(seed, n_noise=12)
    groups = {"noise_block": [f"n{i}" for i in range(8)]}
    selector, _ = _fit(_selector(mode, random_state=seed, groups=groups), X, y)
    _check_evidence(selector, X, groups, exploratory=True)
    assert selector.get_support()[:2].all()
    evidence = _by_unit(selector)
    if mode == "grootcv":  # one reference per width, not one for the whole fit
        reference = evidence["shadow_reference"]
        assert reference["noise_block"] != reference["s1"]


@pytest.mark.parametrize("mode", MODES)
def test_new_substitutes_and_mixed_groups_are_kept_whole(mode):
    X, y = _signal_data(n_noise=6)
    rng = np.random.default_rng(9)
    X["proxy"] = X["s1"] + 0.05 * rng.normal(size=len(X))
    groups = {"substitutes": ["proxy", "s1"], "mixed": ("n4", "s2")}
    selector, _ = _fit(_selector(mode, groups=groups), X, y)
    _check_evidence(selector, X, groups, exploratory=True)
    assert {"s1", "proxy", "s2", "n4"} <= set(selector.selected_features_)


@pytest.mark.parametrize("mode", MODES)
def test_new_groups_accept_mixed_dtypes(mode):
    X, y = _signal_data()
    X["level"] = pd.Categorical(np.random.default_rng(3).choice(list("abc"), len(X)))
    groups = {"mixed": ["level", "s1"]}
    selector, _ = _fit(_selector(mode, groups=groups), X, y)
    _check_evidence(selector, X, groups, exploratory=True)
    assert {"s1", "level", "s2"} <= set(selector.selected_features_)


def test_new_leshy_groups_support_multiclass_learners():
    X, y = _signal_data()
    labels = pd.Series(pd.qcut(y, 3, labels=False).astype(int), name="y")
    groups = {"mixed": ["s1", "n0"]}
    selector = _selector("leshy", learner=_learner(lgb.LGBMClassifier), groups=groups)
    _fit(selector, X, labels)
    _check_evidence(selector, X, groups, exploratory=True)
    assert {"s1", "n0", "s2"} <= set(selector.selected_features_)


INVALID_GROUPS = {
    "not_a_mapping": [("g", ["s1", "s2"])],
    "name_not_a_string": {1: ["s1", "s2"]},
    "empty_name": {"": ["s1", "s2"]},
    "members_are_a_string": {"g": "s1"},
    "members_are_a_scalar": {"g": 1},
    "members_are_a_set": {"g": {"s1", "s2"}},
    "members_are_missing": {"g": None},
    "empty_group": {"g": []},
    "duplicate_within_group": {"g": ["s1", "s1"]},
    "duplicate_across_groups": {"g": ["s1", "s2"], "h": ["s2", "n0"]},
    "name_equals_implicit_singleton": {"n0": ["s1", "s2"]},
    "absent_member": {"g": ["s1", "absent"]},
}


@pytest.mark.parametrize("case", list(INVALID_GROUPS))
@pytest.mark.parametrize("mode", MODES)
def test_new_invalid_groups_raise_before_training(mode, case, recorded):
    X, y = _signal_data()
    selector = _selector(mode, groups=INVALID_GROUPS[case])  # validated at fit
    with pytest.raises(ValueError):
        _fit(selector, X, y)
    assert recorded == []


@pytest.mark.parametrize("groups", [{}, {"g": ["s1", "s2"]}])
@pytest.mark.parametrize("mode", MODES)
def test_new_group_fit_rejects_nonunique_columns(mode, groups, recorded):
    X, y = _signal_data()
    X.columns = [*X.columns[:-1], X.columns[-2]]
    selector = _selector(mode, groups=groups)
    with pytest.raises(ValueError):
        _fit(selector, X, y)
    assert recorded == []


@pytest.mark.parametrize("mode", MODES)
def test_new_member_dropped_upstream_is_rejected(mode, recorded):
    X, y = _signal_data()
    X["constant"] = 1.0
    selector = _selector(mode, groups={"g": ["s1", "constant"]})
    pipe = Pipeline([("unique", UniqueValuesThreshold(threshold=1)), ("fs", selector)])
    pipe.set_output(transform="pandas")
    with pytest.raises(ValueError):
        _fit(pipe, X, y)
    assert recorded == []


@pytest.mark.parametrize("groups", [{}, {"g": ["s1", "s2"]}])
@pytest.mark.parametrize("importance", ["native", "pimp"])
def test_new_leshy_groups_require_shap(importance, groups):
    X, y = _signal_data()
    selector = _selector("leshy", importance=importance, groups=groups)
    with pytest.raises(ValueError):
        _fit(selector, X, y)


@pytest.mark.parametrize("mode", MODES)
def test_new_group_plot_points_to_the_evidence_table(mode):
    X, y = _signal_data()
    selector, _ = _fit(_selector(mode, groups={"g": ["s1", "n0"]}), X, y)
    with pytest.raises(ValueError, match="evidence_"):
        selector.plot_importance()


@pytest.mark.parametrize("mode", MODES)
def test_new_failed_refit_treats_evidence_like_the_selection(mode):
    X, y = _signal_data()
    selector, _ = _fit(_selector(mode), X, y)
    evidence = selector.evidence_.copy(deep=True)
    reasons = list(selector.exploratory_reasons_)
    support = np.array(selector.get_support())
    transformed = selector.transform(X)
    selector.set_params(groups={"g": ["absent"]})
    with pytest.raises(ValueError):
        _fit(selector, X, y)
    if mode == "leshy":
        # The fit is invalidated. A stale selected_features_ may remain, so the
        # fitted state is read from the selection methods.
        with pytest.raises(NotFittedError):
            selector.get_support()
        with pytest.raises(NotFittedError):
            selector.transform(X)
        assert not hasattr(selector, "evidence_")
        assert not hasattr(selector, "exploratory_reasons_")
    else:
        # The previous fit stays in place.
        np.testing.assert_array_equal(selector.get_support(), support)
        pd.testing.assert_frame_equal(selector.transform(X), transformed)
        pd.testing.assert_frame_equal(selector.evidence_, evidence)
        assert selector.exploratory_reasons_ == reasons


@pytest.mark.parametrize("mode", MODES)
def test_new_pipeline_contract_in_group_mode(mode, tmp_path):
    groups = {"pair": ["x4", "x3"]}
    loaded, routed, direct = _check_pipeline_contract(
        mode, {"groups": groups}, tmp_path
    )
    pd.testing.assert_frame_equal(routed.evidence_, direct.evidence_, check_exact=True)
    pd.testing.assert_frame_equal(loaded.evidence_, routed.evidence_, check_exact=True)
    assert loaded.exploratory_reasons_ == routed.exploratory_reasons_
    X, y, _ = _switch_data()
    unweighted, _ = _fit(_selector(mode, groups=groups), X, y)
    assert not np.allclose(
        unweighted.evidence_["importance"], routed.evidence_["importance"]
    )


# ================================================== new: D exploratory labelling
WEIGHTS = np.linspace(0.5, 1.5, 300)
# Condition: (warning pattern, reason pattern, fit parameters, parameters).
CONDITIONS = {
    "weights": (r"weight", r"weight", {"sample_weight": WEIGHTS}, {}),
    "widths": (r"width", r"width", {}, {"groups": {"g": ["n0", "n1"]}}),
    "folds": (r"exchangeab", r"fold|exchangeab", {}, {"folds": True}),
}


def _condition_params(params):
    params = dict(params)
    if params.pop("folds", False):
        splitter = KFold(N_FOLDS, shuffle=True, random_state=0)
        params.update(folds=list(splitter.split(np.zeros((300, 1)))), n_iter=1)
    return params


@pytest.mark.parametrize(
    ("mode", "names"),
    [
        ("leshy", ["weights"]),
        ("leshy", ["widths"]),
        ("leshy", ["weights", "widths"]),
        ("grootcv", ["weights"]),
        ("grootcv", ["widths"]),
        ("grootcv", ["folds"]),
        ("grootcv", ["weights", "widths", "folds"]),
    ],
)
def test_new_each_exploratory_condition_warns_and_is_recorded(mode, names):
    X, y = _signal_data()
    params, fit_params = {}, {}
    for name in names:
        fit_params.update(CONDITIONS[name][2])
        params.update(_condition_params(CONDITIONS[name][3]))
    selector, messages = _fit(_selector(mode, **params), X, y, **fit_params)

    reasons = selector.exploratory_reasons_
    assert type(reasons) is list and all(type(r) is str and r for r in reasons)
    assert len(reasons) == len(names)
    for name in names:
        warning, reason = CONDITIONS[name][:2]
        assert any(re.search(warning, m, re.IGNORECASE) for m in messages), messages
        assert any(re.search(reason, r, re.IGNORECASE) for r in reasons), reasons
    _check_evidence(selector, X, params.get("groups"), exploratory=True)
    if "folds" in names:
        assert set(selector.evidence_["n_resamples"]) == {N_FOLDS}


@pytest.mark.parametrize(
    ("params", "weight"),
    [
        ({}, None),
        ({}, np.full(300, 2.0)),  # uniform weights
        ({"groups": {}}, None),
        ({"groups": {"g": ["s1", "s2"], "h": ["n0", "n1"]}}, None),  # equal widths
    ],
    ids=["default", "uniform_weights", "all_singletons", "equal_widths"],
)
@pytest.mark.parametrize("mode", MODES)
def test_new_ordinary_fits_have_no_exploratory_reasons(mode, params, weight):
    X, y = _signal_data(n_noise=2)
    selector, _ = _fit(_selector(mode, **params), X, y, sample_weight=weight)
    assert selector.exploratory_reasons_ == []
    _check_evidence(selector, X, params.get("groups"))


@pytest.mark.parametrize("mode", MODES)
def test_new_refit_clears_stale_exploratory_labels(mode):
    X, y = _signal_data()
    selector, _ = _fit(_selector(mode), X, y, sample_weight=WEIGHTS)
    assert selector.exploratory_reasons_
    _fit(selector, X, y)
    assert selector.exploratory_reasons_ == []
    assert not selector.evidence_["exploratory"].any()


# ======================================================= new: S1 and E interfaces
def test_new_statistical_specification_covers_both_modes():
    path = ROOT / "docs" / "statistical_spec.rst"
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    for topic in ("Leshy", "GrootCV", "null", "permutation", "exchangeab", "nominal"):
        assert re.search(topic, text, re.IGNORECASE), topic


def test_new_benchmark_offers_the_decision_profile():
    proc = subprocess.run(
        [sys.executable, "-I", str(ROOT / "benchmarks" / "selection.py"), "--help"],
        capture_output=True,
        check=False,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    assert re.search(r"\bdecision\b", proc.stdout)
