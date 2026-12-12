"""Independent acceptance tests for milestone M01, criteria C-F."""

import io
import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

import arfs
import arfs.sampling
from arfs.feature_selection import MissingValueThreshold, UniqueValuesThreshold
from arfs.preprocessing import PatsyTransformer
from arfs.sampling import gower_matrix

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT = 180
FEATURES = ["alpha_missing", "beta_constant", "gamma_signal", "delta_signal"]
ANSI = re.compile(r"\x1b\[")


def _data(n=40):
    rng = np.random.default_rng(0)
    alpha = rng.normal(size=n)
    alpha[: n // 2] = np.nan  # 50% missing -> dropped by MissingValueThreshold
    gamma, delta = rng.normal(size=n), rng.normal(size=n)
    X = pd.DataFrame(
        {
            "alpha_missing": alpha,
            "beta_constant": np.ones(
                n
            ),  # single value -> dropped by UniqueValuesThreshold
            "gamma_signal": gamma,
            "delta_signal": delta,
        }
    )
    y = pd.Series(2 * gamma - delta + 0.1 * rng.normal(size=n), name="y")
    return X, y


def _pipeline(*middle):
    steps = [
        ("mv", MissingValueThreshold(threshold=0.05)),
        ("uv", UniqueValuesThreshold(threshold=1)),
        *middle,
        ("lr", LinearRegression()),  # no get_feature_names_out -> no column
    ]
    return Pipeline(steps).set_output(transform="pandas")


def _values(column):
    return [None if pd.isna(v) else int(v) for v in column]


def _run_isolated(code):
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        check=False,
        text=True,
        timeout=TIMEOUT,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


# --------------------------------------------------------------------------- C


def test_c1_summary_is_plain_int8_frame_with_kept_dropped_absent():
    from arfs.feature_selection import make_fs_summary

    X, y = _data()
    summary = make_fs_summary(_pipeline().fit(X, y))

    assert isinstance(summary, pd.DataFrame)
    assert list(summary.index) == FEATURES
    assert summary.shape[1] == 2
    assert all(str(dtype) == "Int8" for dtype in summary.dtypes)
    assert _values(summary.iloc[:, 0]) == [0, 1, 1, 1]
    assert _values(summary.iloc[:, 1]) == [None, 0, 1, 1]


def test_c1_features_created_by_a_step_get_new_rows_with_na_before():
    from arfs.feature_selection import make_fs_summary

    X, y = _data()
    formula = "gamma_signal + delta_signal + gamma_signal:delta_signal"
    pipe = _pipeline(
        ("patsy", PatsyTransformer(formula=formula)),
        ("uv2", UniqueValuesThreshold(threshold=1)),
    ).fit(X, y)

    entered_uv2 = list(pipe[:3].transform(X).columns)
    kept_uv2 = set(pipe.named_steps["uv2"].get_feature_names_out())
    created = [name for name in entered_uv2 if name not in FEATURES]
    assert "gamma_signal:delta_signal" in created
    assert "gamma_signal:delta_signal" in kept_uv2
    rows = FEATURES + created

    summary = make_fs_summary(pipe)

    assert isinstance(summary, pd.DataFrame)
    assert list(summary.index) == rows
    assert summary.shape[1] == 4  # mv, uv, patsy, uv2; the model has no column
    assert all(str(dtype) == "Int8" for dtype in summary.dtypes)
    assert _values(summary.iloc[:, 0]) == [0, 1, 1, 1] + [None] * len(created)
    assert _values(summary.iloc[:, 1]) == [None, 0, 1, 1] + [None] * len(created)
    assert _values(summary.iloc[:, -1]) == [
        (int(name in kept_uv2) if name in entered_uv2 else None) for name in rows
    ]


def test_c2_import_and_summary_need_no_jinja2():
    script = textwrap.dedent(
        """
        import importlib.abc, io, json, sys

        class BlockJinja2(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] == "jinja2":
                    raise ModuleNotFoundError(f"No module named {name!r}", name=name)
                return None

        sys.meta_path.insert(0, BlockJinja2())

        import numpy as np, pandas as pd
        from rich.console import Console
        from sklearn.linear_model import LinearRegression
        from sklearn.pipeline import Pipeline
        from arfs.feature_selection import (
            MissingValueThreshold, UniqueValuesThreshold, make_fs_summary, print_fs_summary,
        )

        rng = np.random.default_rng(0)
        X = pd.DataFrame({"a": rng.normal(size=30), "b": np.ones(30)})
        y = 2 * X["a"]
        pipe = Pipeline(
            [("mv", MissingValueThreshold()), ("uv", UniqueValuesThreshold()),
             ("lr", LinearRegression())]
        ).set_output(transform="pandas").fit(X, y)
        summary = make_fs_summary(pipe)
        print_fs_summary(summary, console=Console(file=io.StringIO()))
        print(json.dumps({"type": type(summary).__name__, "rows": len(summary),
                          "jinja2": "jinja2" in sys.modules}))
        """
    )
    assert _run_isolated(script) == {"type": "DataFrame", "rows": 2, "jinja2": False}


def _state_cells(text, names):
    cells = {}
    for name in names:
        lines = [line for line in text.splitlines() if name in line]
        assert len(lines) == 1, (name, text)
        cells[name] = " ".join(lines[0].replace(name, " ").split())
    return cells


def test_c3_print_fs_summary_plain_text_distinct_states(monkeypatch, capsys):
    from rich.console import Console

    from arfs.feature_selection import make_fs_summary, print_fs_summary

    for var in ("FORCE_COLOR", "TTY_COMPATIBLE", "TTY_INTERACTIVE"):
        monkeypatch.delenv(var, raising=False)

    X, y = _data()
    pipe = _pipeline().fit(X, y)
    # Second step only: alpha absent, beta dropped, gamma/delta kept.
    one_step = make_fs_summary(pipe).iloc[:, [1]]

    recorder = Console(record=True, width=200)
    assert print_fs_summary(one_step, console=recorder) is None
    buffer = io.StringIO()
    assert print_fs_summary(one_step, console=Console(file=buffer, width=200)) is None

    stdout = capsys.readouterr().out
    for text in (recorder.export_text(), stdout, buffer.getvalue()):
        assert not ANSI.search(text)
        cells = _state_cells(text, FEATURES)
        absent, dropped, kept = (cells[n] for n in FEATURES[:3])
        assert len({absent, dropped, kept}) == 3
        assert cells["delta_signal"] == kept

    full = io.StringIO()
    assert print_fs_summary(pipe, console=Console(file=full, width=200)) is None
    assert not ANSI.search(full.getvalue())
    assert all(name in full.getvalue() for name in FEATURES)


def test_c4_unfitted_pipeline_and_non_pipeline_are_rejected():
    from rich.console import Console

    from arfs.feature_selection import make_fs_summary, print_fs_summary

    with pytest.raises(NotFittedError):
        make_fs_summary(_pipeline())
    with pytest.raises(NotFittedError):
        print_fs_summary(_pipeline(), console=Console(file=io.StringIO()))

    X, y = _data()
    selector = MissingValueThreshold().fit(X, y)
    for not_a_pipeline in (selector, X, [("mv", selector)]):
        with pytest.raises(TypeError):
            make_fs_summary(not_a_pipeline)


# --------------------------------------------------------------------------- D

_ARFS_PIN = re.compile(
    r"\barfs(?:\[[^\]]*\])?(?:\s*(?:===?|~=|>=|<=|@)\s*|-|\s+(?:version\s+)?)v?"
    r"(\d+\.\d+\.\d+)",
    re.IGNORECASE,
)
_ARFS_URL = re.compile(r"https?://[^\s)\]>\"'`]*arfs[^\s)\]>\"'`]*", re.IGNORECASE)
_VERSION = re.compile(r"(?<![\d.])(\d+\.\d+\.\d+)(?!\.?\d)")


@pytest.mark.parametrize("relpath", ["README.md", "docs/workflows.rst"])
def test_d1_docs_have_no_stale_release_install_or_version(relpath):
    path = ROOT / relpath
    assert path.is_file(), path
    text = path.read_text(encoding="utf-8")

    version = arfs.__version__.lstrip("v")
    release = re.match(r"\d+\.\d+\.\d+", version)
    allowed = {version} | ({release.group(0)} if release else set())

    found = set(_ARFS_PIN.findall(text))
    for url in _ARFS_URL.findall(text):
        found.update(_VERSION.findall(url))
    assert found <= allowed, f"{relpath}: {sorted(found - allowed)} != {version}"
    if "5.0.1" not in allowed:
        assert "5.0.1" not in text


# --------------------------------------------------------------------------- E


def test_e2_gower_topn_and_smallest_indices_removed():
    assert not hasattr(arfs.sampling, "gower_topn")
    assert not hasattr(arfs.sampling, "smallest_indices")
    assert not (ROOT / "tests" / "test_nearest_neighbors.py").exists()
    gower_tests = ROOT / "tests" / "test_gower_distances.py"
    assert gower_tests.is_file()
    assert "gower_topn" not in gower_tests.read_text(encoding="utf-8")

    docs = ROOT / "docs"
    assert docs.is_dir()
    for path in [*docs.rglob("*.rst"), *docs.rglob("*.md")]:
        if re.search(r"change|release|history", path.name, re.IGNORECASE):
            continue
        text = path.read_text(encoding="utf-8")
        assert "gower_topn" not in text and "smallest_indices" not in text, path


def test_e1_e3_changelog_records_reference_branch_and_recipe():
    changelogs = sorted(ROOT.glob("CHANGELOG*"))
    assert changelogs, ROOT
    text = changelogs[0].read_text(encoding="utf-8")

    assert "reference/gower-topn" in text
    assert re.search(r"\b8daac1e[0-9a-f]{0,33}\b", text)
    upgrading = re.search(r"upgrading", text, re.IGNORECASE)
    assert upgrading
    section = text[upgrading.start() :]
    assert "gower_topn" in section
    assert "gower_matrix(" in section
    assert "argsort" in section


def _neighbour_cases():
    frame = pd.DataFrame({"x": [0.0, 2.0, 10.0]}, index=[50, 50, 90])
    negative = pd.DataFrame({"x": [-3.0, -2.0, -1.0]})
    negative_query = pd.DataFrame({"x": [-3.0]})
    return [
        pytest.param(frame, frame.iloc[[1]], 3, [1, 0, 2], id="frame-dup-labels"),
        pytest.param(frame.to_numpy(), frame.to_numpy()[[1]], 3, [1, 0, 2], id="array"),
        pytest.param(negative, negative_query, 2, [0, 1], id="frame-negative"),
        pytest.param(
            negative.to_numpy(),
            negative_query.to_numpy(),
            2,
            [0, 1],
            id="array-negative",
        ),
    ]


@pytest.mark.parametrize(("X", "query", "n", "expected"), _neighbour_cases())
def test_e3_e4_gower_matrix_argsort_recipe_reproduces_old_indices(
    X, query, n, expected
):
    distances = np.asarray(gower_matrix(X, query), dtype=float)
    assert distances.size == len(X)
    positions = np.argsort(distances.ravel(), kind="stable")[:n]
    assert positions.tolist() == expected


# --------------------------------------------------------------------------- F


def test_f1_import_association_is_lazy_about_heavy_dependencies():
    script = (
        "import json, sys\n"
        "import arfs.association\n"
        "heavy = ('lightgbm', 'matplotlib', 'shap')\n"
        "print(json.dumps(sorted(m for m in heavy if m in sys.modules)))\n"
    )
    assert _run_isolated(script) == []
