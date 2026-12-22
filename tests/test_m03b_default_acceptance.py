"""Frozen M03-B acceptance checks for the decision to retain 8.1.1 defaults.

Wording assumptions: the few-row warning mentions the leaf limit and the
override names ``lgbm_params`` and ``min_data_in_leaf`` together. Each claim
can have its own paragraph. The statistical spec uses language about isolating
a signal under uniform or equal weights and about the effective leaf size or
row count under weighting. In one paragraph it gives the rare-regression result
for defaults and smaller leaves, with the seed range or number of seeds.
Recovery figures can be fractions, counts out of 20, or percentages. Citations
contain the committed summary path, regardless of link label or URL prefix.
"""

import re
from inspect import getdoc
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from arfs.feature_selection.allrelevant import GrootCV

ROOT = Path(__file__).resolve().parents[1]
ABLATION_SUMMARY = "benchmarks/results/m03-23a0fa9/ablation/summary.md"

# Public parameter names in LightGBM 4.6.0. min_data_in_bin has no alias.
LEAF_AND_BIN_KEYS = (
    "min_data_in_leaf",
    "min_data_per_leaf",
    "min_data",
    "min_child_samples",
    "min_samples_leaf",
    "min_data_in_bin",
)


@pytest.fixture
def training_calls(monkeypatch):
    calls = []
    train = lgb.train

    def record_train(params, *args, **kwargs):
        calls.append({key: params[key] for key in LEAF_AND_BIN_KEYS if key in params})
        return train(params, *args, **kwargs)

    monkeypatch.setattr(lgb, "train", record_train)
    return calls


@pytest.fixture
def regression_data():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(96, 2)), columns=["signal", "noise"])
    y = 2 * X["signal"] + rng.normal(scale=0.1, size=len(X))
    return X, y


def test_default_fit_leaves_leaf_and_bin_parameters_to_lightgbm(
    regression_data, training_calls
):
    # One thread controls runtime while retaining all learner defaults in scope.
    GrootCV(n_jobs=1).fit(*regression_data)

    assert training_calls, "GrootCV did not call LightGBM training"
    assert all(params == {} for params in training_calls), training_calls


@pytest.mark.parametrize("key", LEAF_AND_BIN_KEYS)
def test_lgbm_params_passes_through_leaf_and_bin_overrides(
    key, regression_data, training_calls
):
    override = {key: 7}
    GrootCV(n_jobs=1, lgbm_params=override).fit(*regression_data)

    assert training_calls, "GrootCV did not call LightGBM training"
    assert all(params == {key: 7} for params in training_calls), training_calls


def _has_paragraph(text, *patterns):
    paragraphs = [
        " ".join(paragraph.split())
        for paragraph in re.split(r"\n\s*\n", text.replace("`", "").replace("’", "'"))
    ]
    return any(
        all(re.search(pattern, paragraph, re.IGNORECASE) for pattern in patterns)
        for paragraph in paragraphs
    )


def _assert_few_row_guidance(text):
    assert _has_paragraph(
        text,
        r"\bsignals?\b",
        r"\b(?:few(?:er)?|rare|below|under|less than|handful|small number)\b",
        r"\b(?:rows|observations|samples)\b",
        r"\b(?:min_data_in_leaf|leaf[- ]size|rows per leaf)\b",
        r"\b(?:miss\w*|cannot|can't|unable|fail\w*|prevent\w*|too few)\b",
    ), "Describe how the default leaf limit can hide signals on few rows"
    assert _has_paragraph(
        text,
        r"\blgbm_params\b",
        r"\bmin_data_in_leaf\b",
        r"\b(?:overrid\w*|lower\w*|reduc\w*|set\w*|pass\w*|specif\w*)\b",
    ), "Explain how to override min_data_in_leaf via lgbm_params"
    assert ABLATION_SUMMARY in text, "Cite the committed M03-B ablation summary"


def test_grootcv_docstring_documents_few_row_limit():
    _assert_few_row_guidance(getdoc(GrootCV) or "")


def test_method_chooser_documents_few_row_limit():
    index = (ROOT / "docs/index.rst").read_text(encoding="utf-8")
    chooser = re.search(
        r"^Choose a method\n-+\n(.*?)(?=^\S[^\n]*\n[=~^-]+$|^\.\. toctree::|\Z)",
        index,
        re.MULTILINE | re.DOTALL,
    )
    assert chooser, "docs/index.rst is missing the Choose a method section"
    _assert_few_row_guidance(chooser[1])


def test_statistical_spec_documents_leaf_limit_and_rare_regression_scope():
    spec = (ROOT / "docs/statistical_spec.rst").read_text(encoding="utf-8")
    assert _has_paragraph(
        spec,
        r"(?<!non-)\b(?:uniform|equal) (?:\w+ )?weights\b|\bweights are (?:uniform|equal)\b",
        r"\b(?:cannot|can't|unable to|prevents?)\b",
        r"\bisolat\w*\b",
        r"\bsignals?\b",
        r"\b(?:fewer|below|under|less than)\b",
        r"\btraining (?:rows|fold)\b",
        r"\brows\b",
        r"\b(?:per|each|every|a|the) (?:training )?fold\b",
        r"\b(?:minimum leaf[- ]size|min_data_in_leaf|rows per leaf)\b",
    ), "State the minimum-leaf constraint on signal-bearing training rows per fold"
    assert _has_paragraph(
        spec,
        r"\bweight\w*\b",
        r"\beffective (?:minimum )?(?:leaf[- ]size|row count|number of rows)\b",
        r"\b(?:chang\w*|affect\w*|alter\w*|depend\w*|estimat\w*|vary|varies)\b",
    ), "Explain that weighting changes the effective leaf size"
    assert ABLATION_SUMMARY in spec, "Cite the registered M03-B ablation summary"
    assert _has_paragraph(
        spec,
        r"\brare[- ](?:signal[- ])?regression\b",
        r"\bdefaults?\b",
        r"\b(?:min_data_in_leaf|leaves|leaf[- ]sizes?)\b",
        r"\b(?:recall|recover\w*|select\w*|found|detect\w*)\b",
        r"\b(?:0\s*(?:/|(?:out )?of(?: the)?)\s*20|0\s*%|none of (?:the )?20)(?!\w)",
        r"\b(?:20\s*(?:/|(?:out )?of(?: the)?)\s*20|100\s*%|all 20)(?!\w)",
        r"\b(?:seeds\s+0\s*[-–—]\s*19|20 (?:development )?seeds)\b",
    ), "Scope the default and smaller-leaf recovery counts to rare regression in B1"
