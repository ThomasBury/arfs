# ARFS plan: reproducible pipelines and a shared shadow engine

Status: **M01 approved. M02 remains a draft awaiting maintainer approval.**
Source: maintainer decisions of 2026-12-11, after a Claude redesign proposal and one
Codex (gpt-6.2-sol, high) review round. Base commit: `8daac1e` (ARFS 7.0.0).

## Maintainer decisions this plan implements

1. ARFS stays one distribution, and LightGBM stays a base dependency.
2. Every step that changes data stays a scikit-learn estimator, so a whole
   selection workflow can be wrapped in one `Pipeline` and reproduced. No
   loose pandas code that users would have to track by hand.
3. Kept: VariableImportance, the threshold selectors, CollinearityThreshold,
   MRMR (as a separate fixed-budget option), weighted associations, tree
   preprocessing, PatsyTransformer, `gbm.py`, `sample()`. The removal of
   EnetGLM and LassoFeatureSelection is postponed: they stay unchanged.
4. `make_fs_summary` returns a plain table. When it is printed in a terminal, rich formats it.
5. Remove `gower_topn` after keeping it on a reference branch.
6. One shared shadow engine. Leshy and GrootCV remain as modes. The benchmark
   picks the default mode. BoostAGroota is retired only if the benchmark supports it.
7. The evidence table is the main output, and `get_support()` is kept for pipelines.
8. Group selection is part of the milestones.
9. Python 3.11 or later. The upper limit is removed once installed wheels pass on 3.13 and 3.14.
10. The README no longer points at 5.0.1.

## Conditions for sign-off (apply to both milestones)

- **S1 Statistical specification.** For every mode, state the null
  hypothesis, the permutation scheme, the decision rule, the error metric
  reported and its assumptions. Any setting outside those assumptions
  is labelled exploratory, in a warning and in the output.
- **S2 Benchmark.** Run current ARFS and outside tools at equal compute. Report
  feature and group recall, false selections, held-out loss, runtime and peak memory
  across seeds, including weighted, clustered and time-series data. Commit the
  raw results and the report generated from them.
- **S3 Migration.** Nothing is removed without a CHANGELOG "Upgrading" entry giving
  the replacement, and the installed-wheel CI must pass first.

Each claim about selection quality or speed in the CHANGELOG or docs must cite a
committed benchmark result or test. No existing test may be weakened. That rules
out new skips or xfails, looser tolerances and relaxed lint or CI.

---

## M01: Reproducible pipelines, packaging and baseline benchmark

Risk: **medium**. It changes a public return type, removes public functions
and raises the Python floor. Depends on: none. PR unit: M01.

### Public interface

- `pyproject.toml`: `requires-python = ">=3.11"`, with no upper bound. Runtime
  dependencies add `rich` and drop `Jinja2`, which is used only by the
  Styler return.
- `arfs.feature_selection.make_fs_summary(pipeline) -> pandas.DataFrame`
- `arfs.feature_selection.print_fs_summary(summary_or_pipeline, console=None) -> None`
- Removed: `arfs.sampling.gower_topn` and `arfs.sampling.smallest_indices`.
  `smallest_indices` has no other caller (`sampling.py:470-471`).
- New, outside the wheel: `benchmarks/selection.py` and `benchmarks/report.py`,
  the `benchmark` dependency group for BorutaPy and feature-engine, and a
  separately locked environment for PowerShap.

### Acceptance criteria

**A. Packaging**
1. `uv lock --check` passes on the new lock.
2. The installed-wheel workflow (`.github/workflows/runtime.yml`) runs Python 3.11 with
   locked and with minimum dependencies, 3.12, 3.13 and 3.14 locked, and the newest
   Python with newer dependencies. Every job passes. A new
   `.github/requirements/runtime-minimum-py311.txt` replaces the py39 file.
3. The upper limit is removed only once the 3.13 and 3.14 jobs pass. If a
   dependency blocks them, stop and escalate. Do not reinstate the cap silently.
4. The installed wheel imports, and `arfs.__version__` equals its metadata version (existing check).

**B. Pipeline reproducibility contract** (new `tests/test_pipeline_contract.py`,
parametrized over MissingValueThreshold, UniqueValuesThreshold,
CardinalityThreshold, CollinearityThreshold, VariableImportance,
MinRedundancyMaxRelevance, Leshy, BoostAGroota, GrootCV,
LassoFeatureSelection, OrdinalEncoderPandas, TreeDiscretizer, TreeGrouper,
IntervalToMidpoint and PatsyTransformer)
1. `sklearn.base.clone` succeeds, and `get_params`/`set_params` round-trip.
2. In a `Pipeline` with `set_output(transform="pandas")`, `transform` returns a
   DataFrame whose columns equal `get_feature_names_out()`.
3. With `enable_metadata_routing=True` and `set_fit_request(sample_weight=True)`
   on steps that accept sample weights, `Pipeline.fit(X, y, sample_weight=w)`
   gives the same fitted result as fitting those steps directly with `w` and
   fitting the other steps without weights. On a dataset where the weights
   change the result, the result differs from fitting without weights.
4. For every step that has a random state: with the same integer `random_state` and single-threaded
   learners (`n_jobs=1` / `num_threads=1`), two fits give identical
   `get_support()` and `transform` output. A fitted pipeline round-tripped through
   `joblib.dump`/`load` gives an identical `transform`. The same holds across
   two fresh processes in the installed-wheel job.
5. A documented, executed example (a README section or tutorial, run by
   `tests/test_documentation_workflows.py`) chains preprocessing, two or more
   selectors and a model in one `Pipeline`, refits it from a seed, and prints
   `print_fs_summary`.

Baseline evidence: a probe on `8daac1e` (scikit-learn 1.6.1) already passed B1–B3
for the ten selectors. Those tests must therefore **pass on the base commit**:
they guard existing behaviour. The new tests in M01 are C, D, E and F.

**C. Selection summary**
1. `make_fs_summary` takes a fitted `Pipeline` and returns a plain `DataFrame`, not a
   Styler. It has one row per feature that entered any step, in first-seen
   order, and one column per step that has `get_feature_names_out`. Each value
   uses the nullable `Int8` dtype: 1 means the step kept the feature, 0 means
   it entered the step and was dropped, NA means it never reached that step. A
   feature created by a step (for example PatsyTransformer terms) gets a new row, with NA for the earlier steps.
2. Importing `arfs.feature_selection` and calling the function needs no Jinja2.
3. `print_fs_summary` renders a rich `Table`: kept, dropped and absent are shown distinctly.
   Output to a non-terminal is plain text with no ANSI codes. This is tested with
   `rich.console.Console(record=True)` and with a file-like non-terminal console.
4. An unfitted pipeline raises `NotFittedError`. A non-Pipeline raises `TypeError`.

**D. README and docs**
1. README and `docs/workflows.rst` contain no release-specific install URL or
   version that differs from `arfs.__version__`. The stale 5.0.1 lines are
   `README.md:24-28` and `docs/workflows.rst:50`. A test enforces this.

**E. Removal of `gower_topn`**
1. Before the removal commit, create branch `reference/gower-topn` at the base SHA
   (push only with maintainer authorization) and record its SHA in the CHANGELOG.
2. Remove `gower_topn`, `smallest_indices`, `tests/test_nearest_neighbors.py`, the
   `gower_topn` case in `tests/test_gower_distances.py:351`, and their API docs.
3. The CHANGELOG "Upgrading" entry gives a replacement recipe:
   `gower_matrix(X, query)` followed by `np.argsort`. A test runs that recipe on the
   old test fixtures that have no `key` argument and gets the old indices.
4. Invariant: `gower_matrix`, `sample()` and their tests do not change.

**F. Import cost**
1. In a fresh `python -I` process, `import arfs.association` leaves `lightgbm`,
   `matplotlib` and `shap` out of `sys.modules`. Plotting functions import
   matplotlib when they are called. `utils.py:6-10` currently loads them eagerly.
2. Record the median import time of `arfs.association` over 3 fresh processes,
   before and after. This is evidence only, with no threshold, because it depends on the machine.

**G. Baseline benchmark harness** (supersedes `tests/selection_screen.py`; its scenarios move over)
1. `benchmarks/selection.py --profile {smoke,full} --output DIR` writes `results.json`
   with one row per (scenario, task, method, seed). Each row holds the selected set,
   recall, false selections, held-out loss of a fixed downstream LightGBM model
   (also reported with all features and with the true features), wall time,
   peak RSS, and the number of trees fitted. The file also records the git SHA,
   package versions, Python version, CPU and thread settings.
   `benchmarks/report.py DIR` generates `summary.md` from it, with means and 95% bootstrap intervals.
2. Scenarios, each with a declared set of relevant features: null, signal, weak,
   correlated substitutes (a proxy counts as relevant), high-cardinality nominal noise, mixed
   types, interaction, covariate-dependent weights, Poisson counts with exposure
   weights, clustered rows with `GroupKFold`, temporal dependence with
   `TimeSeriesSplit`, and signal on ≤1% of rows. Regression and binary
   classification run where they apply.
3. Methods: Leshy, GrootCV, BoostAGroota and VariableImportance; MRMR with
   k = the number of truly relevant features, reported separately as fixed-budget;
   BorutaPy, PowerShap and feature-engine `ProbeFeatureSelection`; and scikit-learn permutation
   importance on held-out rows, keeping features whose mean decrease minus 2 SD is above 0. If an
   outside tool cannot be installed on the benchmark Python, the report says so.
   It is not silently dropped. Run PowerShap in its own locked benchmark
   environment because its SHAP version requirement conflicts with ARFS's.
4. Equal compute: methods that accept LightGBM share one configuration with
   `num_threads=1`. Set iteration counts so the total number of fitted trees
   is within ±10% across the methods compared at equal compute. Report methods
   with unmatched native learners or tree budgets separately, with their actual
   costs. Each method runs in its own subprocess so its peak RSS is its own.
5. The smoke profile (2 seeds, small n) runs in CI in under 15 minutes. Rerunning
   a cell with the same seed reproduces the selected sets exactly.
6. `tests/test_benchmark_harness.py` checks that the scenario generators match their declared ground
   truth. In signal scenarios the true-feature model beats the null model on held-out loss. The
   tests also check metrics against hand-computed values and run the smoke profile end to end.
7. The full profile (20 seeds) is run manually on the base SHA and committed under
   `benchmarks/results/baseline-8daac1e/`. This becomes the reference for M02.

### Invariants
- The selections of existing selectors do not change. `tests/test_known_truth.py` and every existing
  test still pass without edits, except those deleted under E and the Styler-specific assertions in
  `tests/test_dependency_apis.py`, `tests/test_glm_design.py`, `tests/test_diagnostics.py` and
  `tests/test_installed_package.py`. Update those assertions for the DataFrame and Rich behavior
  while preserving pipeline, doctest and installed-wheel coverage.
- EnetGLM and LassoFeatureSelection behaviour does not change.

### Verification
```sh
uv lock --check
uv run --frozen python -m pytest -q
uv run --frozen ruff check . && uv run --frozen ruff format --check .
uv run --no-sync python -m pytest tests/test_documentation_workflows.py -q
uv run --group benchmark python -I benchmarks/selection.py --profile smoke --output /tmp/arfs-smoke
# installed-wheel CI on 3.11–3.14 (GitHub Actions), results linked in the PR
```
Release note: C1 and E are breaking changes, so M01 needs a major version. The release timing is the maintainer's call.

---

## M02: Shared shadow engine, evidence table and group selection

Risk: **high**: core numerical logic and public API. Depends on: M01 merged,
with its baseline results committed. PR unit: M02.

### Order of work
1. **Write the statistical specification first** (S1): `docs/statistical_spec.rst`.
   It covers the Leshy mode (a binomial hit test of each feature against the maximum
   shadow per iteration, with FDR or Bonferroni correction; the guarantee is nominal
   because iterations reuse the same data), the GrootCV mode (an empirical rule:
   median across folds ≥ max shadow median / cutoff; no error-rate guarantee, and
   the error rate is reported empirically from the benchmark), and group mode (below).
   It lists the exploratory conditions, at least: grouped or temporal folds with
   row-wise shadows (as `allrelevant.py:1561` already warns), and native
   importance in group mode.
2. **Pre-register the decision rules below** in `benchmarks/DECISIONS.md`
   before the full M02 benchmark runs. Changing them afterwards needs maintainer approval.
3. Engine refactor, then the evidence table, then group mode, then the benchmark and the decisions.

### Public interface (proposed: confirm at approval)
- `arfs.feature_selection.ShadowSelector(mode=<benchmark winner>, ...,
  groups=None, random_state=...)`: a single entry point. `mode` takes `"leshy"` or `"grootcv"`.
  The exact parameter list is settled in `plan` mode. Alternative: keep only
  the two classes and let "default" mean the documented recommendation.
- `Leshy` and `GrootCV` keep their constructor signatures and defaults, and run on
  the shared engine. `BoostAGroota` stays unchanged unless decision R2 retires it.
- Fitted attribute `evidence_: pandas.DataFrame` on the engine-backed selectors.
- `groups`: a mapping `{group_name: [column, ...]}`. Columns not listed are singleton groups.
- Fitted attribute `exploratory_reasons_: list[str]`, empty when every assumption holds.

### Acceptance criteria

**A. Shared engine (refactor)**
1. A private module `arfs/feature_selection/_shadow.py` owns shadow creation (per
   column and per group), fitting on each split, importance (SHAP through native
   contributions, permutation and native importance), the SHAP row cap and
   both decision rules. Leshy and GrootCV no longer duplicate this logic.
2. Equivalence: for fixed seeds, refactored Leshy and GrootCV reproduce the base
   commit's `support_`, ranking and importance arrays (to 1e-12) on the known-truth
   designs and the smoke benchmark. Any divergence needs a written reason
   (for example, a change in the order of RNG draws) and maintainer approval before merge.
3. All existing Leshy and GrootCV tests pass unedited.

**B. Evidence table**
1. `evidence_` has one row per feature, or per group in group mode, with columns `feature` (or
   `group` and `members`), `decision` ∈ {confirmed, tentative, rejected},
   `importance` (the mode's summary statistic), `shadow_reference` (the value it was
   compared with), `selection_frequency` (the share of iterations or resamples beating the
   shadow reference), `p_value` (Leshy mode; NaN in GrootCV mode), `n_resamples` and
   `exploratory`.
2. Invariant: `get_support()` equals the current `support_` semantics (confirmed
   features, plus tentative ones when `keep_weak=True`), and is consistent row by row with
   `decision`. In group mode, a feature is supported if and only if its group is.
3. `evidence_` is identical across two fits with the same seed (single thread).

**C. Group selection (fixed groups)**
1. Each group's shadow permutes the group's columns with one shared row
   permutation, which keeps the dependence inside the group.
2. A group's SHAP importance is the mean over explained rows of |Σ_{j∈g} φ_ij|,
   compared with the same quantity for the shadow groups. The spec chooses the shadow
   reference and justifies it, given that group sizes differ.
3. Invalid input raises `ValueError`: an unknown column, a column in two groups, an empty group, or a
   group made only of columns dropped by an earlier step.
4. Benchmark scenarios added: blocks of correlated substitutes (group recall);
   null data with one large noise group and many singleton noise columns; signal
   singletons next to a large noise group (power must not drop below that of the run
   without groups by more than the 95% interval); and mixed signal-plus-noise groups.
5. Groups learned automatically from the association matrix are **out of scope**.
   The docs name the open problems: asymmetric Theil's U, signed correlations, undefined pairs.

**D. Exploratory labelling**
1. Each exploratory condition in the spec triggers a `UserWarning` naming the
   assumption, adds an entry to `exploratory_reasons_` and sets `evidence_["exploratory"]`.
   Each condition has a test.

**E. Benchmark and decisions** (run the full profile on the M02 branch, compare with the M01 baseline)
- **R1 Default mode.** Compare the Leshy and GrootCV modes at equal compute, with
  lexicographic priority: (1) fewer false selections on null and noise columns; (2) higher
  recall; (3) lower held-out loss; (4) lower runtime. A level counts only when its
  difference is outside the 95% interval. The winner becomes the default `mode`. The
  report, the docs method chooser and the CHANGELOG cite the result.
- **R2 BoostAGroota.** Deprecate it (`FutureWarning`, removal planned for a later
  major release, with a migration entry) only if, at equal compute, the default mode is not significantly worse
  on false selections, recall or held-out loss in any scenario family (regression,
  classification, weighted, clustered, temporal), and BoostAGroota is not
  significantly better than both modes anywhere. Otherwise keep it, and record why.
- Results are committed under `benchmarks/results/m02-<sha>/`, with `summary.md`.

### Invariants
- The M01 pipeline contract tests pass for every engine-backed selector, including
  `ShadowSelector` and group mode.
- MRMR, VariableImportance, the threshold selectors, associations, EnetGLM and
  LassoFeatureSelection do not change.

### Verification
```sh
uv run --frozen python -m pytest -q
uv run --frozen python -m pytest tests/test_known_truth.py -q
uv run --group benchmark python -I benchmarks/selection.py --profile full --output benchmarks/results/m02-<sha>
uv run --group benchmark python -I benchmarks/report.py benchmarks/results/m02-<sha>
uv run --no-sync python -m sphinx -W --keep-going -b html docs docs/_build/html
```
Review tier: xhigh reviewer. Add property-based tests for the shadow permutation
(rows stay a permutation; group columns move together) and for the evidence and support
consistency. Use a simple reference implementation of both decision rules to cross-check the engine.

---

## Open decisions for plan approval
1. Public entry point: `ShadowSelector(mode=...)` (recommended) or two classes plus a documented default.
2. The R1/R2 priority order and significance rule above. They must be fixed before the M02 benchmark runs.
3. Releases: M01 and M02 are both breaking. Ship them as one major release or as two.
4. Can the full M02 benchmark run in CI, or does it run manually with committed results?
   The full profile is expected to take hours.
