# ARFS plan: reproducible pipelines and a shared shadow engine

Status: **M01 and M02 merged and released in 8.1.1. M03 and M04 merged and released in 9.0.0. M05 needs a specification. M06 is a draft awaiting approval.**
Source: maintainer decisions of 2026-12-11, after a Claude redesign proposal and one
Codex (gpt-6.2-sol, high) review round. Base commit: `8daac1e` (ARFS 7.0.0).
M03 and M04 were drafted on 2026-12-19 from the M02 decision benchmark and
closeout review.

## Maintainer decisions this plan implements

1. ARFS stays one distribution, and LightGBM stays a base dependency.
2. Every step that changes data stays a scikit-learn estimator, so a whole
   selection workflow can be wrapped in one `Pipeline` and reproduced. No
   loose pandas code that users would have to track by hand.
3. Kept: VariableImportance, the threshold selectors, CollinearityThreshold,
   MRMR (as a separate fixed-budget option), weighted associations, tree
   preprocessing, PatsyTransformer, `gbm.py`, `sample()`. EnetGLM and
   LassoFeatureSelection stay too: ARFS keeps a selector for GLMs (confirmed on
   2026-12-31).
4. `make_fs_summary` returns a plain table. When it is printed in a terminal, rich formats it.
5. Remove `gower_topn` after keeping it on a reference branch.
6. One shared shadow engine. Leshy and GrootCV remain as modes. The benchmark
   picks the default mode. BoostAGroota is retired only if the benchmark supports it.
7. The evidence table is the main output, and `get_support()` is kept for pipelines.
8. Group selection is part of the milestones.
9. Python 3.11 or later. The upper limit is removed once installed wheels pass on 3.13 and 3.14.
10. The README no longer points at 5.0.1.

## Conditions for sign-off (apply to every milestone)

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

**Approved by the maintainer.** M02 is high risk because it changes core
numerical logic and the public API. It builds on merged M01 at
`63be2b1773f66b2b45f3e4c8c942457edc483ee7`. M02 remains one PR unit.

### Order of work

1. Capture the merged M01 behavior from an installed wheel with the same locked
   dependencies used for the candidate. Freeze independently authored acceptance
   tests against this contract before changing production code.
2. Write `docs/statistical_spec.rst` first. Describe each mode's permutation
   scheme, null reference, decision rule, observed error metrics and assumptions.
3. Share the common operations and demonstrate feature-mode equivalence.
   Then add the evidence table, exploratory labels and group mode.
4. Pre-register scenarios, seeds, fit parameters, eligibility checks and
   decision rules in `benchmarks/DECISIONS.md` before running the fresh decision
   seeds. Use development seeds for the budget and runtime pilot. Record a
   duration estimate for the default-settings panel as well as the matched
   runs. Changing the registered protocol requires maintainer approval and a
   fresh decision seed range.

### Public interface

- Keep `arfs.feature_selection.Leshy` and `arfs.feature_selection.GrootCV`.
  Append `*, groups=None` to each constructor after its last current argument.
  Keep the existing arguments, defaults and `fit(X, y, sample_weight=None)`
  signatures. The benchmark determines the documented recommendation.
- `groups=None` uses feature selection. A mapping of group names to sequences
  of fitted column labels uses group selection. Unlisted columns become
  singleton groups. An empty mapping requests all-singleton group mode.
  Preserve the caller's mapping and member sequences. Validate them at fit.
- Both selectors expose a fitted `evidence_: pandas.DataFrame` and
  `exploratory_reasons_: list[str]` after a successful fit. `get_support()`,
  `transform` and `get_feature_names_out()` continue to work on individual
  columns. Keep each selector's failed-refit behavior and apply it to the new
  fitted attributes.
- In group mode, return selected columns in fitted input order and expand
  `ranking_` and Leshy's `support_weak_` to the input columns in that order.
  Use `evidence_` for grouped diagnostics.
  `plot_importance()` raises a `ValueError` directing group users to that table.
  The existing per-feature diagnostic histories stay available for feature fits.
- `BoostAGroota` keeps its implementation and constructor. R2 can add a
  deprecation warning and migration guidance.

### A. Shared engine and behavior preservation

1. Share shadow construction, SHAP reduction and group aggregation. Keep
   mode-specific fitting, sampling and decisions. Leshy redraws shadows per
   iteration and follows the current importance backend's split. GrootCV
   draws shadows once per fit, slices them for each fold and explains a capped
   sample of training rows. Preserve the existing SHAP, permutation and native
   paths and the helper call sites used by existing tests.
2. With fixed integer seeds and one thread, reproduce the M01 support masks,
   selected names and order, rankings, Leshy importance histories and GrootCV
   fold scores and medians on the known-truth and current smoke cases. Match masks,
   labels, ranks and missing-value positions exactly. Use absolute tolerance
   `1e-12` and relative tolerance zero for importance and threshold values.
   Add same-environment comparisons for Leshy permutation, native importance,
   early stopping and a non-LightGBM learner, and for multiclass contributions.
   Capture diagnostic arrays separately because the benchmark stores selections.
   Any divergence needs a cause and maintainer approval before merge.
3. All existing Leshy, GrootCV and BoostAGroota tests pass unedited, including
   the two frozen M01 test files.

### B. Evidence table

1. `evidence_` has one row per fitted feature in column order, or one row per
   group ordered by its first fitted member. The columns are `feature` (or
   `group` and `members`), `decision`, `importance`, `shadow_reference`,
   `selection_frequency`, `p_value`, `n_resamples` and `exploratory`.
   Store members as a tuple in fitted column order.
2. In Leshy, use the iterations through the first formal accept or reject
   decision, or the last iteration for a unit still undecided. In this window,
   report median observed importance, median shadow percentile, iteration
   count and the fraction of importances strictly above their iteration
   reference. `p_value` is the raw upper tail
   `binom.sf(hits - 1, n_resamples, 0.5)`. The specification covers the actual
   `perc` threshold, both correction paths and the final median check.
   Refits reuse data and exceeding the shadow percentile need not have
   probability one half under the null. The probability is nominal. Report
   observed false selections and the share of null runs selecting anything.
3. In GrootCV, report the median normalized fold importance, the maximum
   shadow median divided by `cutoff` and the number of folds actually used.
   Frequency is the share of folds with positive importance at or above the
   reported final reference. `p_value` is NaN. The empirical rule confirms a
   unit with a positive median at or above the reference.
4. Decisions are `confirmed`, `tentative` or `rejected`. Leshy labels the units
   that pass the existing final weak-feature check as tentative. Other
   unconfirmed units are rejected. GrootCV uses confirmed and rejected.
   Support includes confirmed units and, when Leshy uses `keep_weak=True`,
   tentative units. All members share their group's decision for support.
   Identical single-thread fits with the same integer seed produce identical
   evidence.

### C. Fixed groups

1. Draw one row permutation per shadow group and apply it positionally to
   every member, preserving dtypes and dependence within the group. Leshy
   doubles complete shadow groups within each width until at least five
   shadows of that width are available, following the existing doubling rule.
   GrootCV draws one shadow per group for the fit.
2. Group selection uses SHAP. Sum signed member contributions within each
   row and output, take the absolute value, sum across outputs and average
   across explained rows. Reduce real and shadow groups the same way. GrootCV
   normalizes their group scores by the combined fold total and preserves
   finite zeros when the total is zero.
3. Compare a group only with shadow groups of the same column count. Use the
   Leshy percentile within that set on each iteration, or the largest
   same-width shadow median divided by `cutoff` in GrootCV. Matching width
   separates the singleton reference from large blocks. Dependence and the
   learner can still affect the score distribution.
4. Require a mapping with nonempty string group names and non-string sequences
   of fitted column labels. A group fit raises `ValueError` before training for
   nonunique input columns, malformed definitions, empty groups, duplicate
   membership within or across groups, a group name colliding with an implicit
   singleton, or any member absent from the fitted input, including a column
   dropped upstream.
   Leshy raises `ValueError` for `importance="native"` or `"pimp"` in group
   mode. The same seed gives identical support in individual and
   all-singleton group mode when using SHAP.
5. Add known-truth designs with correlated substitutes, a large noise group
   beside noise singletons, signal singletons next to a large noise group and
   mixed signal-plus-noise groups. Retain the existing recall and false-feature
   counts, including noise members in mixed selected groups. Report the false
   group count as the number of selected declared groups with no true feature.
   Keep the declared groups and ground-truth blocks distinct in the data.
6. On the signal-singleton design, pair grouped and individual SHAP fits at
   the 192-tree target on the fresh seeds. For each mode, require the lower
   bound of the 95% interval for grouped minus individual singleton recall
   to be at least −0.05. An inconclusive or failing comparison returns to the
   maintainer.
7. Leave association-based grouping for a later milestone. The docs describe
   the open problems with asymmetric Theil's U, signs and undefined pairs.

### D. Exploratory labelling

1. Emit a `UserWarning` for each fitted condition, store its reason in
   `exploratory_reasons_` and set `evidence_["exploratory"]` for the fit.
   Conditions are user-supplied GrootCV folds, non-uniform sample weights and
   unequal group widths. Custom fold index pairs carry no dependence metadata,
   so the warning states that row exchangeability is unverified. Leshy
   documents the exchangeability assumption for the rows passed to its
   internal holdout.
2. Test every warning and reason, including a default case with no extra
   reasons. Document Leshy's nominal probability and GrootCV's empirical
   cutoff for every fit. Add stress designs with a cluster-constant noise
   predictor or an autocorrelated noise predictor, independent of the target
   and true predictors. The benchmark reports the known row dependence
   alongside the fitted labels.

### E. Benchmark and decisions

1. Run the existing full benchmark on the established designs and compare its
   common cells against the committed [M01 baseline](benchmarks/results/baseline-8daac1e/summary.md).
   Use a separate `--profile decision` for M02, with fresh seeds 100–119 and
   only the methods involved in the decisions. Use the original 23
   scenario-task pairs for R1. For R2, add the new stress designs to their
   clustered and temporal families. Run the group comparisons separately.
   Retain the existing outside comparators in the full profile.
2. Use two target tree counts, 96 and 192. Retain the M01 match rule for each
   target. Require each method to have exactly one successful row per
   registered seed in each required cohort. Record trees, elapsed time and
   peak RSS, along with train row counts and augmented feature widths to
   contextualize the tree budget. Before registration, check that Leshy's
   iteration cap `T` lets a feature with one non-hit pass both the
   isolated-feature and iteration corrections. Require
   `binom.sf(T - 2, T, 0.5) <= min(alpha / n_candidates, alpha / T)`.
   Report unmatched cohorts separately. Insufficient matches leave the
   relevant decision inconclusive.
3. Compare the methods with their documented default selector settings in a
   separate panel. Supply Leshy with a task-appropriate LightGBM learner and
   record its settings. Keep the grouped or temporal evaluation splits on
   those designs. This panel assesses sensitivity to selector settings.
4. Pair by scenario, task and seed. Average paired differences with equal
   weight over the applicable scenario-task pairs within each seed. Bootstrap
   those seed averages with 2,000 draws and a fixed RNG seed of 42 for the
   2.5th and 97.5th percentiles. Use raw false-feature counts and recall,
   omitting null cells for recall only. Scale each paired loss difference
   by the common all-feature loss for that cell. An unavailable or
   nonpositive scale leaves that loss comparison inconclusive. Keep
   regression, classification and Poisson loss units separate in reporting.
5. **R1 documented recommendation.** A mode qualifies in a panel when the
   lower bound of its recall difference versus the other mode is at least
   −0.05. Among qualifying modes, prefer fewer false selections, higher
   recall, lower held-out loss and then lower runtime, in that order. For
   two qualifying modes, a metric separates them only if its paired interval
   excludes zero. An unavailable interval at a reached priority makes that
   panel inconclusive. If runtime is reached, measure serial runs with the
   panel's settings in the same environment. Recommend a new winner only
   when both matched panels and the default-settings panel agree. Otherwise
   retain the current documented GrootCV recommendation and report the
   inconclusive result.
6. **R2 BoostAGroota.** Consider deprecation only after a decisive R1 result.
   In both matched panels, require the upper bounds for the recommended
   mode's degradation to be at most 0.25 false features per fit, 0.05 recall
   and 0.01 normalized loss in each registered family. Use ordinary
   regression, ordinary classification, weighted including Poisson, clustered
   and temporal families. Keep BoostAGroota if any required cohort is
   unmatched, any family fails a margin, or BoostAGroota beats both modes
   on the same quality metric in any matched scenario-task cell with both
   95% intervals excluding zero. Otherwise add a `FutureWarning`, a migration
   entry and a removal plan for a later major release.
7. **Grouped permutation benchmark comparator.** Extend the column-wise
   permutation benchmark to the fixed-group designs in C5. Fit once per
   inner split with the existing task-specific loss and sample weights. On
   the validation fold, apply the same seeded row permutation to every
   column in a group and average the increase in loss across shuffles and
   folds, holding each fitted model fixed. The shuffle preserves relationships
   within the group and can disrupt relationships with other groups. Interpret
   the scores as model reliance and label results on dependent rows exploratory.
   [Parr et al.](https://explained.ai/rf-importance/#dealing-with-collinear-features),
   [Au et al.](https://link.springer.com/article/10.1007/s10618-022-00840-5).

   Run this comparator on the same fresh seeds as the SHAP group comparisons.
   For each SHAP selection, take the same number of top-ranked permutation
   groups, breaking ties in fitted group order. Compare group recall, false
   groups and singleton recall beside a large noise block. Score the selected
   columns on the untouched outer test set and report runtime including the
   repeated scoring. Keep these results in the group benchmark tables. C6
   governs the SHAP power check, and R1 and R2 use their registered panels.
   A production permutation option would require a separately approved
   selection rule and null checks.
8. Commit raw results and generated reports under
   `benchmarks/results/m02-<sha>/`, with separate full and decision outputs.
   Record the wheel and harness hashes, package versions, settings and
   seed lists. Cite the applicable result in the method chooser and CHANGELOG.
   Compare historical timing only when execution conditions match.

### Invariants and verification

New acceptance tests cover the M01 pipeline contract for both selectors in
feature and group mode, including cloning, pandas output, weight routing
and joblib round-trips. The original cases remain in the frozen M01 suite.
Keep MRMR, VariableImportance, the threshold selectors, associations,
EnetGLM and LassoFeatureSelection outside the implementation scope.

```sh
uv lock --check
uvx --from ruff==0.17.0 ruff check .
m02_check=$(mktemp -d)
uv build --out-dir "$m02_check/dist"
uv export --locked --group benchmark --group test --no-emit-project -o "$m02_check/requirements.txt"
uv venv --python 3.12 "$m02_check/runtime"
uv pip install --python "$m02_check/runtime/bin/python" -r "$m02_check/requirements.txt" "$m02_check"/dist/*.whl
uv pip check --python "$m02_check/runtime/bin/python"
"$m02_check/runtime/bin/python" -I -m pytest tests -q --tb=short -p no:cacheprovider
uv sync --project benchmarks/powershap --locked --python 3.12
m02_sha=$(git rev-parse --short HEAD)
m02_results="benchmarks/results/m02-$m02_sha"
for m02_profile in smoke full decision; do
  "$m02_check/runtime/bin/python" -I benchmarks/selection.py --profile "$m02_profile" --output "$m02_results/$m02_profile"
  "$m02_check/runtime/bin/python" -I benchmarks/report.py "$m02_results/$m02_profile"
done
uv run --locked --group docs python -m sphinx -W --keep-going -b html docs "$m02_check/html"
```

Add property tests for row permutations, group members moving together
and agreement between evidence and support. Check both decision rules against
simple reference calculations with ties and zero importance. Check the grouped
permutation comparator on a small example with a known weighted loss increase
and verify that it preserves validation inputs. Run the
installed-wheel CI matrix and smoke profile. Full and decision profiles run
manually from an installed wheel with committed outputs. An xhigh independent
review checks M02, followed by review of the combined M01 and M02 diff and a
full-suite run.

---

## M03: GrootCV output order, signals on few rows and group references

**Approved by the maintainer on 2026-12-20, after a Codex plan challenge.**
Risk: **high**. It changes the column order of a public output, GrootCV's
default learner settings and the shadow references in group mode. Depends on:
ARFS 8.1.1, published from tag `8.1.1` at
`5c7c3e110eb188d98b1564d21dbd1f2e44c56e8d`. That release is the reference for
every comparison below. PR units, in order: M03-A, M03-B, M03-C. Each one leaves
the repository releasable.

### Evidence from M02

1. **Output names.** In feature mode, GrootCV's default output follows its
   historical selection order, which sorts the labels in an outer merge.
   `get_support()` and `get_feature_names_out()` follow input order. With
   integer labels a later step has no `feature_names_in_`, so it receives
   names that do not describe its columns. With columns `[3, 1, 2, 0]`,
   `VarianceThreshold` dropped column `3` and `make_fs_summary` reported
   column `0`. `inverse_transform` uses the support-mask order, so it puts
   values in the wrong positions, with string labels as well. ARFS 8.1.1
   fixed the same defect in MRMR and lists this one as a known issue.
2. **Signals on few rows.** In the [decision report](benchmarks/results/m02-b5500ee/decision/summary.md),
   GrootCV recovered the rare regression signal in 20 of 20 fits in both
   matched panels and in 0 of 20 under defaults. The matched panels use the
   registered learner with `min_data_in_leaf=3`. Under defaults, GrootCV's
   internal LightGBM model keeps LightGBM's default of 20 rows per leaf. The
   rare signal is active on 1% of rows, about 14 rows per training fold. A
   development probe on seeds 0–4 recovered the signal in 0 of 5 fits with
   defaults and 5 of 5 with `min_data_in_leaf=3` and `min_data_in_bin=1`.
   The probe is not committed evidence. With non-uniform weights LightGBM
   estimates leaf sizes from the weights: in a LightGBM 4.6.0 probe with
   `min_data_in_leaf=20`, weight 100 on 10 of 1,000 rows produced a 10-row leaf.
3. **Group references.** On group-singletons, GrootCV in group mode made 39
   false group selections in 40 fits: the eight-column noise block 16 times
   and the noise singletons `x2` and `x3` 23 times. Scored one feature at a
   time, GrootCV selected those singletons 8 times. Leshy in group mode
   selected the block once and the singletons never. GrootCV draws one shadow
   per group, so the block is compared with a single shadow and the four
   singletons share a reference from four shadows. Leshy doubles complete
   shadow groups until each width, width one included, has at least five.
   Counts are from the `groups` and `group_features` panels of
   `benchmarks/results/m02-b5500ee/decision/results.json`.

### Decisions for approval

1. GrootCV feature-mode `transform` returns the selected columns in fitted
   input order, the order of `get_support()` and `get_feature_names_out()`.
   `selected_features_` keeps its historical order. This amends
   `_check_support` in the frozen `tests/test_m02_acceptance.py`, which
   asserts the current split, and the historical-order assertion in
   `tests/test_grootcv_output.py`.
2. GrootCV's default internal learner can form a leaf from fewer than 20
   training rows. The exact configuration comes from the B1 ablation and is
   approved before the registered run in B3.
3. In group mode, GrootCV compares each group with at least five shadow groups
   of its width, width one included. This revisits the M02 choice to document
   the single-shadow reference. If C ships, it also amends three frozen M02
   checks that assume one GrootCV shadow per group: the copy count in
   `test_new_group_members_move_together`, `_check_single_draw`, and
   `test_new_grootcv_normalizes_by_the_combined_fold_total`. The amended
   checks verify the registered copy count, one draw per copy shared by all
   its members, reuse of each copy across folds, normalization over all real
   and shadow fold scores, and a reference equal to the largest same-width
   shadow median divided by `cutoff`. The maintainer chose this rule over
   keeping one shadow per singleton, which preserves all-singleton equivalence
   below five columns but leaves the 23 singleton false selections.
4. M03 compares GrootCV configurations and contains no outside-tool or
   equal-compute comparison. Approving M03 defers those parts of S2 to M04.
   M03 commits raw paired rows and generated reports, describes B as a
   default-settings comparison and C as a matched-tree comparison, and
   reports fitted trees, training rows, augmented widths, selection time and
   peak worker RSS.

### Public interface

- No new or renamed parameters. `GrootCV.__init__` and `fit` keep their
  signatures and defaults, apart from the learner defaults in B.
- Changed behavior: the feature-mode `transform` column order (A); the
  LightGBM parameters GrootCV sets when the caller does not (B, if adopted);
  the number of shadow groups per width in group mode and the unequal-width
  warning text (C, if adopted).
- For each learner parameter that B newly defaults, GrootCV supplies the
  default only when neither its canonical key nor a LightGBM alias appears in
  `lgbm_params`, for example `min_child_samples` for `min_data_in_leaf`.
  Precedence for other parameters is unchanged: GrootCV still sets
  `objective`, `verbosity` and `num_threads`.
- New benchmark profiles: `benchmarks/selection.py --profile m03-ablation`
  (B1), `--profile m03-decision` (B3) and `--profile m03-groups` (C3). Each
  run records its source commit, wheel SHA-256 and harness SHA-256. The
  report takes explicit candidate and reference result paths, pairs rows by
  panel, scenario, task and seed, and writes machine-readable gate outcomes.

### A. Output names describe output columns (PR unit M03-A)

1. Audit the ten selectors in the M01 pipeline contract list with unsorted
   string and integer labels, in default and configured pandas output, and in
   configured Polars output with string labels. The `transform` columns equal
   `get_feature_names_out()` and hold the values of those input columns. For
   each selector that has `inverse_transform` (LassoFeatureSelection has
   none), `inverse_transform(transform(X))` on a nonempty selection places each
   selected column at its input position and fills the other columns with
   zeros. A selector that fails is fixed in this unit. MRMR keeps rank order
   in both its names and its output.
2. GrootCV selects by fitted support order through `select_columns`.
   `selected_features_` keeps its historical order. Delete the configured-output
   branch in `GrootCV.transform` if it becomes redundant.
3. A GrootCV step followed by `VarianceThreshold` on integer columns
   `[3, 1, 2, 0]` produces a `make_fs_summary` that marks the column
   `VarianceThreshold` actually dropped. `make_fs_summary` stays unchanged
   unless a failing test shows a cause inside it.
4. An empty selection gives zero output columns and empty names. The existing
   `inverse_transform` behavior for an empty selection is asserted separately
   and unchanged: scikit-learn 1.10.0 raises `ValueError` for a dense input
   with no columns.
5. CHANGELOG "Upgrading" entry: GrootCV feature-mode output follows fitted
   input order. For the historical order, select `X[selector.selected_features_]`.
   Refit persisted pipelines whose later steps were fitted on the old output
   order, or keep running them under 8.1.1.

### B. Signals on few rows (PR unit M03-B)

1. Before editing the selector, register an ablation in
   `benchmarks/DECISIONS.md` and run it from the 8.1.1 wheel with explicit
   `lgbm_params`. Use development seeds 0–19, the 23 established
   scenario-task pairs and GrootCV's other default settings. Arms: the 8.1.1
   defaults, `min_data_in_leaf` 3, `min_data_in_leaf` 10, and each of those two
   with `min_data_in_bin=1`. Report recall, false features, normalized loss,
   fitted trees, runtime and peak memory, with rare-signal recall reported
   separately.
2. The maintainer approves one exact configuration or keeps the current
   default. A one-parameter change is preferred when the results are
   comparable.
3. If a configuration is approved, register a paired comparison with the 8.1.1
   defaults on fresh seeds 200–219, running the same committed harness and
   locked dependencies against separately installed candidate and 8.1.1
   wheels. Require exactly one successful row per arm, scenario, task and
   seed, and pair within scenario, task and seed. Use the M02 bootstrap (2,000
   draws, RNG seed 42) and loss scaling. Degradation is reference minus
   candidate for recall and candidate minus reference for false features and
   normalized loss. Null designs are excluded from recall only. Missing,
   duplicate, failed or mismatched rows, and nonfinite, unequal or nonpositive
   all-feature loss scales make the affected gate inconclusive. Adopt the
   configuration only if both of these hold:
   - The lower bound of the paired rare-regression recall difference is above 0.
   - In each M02 R2 family restricted to the 23 pairs, the upper bounds for
     degradation are at most 0.25 false features per fit, 0.05 recall and 0.01
     normalized loss.
4. Otherwise keep the current default. In that case, the GrootCV docstring and
   the method chooser state the limit and the `lgbm_params` override, citing
   the result.
5. The statistical specification states that, with uniform weights, the
   learner cannot isolate a signal confined to fewer training rows per fold
   than its minimum leaf size, and that weights change the effective leaf size.
   It cites the registered rare-regression result and its scope.

### C. Group references (PR unit M03-C, after the B decision)

1. In group mode, draw complete shadow groups for each width, width one
   included, doubling until that width has at least five, as Leshy does. Each
   shadow group gets one row permutation applied to all its members and is
   reused across folds. Widths that already have five or more keep their
   shadow count. Their scores can still change, because the training matrix
   and the fold normalization include the added shadows.
2. Each width's reference remains the largest same-width shadow median
   divided by `cutoff`. `evidence_` keeps its columns and meaning.
3. Register a paired comparison of the candidate and grouped 8.1.1 on seeds
   200–219 and the four fixed-group designs, in two panels: the M02 C settings
   at the 192-tree target, where both arms must satisfy
   `abs(trees - 192) <= 192 / 21`, and GrootCV's shipping default settings
   including the B outcome. Pilot on development seeds and register the
   compute cost before running the fresh seeds. Intervals are paired candidate
   minus reference, averaging the two tasks within a seed. Adopt C1 only if,
   in both panels:
   - On group-singletons, the upper 95% bound is below 0 for selection of the
     declared eight-column `noise_block` and for total false groups.
   - The lower bound for singleton recall is at least −0.05. This compares
     with grouped 8.1.1; M04 repeats the grouped-versus-individual M02 C6 test.
   - The lower bound for group recall is at least −0.05 on group-correlated,
     group-singletons and group-mixed separately.
   On group-null, report false groups, false features and the share of fits
   that select any group.
4. If a criterion fails or is inconclusive, revert C1, keep the evidence and
   return the result to the maintainer.
5. The warning, docstring and statistical specification describe the
   reference that ships, keyed to the actual shadow count per width. The
   exploratory labels for unequal widths, non-uniform weights and custom folds
   stay.

### Boundary and error cases

- Empty selections: A4.
- All-singleton group mode gives the same support as feature mode when there
  are at least five columns (M02 C4, frozen test with eight columns). Below five
  columns, group mode draws at least five shadows and feature mode one per
  column. Test both.
- A user value for a newly defaulted learner parameter, by canonical key or
  alias, wins and LightGBM reports no conflicting-alias warning. Test canonical
  keys, aliases and partial overrides.
- With an integer `random_state` and one thread, two fits give identical
  support, evidence and output (M01 B4).

### Invariants

- Feature-mode fits reproduce the 8.1.1 support masks, selected names and
  order, fold scores, medians and references at fixed seeds, within the M02 A2
  tolerances. The only exception is the B learner change, for fits that do not
  set the changed parameters. Fits that set every changed parameter to its
  8.1.1 value reproduce 8.1.1.
- Leshy, BoostAGroota, MRMR and the other selectors keep their behavior unless
  A1 finds the same defect.
- The frozen M01 suites pass unedited. The frozen M02 suite passes with only
  the approved amendments.
- Results under `benchmarks/results/m02-b5500ee/` do not change. Regenerating
  the M02 report in a scratch directory with the 8.1.1 renderer and evaluator
  matches the committed files byte for byte.

### Verification

Every PR unit:

```sh
uv lock --check
uvx --from ruff==0.17.0 ruff check .
m03_check=$(mktemp -d)
uv build --out-dir "$m03_check/dist"
uv export --locked --group benchmark --group test --no-emit-project -o "$m03_check/requirements.txt"
uv venv --python 3.12 "$m03_check/runtime"
uv pip install --python "$m03_check/runtime/bin/python" -r "$m03_check/requirements.txt" "$m03_check"/dist/*.whl
uv pip check --python "$m03_check/runtime/bin/python"
"$m03_check/runtime/bin/python" -I -m pytest tests -q --tb=short -p no:cacheprovider
git diff 8.1.1 -- tests/test_m02_acceptance.py  # only the approved amendments
uv run --locked --group docs python -m sphinx -W --keep-going -b html docs "$m03_check/html"
```

M03-B and M03-C also install the released 8.1.1 wheel, checked against its
`SHA256SUMS`, into a second environment from the same requirements. The
committed harness runs the registered profile in both environments into
`benchmarks/results/m03-<harness sha>/`, B1 before any selector edit. The
report then evaluates the gates from the two result paths. Run the
installed-wheel CI matrix and the smoke profile on the final configuration. An
xhigh independent review checks each PR unit. Release note: A changes
GrootCV's output column order (CHANGELOG "Upgrading" entry), and B or C, if
adopted, can select different features. Choose the version under SemVer at
release.

---

## M04: Equal-compute mode decision

**Approved by the maintainer on 2026-12-24.** Risk: **medium**. It changes the
benchmark protocol and the documented recommendation. Package code changes
only if R2 adds the BoostAGroota deprecation that M02 E6 already specifies.
Depends on: M03 merged. PR unit: M04.

### Evidence from M02

1. All 32 unmatched cohorts were Leshy fits. Leshy stops once every unit is
   decided; for example, it fitted 128 trees against the 192-tree target in
   clustered regression. The registered rule required every fit to land
   within `target / 21` of the target. The matched R1 panels, R2 and Leshy's
   C6 check were therefore inconclusive, and S2's equal-compute comparison
   remains open.
2. Leshy's decisions are final once made. `Leshy._do_tests` updates only
   undecided units, and the loop stops when none remain. Further iterations
   could not change support.
3. The default-settings panel gave Leshy the registered learner (7 leaves,
   depth 3, `min_data_in_leaf=3`, 100 trees), while GrootCV used its internal
   LightGBM defaults. The two modes were compared on different learners.

### Approved decisions

1. A fit that stops early because every unit is decided counts as matched.
2. In the default-settings panel, Leshy's learner uses the LightGBM parameters
   GrootCV applies by default after M03, keeping 100 trees.
3. M04 compares ARFS's own methods only. The outside-tool comparison that S2
   requires, which M03 decision 4 deferred to M04, moves to M05. S2 stays open
   until M05 is done.

### Public interface

- `results.json` rows gain `stopped_resolved`, true when a selector stopped
  because every unit was decided. Reports show it beside the fitted trees.
- New benchmark profile: `benchmarks/selection.py --profile m04-decision`.
- No package API changes unless R2 deprecates BoostAGroota.

### A. Matching rule

1. A fit matches a target when its fitted trees are within `target / 21` of
   the target, or when it fitted fewer trees and `stopped_resolved` is true.
   Any other early stop remains unmatched.
2. A test on the registered Leshy settings shows that running the remaining
   iterations after every unit is decided leaves `get_support()`,
   `selected_features_` and the evidence decisions unchanged.
3. Runtime comparisons charge each fit only the work it actually performed.
   Report fitted trees for every row.

### B. Registered rerun

1. Register the M04 protocol in `benchmarks/DECISIONS.md` before running:
   fresh seeds 300–319 and the M02 R1, R2 and C6 scenarios, panels, bootstrap
   and rules, changed only by A1 and decision 2.
2. Run from the installed M03 wheel and commit the outputs under
   `benchmarks/results/m04-<sha>/decision/`.
3. Apply R1, R2 and C6 as worded in M02 E5, E6 and C6. If R1 selects a new
   recommendation, update the method chooser, README and CHANGELOG. If R2
   qualifies BoostAGroota for deprecation, add the `FutureWarning`, the
   Upgrading entry and a removal plan for a later major release.
4. If any cohort is still unmatched, the affected decision stays inconclusive
   and returns to the maintainer. Do not change the protocol during the run.

### Boundary and error cases

- A Leshy fit that reaches its iteration cap with undecided units is matched
  only by the tree-count rule.
- A selector that never sets `stopped_resolved` is matched only by the
  tree-count rule.
- Rows missing for any registered seed leave their cohort unmatched, as in M02.

### Invariants

- The committed M02 results and their regenerated reports stay byte for byte
  identical.
- Package behavior is unchanged except for an R2 deprecation.
- The frozen M01 and M02 suites pass, with only the amendment approved in M03.

### Verification

```sh
uv lock --check
uvx --from ruff==0.17.0 ruff check .
m04_check=$(mktemp -d)
uv build --out-dir "$m04_check/dist"
uv export --locked --group benchmark --group test --no-emit-project -o "$m04_check/requirements.txt"
uv venv --python 3.12 "$m04_check/runtime"
uv pip install --python "$m04_check/runtime/bin/python" -r "$m04_check/requirements.txt" "$m04_check"/dist/*.whl
"$m04_check/runtime/bin/python" -I -m pytest tests -q --tb=short -p no:cacheprovider
m04_sha=$(git rev-parse --short HEAD)
"$m04_check/runtime/bin/python" -I benchmarks/selection.py --profile m04-decision --output "benchmarks/results/m04-$m04_sha/decision"
"$m04_check/runtime/bin/python" -I benchmarks/report.py "benchmarks/results/m04-$m04_sha/decision"
uv run --locked --group docs python -m sphinx -W --keep-going -b html docs "$m04_check/html"
```

An independent review at high effort checks M04, followed by a review of the
combined M03 and M04 diff and a full-suite run.

---

## M05: Outside-tool comparison

**Not specified. Do not implement.** The maintainer moved this work out of M04
on 2026-12-24. It covers the part of S2 that asks for current ARFS and outside
tools at equal compute. Tools stop and spend compute differently, so the
specification must first define how their compute is matched. It also needs
acceptance criteria, a risk tier and maintainer approval.

---

## M06: Variable-level selection for GLMs

**Draft for maintainer approval. Do not implement before the decisions below are
approved.** Risk: **medium**. It adds a numerical solver and public parameters.
Existing column-level selection does not change. Depends on: the
`PatsyTransformer` string-column fix. It does not depend on M05. PR units: M06-A
(solver and explicit groups), M06-B (inference from Patsy), M06-C (benchmark,
default criterion and documentation).

### Problem

LassoFeatureSelection penalizes each encoded column on its own. It can keep some
levels of a categorical variable and drop others, and the result depends on the
coding, for example on the reference level. The user should be able to select
the original variable: all its columns or none.

### Prototype evidence

An uncommitted prototype on simulated data motivates this draft. It is not a
registered benchmark, and no documentation or CHANGELOG claim may rest on it. It
used four categorical variables, a five-column spline and four numeric columns.
The "column" rows used a fast lasso stand-in for the current selector, which
chose the same columns in three small checks (one of them selected nothing).

1. Share of 8 datasets of 1,000 rows, per family, in which three equivalent
   codings (first level as reference, last level as reference, sum coding) gave
   the same variables:

   | Method, tuned by BIC | Gaussian | Poisson | Binomial |
   | --- | --- | --- | --- |
   | Column lasso | 62% | 12% | 50% |
   | Group lasso, standardized columns | 62% | 88% | 38% |
   | Group lasso, orthonormalized groups | 100% | 100% | 100% |

2. BIC was too strict for groups on Poisson data with 4,000 rows: it kept 46% of
   the true variables, against 100% for AIC and for five-fold deviance (6
   datasets).
3. With 1,000 rows, group selection often missed a variable in which only one of
   eight levels had an effect. Column-level selection found it more often.
4. The current selector took 14 to 26 seconds in the five completed trials on 600
   rows and 33 or 37 columns, with several unconverged penalties each. The prototype solver took 0.2 to 1.2
   seconds.

### Decisions for approval

1. **One class, two levels.** Add `groups` to LassoFeatureSelection. The default
   `None` keeps column-level selection. Do not add a second selector class.
2. **Orthonormalize each group.** Penalize each group in a weighted orthonormal
   basis of its columns, scaled by the square root of its rank. Standardizing
   columns alone does not make the selection independent of the coding.
3. **Write a small solver in ARFS.** statsmodels 0.15 has no group penalty. skglm
   has group losses for Gaussian, binomial and Poisson only, without observation
   weights, while ARFS supports six families with weights. Use skglm only as an
   optional reference outside the runtime dependencies.
4. **Infer groups only from Patsy metadata.** Raise an error when it is missing or
   does not match the columns. Never guess from column names: one-hot encoding
   `a` and `a_x` can give two columns called `a_x`.
5. **Leave tests out.** Do not add likelihood ratio or Wald tests. Their p-values
   are not valid after selection on the same data.
6. **Let the benchmark set the grouped criterion.** Add `score="aic"`. Change the
   default `score` to `None`, which means `"bic"` for column-level selection, as
   today, and the winner of C3 for groups. An explicit value always applies.

### Public interface

- `LassoFeatureSelection(..., groups=None)`, keyword-only. Accepts:
  - `None`: column-level selection.
  - a mapping from group names to column labels, with the rules Leshy and GrootCV
    already use (`resolve_groups`): unlisted columns are single-column groups.
  - `"infer"`: one group per Patsy term of the input.
- `EnetGLM(..., groups=None)` and `grid_search_cv(..., groups=None)`,
  keyword-only: `None` or a mapping.
- New fitted attributes, set only when `groups` is given: `groups_`, a dictionary
  from group name to a tuple of column names, and `selected_groups_`, an array of
  group names in input order. Both hold plain labels, no Patsy objects.
- `score` also accepts `"aic"`, in both modes. `grid_search_cv` uses the same
  `score` values and default as LassoFeatureSelection.
- `selected_features_`, `support_`, `transform`, `get_feature_names_out` and
  `make_fs_summary` stay column-based and contain every column of a selected
  group.

### Statistical specification (S1)

- **Objective.** For group g with orthonormal basis coefficients b_g and rank r_g,
  minimize -loglike/n + alpha * sum_g sqrt(r_g) * ||b_g||_2, with unit scale and
  the existing variance weights. n counts positive-weight rows. The intercept is
  not penalized and belongs to no group.
- **Basis.** With an intercept, use the weighted-centered columns of the group.
  Without one, use the uncentered columns. Scale the basis Q_g so that
  Q_g' W Q_g / sum(w) is the identity, where W holds the observation weights. Each
  basis column then has unit weighted mean square, as in the existing column
  standardization, so a single-column group gets the existing lasso penalty. Drop
  directions that are numerically zero, so redundant one-hot columns do not raise
  the penalty.
- **Decision rule.** A group is selected when b_g is nonzero at the chosen
  penalty. All its columns then enter the existing unpenalized refit.
- **Null hypothesis and error rate.** None. This is penalized model selection, not
  a test. The docstring states that it controls no false-selection rate, and that
  refit p-values are not valid after selection.
- **What does not depend on the coding.** With an intercept, two codings of a
  group that span the same centered columns give the same selected groups and
  the same fitted means. This does not cover different spline degrees of freedom,
  merged levels, models without an intercept whose codings span different
  spaces, or interactions whose main effects differ.

### A. Solver and explicit groups (PR unit M06-A)

1. The solver supports every family and link that EnetGLM accepts, and observation
   weights. It stops when the largest violation of the optimality conditions is
   at most 1e-6 times alpha_max. If it reaches its iteration limit first, it
   raises a `ConvergenceWarning` and records `converged=False`.
2. For each family's default link, test code that shares nothing with the solver
   recomputes the optimality conditions, with and without weights.
3. With only single-column groups and well-conditioned data, coefficients match
   converged statsmodels lasso fits within 1e-5.
4. alpha_max is the largest value of ||score of b_g|| / sqrt(r_g) divided by n, at
   the intercept-only model. With an intercept, the solver starts from that model
   at the largest penalty, then starts each smaller penalty from the previous
   solution. If alpha_max is finite and positive, no group is selected at
   alpha_max and at least one is at 0.99 of it. If alpha_max is zero or not
   finite, or the model has no intercept, keep the existing fallback to the fixed
   penalty grid. With a zero alpha_max, the intercept-only model meets the
   optimality conditions at every penalty, so the solver selects no group.
   Some family and link pairs, such as Gaussian with a log link, are not convex.
   There the solution meets the optimality conditions but may not be the global
   minimum. The documentation says so, and no test claims a global minimum.
5. Treatment coding with two different references, sum coding, Helmert coding and
   full one-hot columns select the same groups for every family, with and without
   weights. Refit predictions agree within 1e-6 relative.
6. Each group is kept or dropped whole, including a group that contains an
   all-zero column or a column whose refit coefficient is zero. A group of rank
   zero is never selected.
7. AIC and BIC count the rank of the refit design, the intercept included, as
   today.

### B. Inference from Patsy (PR unit M06-B)

1. `PatsyTransformer` followed directly by `LassoFeatureSelection(groups="infer")`
   works in a `Pipeline`, `cross_val_score` and `GridSearchCV`. Groups are
   resolved again at each fit, so training on a fold without a rare level works.
   Scoring rows with that level requires a pandas categorical column that declares
   every level. Patsy then keeps the full design: under treatment coding, an absent
   non-reference level gives an all-zero training column, and an absent reference
   level makes the other levels' columns sum to the intercept. For text columns,
   Patsy raises an error on a level absent from training, and M06 keeps that
   behavior. Test all three cases, and document the categorical column as the
   recommended input.
2. Read `X.design_info` before any copy. Require its column names to equal the
   input's columns, in order: an in-place column drop leaves stale metadata. If it
   is absent or does not match, raise a `ValueError` that names both remedies:
   place the selector directly after `PatsyTransformer`, or pass a mapping.
3. A group is one Patsy term, named after it: `C(region)`, `bs(age, df=5)`. Terms
   that reuse a variable, such as `x + I(x**2)`, stay separate. The documentation
   shows how to join them with a mapping. The intercept term is left out.
4. A term with more than one factor raises a `ValueError` that asks for a mapping.
   Group lasso can keep an interaction without its main effects, so automatic
   grouping would hide that choice.

### C. Benchmark, criterion and documentation (PR unit M06-C)

1. Register the protocol in `benchmarks/DECISIONS.md` before any decision fit.
   Pilot on seed 0 only, and use seeds 400–419 for the decision.
2. Cover Gaussian, binomial, Poisson with exposure weights, and Gamma, at 1,000
   and 5,000 rows. Include a categorical variable with many small effects, one
   with a single active level, rare levels, a spline, two associated categorical
   variables, and noise variables with 6, 12 and 50 levels. Compare column-level
   selection and grouped selection under BIC, AIC and five-fold deviance. Report
   variable recall, false variables, held-out deviance, agreement across
   codings, unconverged fits, runtime and peak memory.
3. Choose the grouped criterion as follows. Average held-out deviance, divided by
   that of the intercept-only model, equally over scenarios within each seed.
   Take the criterion with the lowest mean, plus any whose paired 95% bootstrap
   interval against it includes zero. Among those, choose the fewest false
   variables. Break a tie in the order BIC, AIC, deviance.
4. Update the Lasso section of the methods overview, the Lasso tutorial, the
   method chooser and the README. Explain when to select levels instead, and that
   group selection can miss a variable in which only one level matters.

### Boundary and error cases

- `groups` with `L1_wt` other than 1, or with a vector `alpha`, raises a
  `ValueError` in EnetGLM. `alpha=0` fits every group of positive rank.
- Unknown, repeated or empty group members raise the existing `resolve_groups`
  errors. Any string other than `"infer"` raises a `ValueError`.
- A constant column used as the intercept cannot belong to a group of several
  columns. Raise a `ValueError`.
- A group with more columns than rows, or two collinear groups, must fit without
  an error. Which of two collinear groups is kept is not guaranteed.
- A mapping names encoded columns. If a training fold lacks a level and the
  encoder drops its column, the mapping raises an error. The documentation
  recommends declaring every level in a pandas categorical column (see B1), or an
  encoder with fixed categories.
- An intermediate penalty step that leaves the family's valid range of means is
  shortened. It never yields a nonfinite result.

### Invariants

- With `groups=None`, the selected columns, coefficients and criteria are identical
  to the base commit on fixtures frozen before the implementation.
- Leshy, GrootCV and every other selector are unchanged.
- No new runtime dependency.
- Existing GLM tests pass without edits.

### Not included

- Hierarchy between interactions and main effects, sparse group lasso, fused
  levels, and group elastic net.
- Moving column-level selection to the new solver. The prototype suggests it would
  be much faster, but it can change existing selections. See Later candidates.

### Verification

```sh
uv lock --check
uvx --from ruff==0.17.0 ruff check .
m06_check=$(mktemp -d)
uv build --out-dir "$m06_check/dist"
uv export --locked --group benchmark --group test --no-emit-project -o "$m06_check/requirements.txt"
uv venv --python 3.12 "$m06_check/runtime"
uv pip install --python "$m06_check/runtime/bin/python" -r "$m06_check/requirements.txt" "$m06_check"/dist/*.whl
"$m06_check/runtime/bin/python" -I -m pytest tests -q --tb=short -p no:cacheprovider
uv run --locked --group docs python -m sphinx -W --keep-going -b html docs "$m06_check/html"
```

M06-C adds the registered benchmark command and its committed report. Each PR unit
gets an independent review at high effort.

---

## Later candidates

These are not milestones until the maintainer approves a specification.

- Association-based automatic grouping, deferred in M02 C7. Plan it after M04
  settles the shadow references it would rely on.
- Removal of BoostAGroota. Decide it after a new benchmark, because several bugs
  were fixed since the last one (maintainer decision of 2026-12-31).
- Using the M06 solver for column-level GLM selection too. The current backend was
  slow and did not always converge in the M06 prototype, but switching can
  change existing selections.
- Retiring `tests/selection_screen.py`, which duplicates the registered
  harness and is kept only to reproduce the historical R33 review evidence.

## Releases

ARFS 8.1.1 publishes M01 and M02 together. PyPI and GitHub were at 6.0.1, so
it also delivers the unreleased 7.0.0, 8.0.0 and 8.1.0 changes, and its
release notes direct 6.0.1 users to their Upgrading entries. ARFS 9.0.0
publishes M03 and M04. It is a major version because GrootCV's default output
order and its grouped selections change. Each later
milestone is released after it merges, with a version chosen under SemVer for
its public changes.
