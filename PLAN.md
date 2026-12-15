# ARFS plan: reproducible pipelines and a shared shadow engine

Status: **M01 merged. M02 approved.**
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

## Release timing

Decide separately whether to publish the prepared 8.0.0 before or after M02.
Reassess versioning against the final public changes if the releases are separate.
