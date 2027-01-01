# Changes

# Unreleased

## Upgrading

- ARFS now requires Python 3.12 or later. The last version for Python 3.11 is 9.0.1.
- The `arfs.benchmark` module has been removed, with `sklearn_pimp_bench`,
  `compare_varimp` and `highlight_tick`. For permutation importance, call
  `sklearn.inspection.permutation_importance` on a fitted model and held-out
  rows. To compare importance methods, fit Leshy or BoostAGroota once for each
  `importance` value.
- These functions have been removed because nothing in ARFS used them:
  - `arfs.association`: `wcorr` and `plot_association_matrix_int`. Use
    `weighted_corr(x, y, w, method="pearson")` and `plot_association_matrix`.
  - `arfs.feature_selection.lasso`: `drop_existing_sm_constant_from_df`.
  - `arfs.gbm`: `gbm_flavour`.
  - `arfs.preprocessing`: `highlight_discarded`. Use `print_fs_summary` for a
    colored summary.
  - `arfs.utils`: `set_my_plt_style`, `is_xgboost`, `is_list_of_bool`,
    `is_list_of_int` and the `qualitative_colors` list.
- `family="tweedie"` in `EnetGLM`, `LassoFeatureSelection` and `grid_search_cv`
  now uses a variance power of 1.5. It used to be 1, which is Poisson variance.
  Set the new `tweedie_power` parameter to choose another value from 1 to 2, or
  1 for the previous variance.
- With `family="gamma"` or `"tweedie"`, `score="bic"` can select different
  features. See Fixes.

- `LassoFeatureSelection`, `EnetGLM` and `grid_search_cv` treat columns of the
  pandas `category` type and text columns as categories. They used to read numeric
  categories, and text that contains numbers, as numbers. Convert such a column to
  a numeric type to keep that behavior.

## Additions

- `StepwiseFeatureSelection` selects whole variables for a GLM. A categorical
  variable or a spline enters or leaves with all its columns. The search starts
  from both the empty and the full model, can swap or pair variables, and does not
  depend on the column order. `evidence_`, `models_` and `starts_` show why each
  variable was kept and how close the alternatives were.
- `LassoFeatureSelection`, `EnetGLM` and `grid_search_cv` accept `groups` for the
  group lasso: a mapping from variables to columns, or `"infer"` for the terms of
  `PatsyTransformer`. The selection does not depend on the reference level.
  Without `groups`, results for numeric columns do not change.
- `StepwiseFeatureSelection`, `LassoFeatureSelection`, `EnetGLM` and
  `grid_search_cv` accept tables with text or categorical columns. Each of these
  columns is one variable, encoded internally, and the selectors return the
  original column.
- `score="aic"` in `LassoFeatureSelection` and `grid_search_cv`, and
  `score="level"` with `groups`, which uses the criterion of
  `StepwiseFeatureSelection`.

## Fixes

- With `family="gamma"` and the default or the identity link, the lasso selected
  columns from a fit with impossible means, and the final model often predicted
  negative values while it reported convergence. `LassoFeatureSelection`,
  `EnetGLM` and `grid_search_cv` now keep every fitted mean positive. The same
  applies to `link="inverse_squared"`. Selections with these links can change;
  results with `link="log"` do not. `EnetGLM.score` returns minus infinity if a
  prediction on new data is impossible. A vector `alpha` must leave the intercept
  without penalty for these links.
- `EnetGLM`, `LassoFeatureSelection` and `grid_search_cv` accept boolean columns
  next to numeric ones, as `pandas.get_dummies` returns them. They used to raise
  "Pandas data cast to numpy dtype of object".
- For Gamma and Tweedie, `score="bic"` in `LassoFeatureSelection` and
  `grid_search_cv` compares all penalties on one common dispersion. Each
  candidate used to be scored with its own estimate, so a feature that lowered
  the deviance could still worsen BIC. A real Tweedie signal could be dropped,
  and noise could be kept when a Gamma response was not truly Gamma. The search
  does not use `EnetGLM.bic_` for these families, because that value keeps the
  fit's own dispersion. `EnetGLM` also records `n_params_`, the rank of the
  selected design.
- `PatsyTransformer` accepts text in pandas string columns (`str` and `string`)
  and in arrays. It used to raise "Cannot interpret '<StringDtype...>' as a data
  type". Pandas 3 uses `str` for text by default, so ordinary text columns
  failed. Results match those for `object` columns.

# 9.0.1

- `CollinearityThreshold` accepts a `functools.partial` of a symmetric measure,
  such as `partial(weighted_corr, method="pearson")` or `partial(cramer_v)`. It
  used to raise "Index contains duplicate entries, cannot reshape", because the
  partial hid the measure's `is_symmetric` marker and each pair was computed
  twice. `association_matrix` no longer repeats those pairs in its rows. A
  partial that sets its own `is_symmetric` keeps that value.
- The tutorials, their saved outputs and the upgrade links match ARFS 9.0.
  The MRMR comparison explains why MRMR can pick a near-copy over a
  weak signal. CI now runs every notebook from start to finish.

# 9.0.0

## Upgrading to 9.0

- GrootCV's default feature-mode `transform` returns the selected columns in
  fitted input order, the order of `get_support()` and
  `get_feature_names_out()`. It used to return them in the order of
  `selected_features_`, which can differ. `inverse_transform` then put values
  in the wrong columns, and with integer column labels `make_fs_summary` could
  report the wrong feature as dropped by a later step. Configured pandas and
  Polars output already used input order and is unchanged.
  `selected_features_` keeps its order: select `X[selector.selected_features_]`
  for the previous column order. Refit persisted pipelines whose later steps
  were fitted on the previous output order, or keep running them under 8.1.1.
- GrootCV with `groups` can select different features. It now compares each
  group with at least five shadow groups of its width, singletons included,
  and draws eight for a group that is the only one of its width. It used to
  draw one shadow per group. In the paired comparison with 8.1.1
  (`benchmarks/results/m03-e1d387b/groups/candidate/summary.md`), an
  eight-column noise group was kept in 6 of 40 default fits instead of 24, with
  unchanged recall on strong signals. Group fits take longer, because the added
  shadows widen the training matrix. The unequal-width warning in
  `exploratory_reasons_` now states the number of shadow groups at each width.
  Feature mode is unchanged. Refit grouped selectors to use the new reference,
  or stay on 8.1.1 to reproduce earlier selections.
  If `lgbm_params` lists columns for a grouped fit, extend those lists to the
  added shadow columns first. Three columns with one group of two now train on
  27 columns instead of 6. `monotone_constraints` and `feature_contri` of the
  old length raise `LightGBMError`. An old `interaction_constraints` raises
  nothing, but the added shadows go unused and the reference stays weak. The
  `groups` entry of the GrootCV docstring gives the column order.

## Release details

- GrootCV remains the recommendation for feature selection, and BoostAGroota
  remains available. A new comparison on fresh seeds counts a Leshy fit that
  stops once every feature is decided as matched, and gives both selectors the
  same LightGBM parameters under default settings. No fit missed its tree
  budget. Leshy kept fewer noise features at equal tree budgets, and GrootCV
  kept fewer under default settings, so there is no overall winner. Under
  these default settings, both recovered the rare regression signal in 0 of 20
  fits. In the 8.1.1 comparison, where Leshy used a different learner on other
  seeds, it recovered that signal in 20 of 20.
  [Equal-compute decision report](benchmarks/results/m04-458fedf/decision/summary.md).
- Isolation sampling now distinguishes categories such as `1` and `"1"` that
  have the same text. A category found only in zero-weight rows retains
  the unseen code `-1` even when its text matches a fitted category.
- GrootCV keeps its learner defaults. Its docstring, the method chooser and
  the statistical specification now state that LightGBM's default
  `min_data_in_leaf` of 20 rows can hide a signal confined to fewer training
  rows per fold. A smaller value in `lgbm_params` can improve recovery. In the
  M03 learner ablation (`benchmarks/results/m03-23a0fa9/ablation/`), a rare
  regression signal was found in 0 of 20 fits by default and 20 of 20 with
  `min_data_in_leaf=3`.
- Feature selectors keep exact column labels when a nullable integer column
  index holds a missing label. Such an index turned its labels into floats, so
  distinct integers above 2**53 shared a name, and most selectors failed or
  reported the wrong columns. `feature_names_in_` and the output names now hold
  the labels as objects.
- More selectors accept a `None` or `pd.NA` label among string column labels.
  With pandas 2, `CollinearityThreshold`, `MinRedundancyMaxRelevance` and
  `VariableImportance` raised on `pd.NA`; every selector now accepts both.
  With pandas 3, `CardinalityThreshold`, `CollinearityThreshold`,
  `UniqueValuesThreshold` and `VariableImportance` now accept both, while
  `GrootCV`, `LassoFeatureSelection`, `MinRedundancyMaxRelevance` and
  `MissingValueThreshold` still raise.
- `inverse_transform` keeps missing and infinite values in the selected
  columns, for every selector that has one. It used to raise scikit-learn's
  "Input contains NaN" error.
- `VariableImportance`, `OrdinalEncoderPandas`, `TreeDiscretizer` and
  `TreeGrouper` accept a nullable integer column index at transform. They used
  to reject the columns they were fitted on. The transformers compare exact
  labels, so they still reject reordered columns whose labels share a float.
- `get_feature_names_out(input_features)` compares labels as objects in every
  selector and in `OrdinalEncoderPandas`, `TreeDiscretizer`, `TreeGrouper` and
  `IntervalToMidpoint`. With a `pd.NA` label it used to raise a `TypeError`, so
  a pipeline over such columns could not report its feature names. Given
  `input_features`, selectors and `OrdinalEncoderPandas` now return the fitted
  names, as without them, so integer labels keep their integer dtype. Selectors
  no longer reject their own names when a label is `NaN`, and these checks, like
  the transformers' column checks, tell a `None` label from a `NaN` one.
- GrootCV, Leshy and BoostAGroota accept column labels that match a shadow name
  once LightGBM replaces spaces with underscores, such as `ShadowVar3` beside
  `ShadowVar3 ` with a trailing space. LightGBM used to raise an error for a
  duplicate feature name.
- The test dependencies include Polars, so CI runs the Polars output tests.

# 8.1.1

- MRMR's `get_feature_names_out()` returns the selected names in rank order,
  the column order of `transform`. Configured pandas and Polars output keep
  that order with each value under its own feature name. `inverse_transform`
  returns each selected column to its input position. With integer column
  labels, `make_fs_summary` no longer reports the wrong feature as dropped by
  a step after MRMR.
- `make_fs_summary` tracks feature identity when consecutive pipeline steps
  report the same feature names in a different order.
- Leshy and GrootCV accept pandas indexes and one-dimensional NumPy arrays of
  group members. GrootCV's unequal-width warning explains the single-shadow
  reference for groups of a unique width.
- GrootCV remains the recommendation for feature selection, and BoostAGroota
  remains available. The default-settings comparison favored GrootCV. Some fits
  missed the registered tree budgets, leaving both tree-budget comparisons
  inconclusive. In rare-signal regression under defaults, GrootCV recovered the
  signal in 0 of 20 fits, compared with 20 of 20 for Leshy.
  [Decision benchmark report](benchmarks/results/m02-b5500ee/decision/summary.md).

# 8.1.0

- Leshy and GrootCV share shadow generation and expose `evidence_` with
  decisions, importances, shadow references and resample statistics. Use
  keyword-only `groups` for fixed groups of columns and read `exploratory_reasons_`
  for conditions that limit interpretation. [Statistical specification](docs/statistical_spec.rst)
- Leshy and GrootCV emit a `UserWarning` for non-uniform observation weights
  or unequal group widths. GrootCV also warns when supplied custom folds.
- GrootCV keeps selected values under their original feature names when
  scikit-learn is configured for pandas or Polars output.
- GrootCV identifies categorical features by position even when integer column
  labels differ from their positions. Refitting on such inputs can change the
  selected features.
- The full benchmark compares selectors across 4,140 fits on simulated data.
  [Full benchmark report](benchmarks/results/m02-b5500ee/full/summary.md).

# 8.0.0

## Upgrading to 8.0

- ARFS requires Python 3.11 or later.
- `make_fs_summary(pipeline)` returns a pandas DataFrame with features in its
  index and nullable `Int8` step columns. Read the values directly from the
  DataFrame in place of `summary.data`. Use `print_fs_summary(summary)` to print
  the kept, dropped and absent labels with Rich.
- `arfs.feature_selection.summary.highlight_discarded` has been removed. Use
  `print_fs_summary` for terminal colors. For styled HTML, install Jinja2
  separately and use the returned DataFrame's `.style` accessor.
- `gower_topn` and `smallest_indices` have been removed. For nearest neighbors
  without an identifier key, compute the query distances and sort the finite
  locations in input order for ties. Pass a one-row frame or array, converting
  a Series with `query.to_frame().T`. The old implementation is available at
  [commit `8daac1e`](https://github.com/ThomasBury/arfs/blob/8daac1eadaf8a50423b77e62e64523221856da99/src/arfs/sampling.py#L396).
  The maintainer's local `reference/gower-topn` branch points to that commit.
  The recipe returns fewer than `n` positions when too few distances are finite.

  ```python
  import numpy as np

  from arfs.sampling import gower_matrix

  distances = gower_matrix(X, query)[:, 0]
  eligible = np.flatnonzero(np.isfinite(distances))
  indices = eligible[np.argsort(distances[eligible], kind="stable")[:n]]
  ```

## Release details

- `IntervalToMidpoint` and `PatsyTransformer` support pandas output through
  `set_output(transform="pandas")`. `OrdinalEncoderPandas` can route sample
  weights to the next pipeline step.
- The benchmark suite includes a smoke profile and a committed 20-seed baseline
  for comparing feature selectors. [Baseline report](benchmarks/results/baseline-8daac1e/summary.md).

# 7.0.0

## Upgrading to 7.0

- **Leshy keeps the estimator's own number of trees.** `n_estimators` now defaults to `None` instead of 1000, so the tree count stays paired with the estimator's learning rate: library defaults give 100 trees for LightGBM and scikit-learn forests. Robust importance needs enough boosting, not the most accurate model. On the known-truth Friedman design (5 informative and 15 noise columns, 15 seeds), LightGBM's own 100 trees found all informative features in every seed and kept 0.93 noise columns on average, against 0.87 with 1000 trees, in 81 s instead of 880 s. Selections can still change: pass `n_estimators=1000` to restore the previous fits. If you lowered the estimator's learning rate, raise its tree count or use early stopping. Leshy now also runs with estimators that reject an `n_estimators` override, such as CatBoost configured with `iterations` and `HistGradientBoostingRegressor`, which failed in 6.0.
- **GrootCV explains at most 2,000 training rows per fold.** SHAP contributions took most of a GrootCV fit (89% at 50,000 rows) and grow with the rows explained, while on most data the mean absolute contribution that GrootCV ranks settles with a few thousand rows. The new `max_shap_rows=2000` draws that many training rows per fold at random, without replacement and from `random_state`; real and shadow features share them. Folds with fewer training rows are explained in full, as before. On 50,000 rows a fold took 8.8 s instead of 63.9 s, SHAP 2.9 s instead of 58 s. On 5,000 rows with 5 strong, 2 weak and 30 noise columns (10 seeds), GrootCV selected the same features as with every row on every seed, in 510 s instead of 899 s; with a pure-noise target it kept 0.6 columns on average against 0.7. Selections can still change on large data, most likely for a feature that matters only on rare rows: with 20 such rows in a 100,000-row fold, a 2,000-row sample misses all of them about two times in three. Raise `max_shap_rows`, or pass `None` to explain every training row.

## Release details

- **Early stopping for Leshy.** `early_stopping_rounds` (LightGBM and CatBoost) stops each fit when the validation part of the 75/25 split, which also supplies the SHAP or permutation rows, has not improved for that many rounds, and computes importance with the best iteration; `n_estimators` is then a cap. LightGBM DART models are rejected, since DART cannot stop early. The validation loss uses the estimator's metric and its sample and class weights. With `importance="native"`, the model is fitted on the training part of the split instead of all rows. Shadow and real features share the validation rows: on null targets, early stopping kept 0.80 columns on average against 1.27 with 100 fixed trees. At a learning rate of 0.01, 100 fixed trees detected a weak signal in 7% of iterations; early stopping, with about 960 trees, in 93%.
- Permutation importance in Leshy and BoostAGroota scores in one process instead of starting workers on every iteration: tree models already predict on several threads. Values are unchanged; an iteration took 28 s instead of 42 s on four cores.
- GrootCV no longer scores the training rows during boosting. Early stopping only reads the validation rows, so the stopping round is unchanged; training is slightly faster.

# 6.0.1

- **Faster association statistics.** Built-in Theil's U, correlation ratio and Pearson/Spearman now run in one NumPy process. Each categorical pair's joint weights come from one `bincount` over its level codes, with a sort for pairs that have more than four level combinations per row. Each categorical column's group sums for every numeric column come from one sparse product. Numeric columns are centered in place before one matrix product. On 50,000 rows, with BLAS on one thread, `association_matrix` takes 0.5 s instead of 2.4 s for 50 ten-level columns, 2.2 s instead of 17 s for 100 fifty-level columns, 1.2 s instead of 4.9 s for 50 numeric plus 50 ten-level columns, 2.4 s instead of 11.7 s for 200 numeric plus 50 ten-level columns, and 1.0 s instead of 2.2 s for 200 numeric columns. Peak memory with 200 numeric columns drops from 311 MiB to 192 MiB.
- `n_jobs` is still validated for the built-in measures, but it no longer starts joblib workers for them: starting workers and copying data cost more than the computation. It still sets the worker count for custom callables, and for `cramer_v_matrix`, which keeps the callable path.
- Values agree with 6.0.0 to a few units in the last place. Rows whose values are equal up to rounding can therefore sort in a different order. Duplicate columns now tie exactly, and so do opposite columns for the correlation ratio and Pearson correlation, so they sort in column order.

# 6.0.0

## Upgrading to 6.0

These corrections change default selections and some public behavior. Refit and
recheck feature selections.

- **MRMR.** Relevance is now the raw F statistic, as in the FCQ ratio of Zhao, Anand and Wang (2019). The bounded F/(1 + F) default compressed every informative feature to about 1, so picks after the first went to the candidate with the smallest chance correlation, usually noise. Redundancy is |Pearson r|, the correlation ratio or uncorrected Cramér's V, computed pairwise on the rows where both values are observed instead of after dropping every row with a missing value. A predictor, and each redundancy pair, needs at least 10 residual degrees of freedom on its rows, in weight mass and in positive-weight rows: with fewer, chance F values are so heavy-tailed that a nearly unique nominal or a column observed on a few rows outranks real signal, and a few shared rows can be perfectly associated by chance. Such predictors are unavailable and such pairs undefined. Without the minimum, as in 5.0.2, a 199-level column on 200 rows was picked first in 19 of 100 seeds, and one of 100 noise columns observed on 4 of 2,000 rows in 21. Such columns are now excluded, but noise observed just above the minimum still has a heavier tail than on complete columns. Stop reading `relevance_args` and `redundancy_args`: they held the training data and are no longer stored; `select_next_feature` and `run_feature_selection` now take `X` and `sample_weight` as arguments. A custom `redundancy_func` may return NaN for an undefined pair, which is left out of the aggregate. A candidate without a defined pair takes the median aggregate of the candidates with a defined pair at its step, so unknown redundancy is neither credited with the 0.001 floor nor treated as full. `fit` rejects a `task` other than `"regression"` or `"classification"` and duplicate column labels, warns naming predictors without a relevance score, and warns when a pick's aggregate redundancy was undefined and took that median. With `only_same_domain=True`, redundancy with earlier picks is kept after a domain runs out instead of being reset.
- **Association.** `f_cat_classification_parallel` now returns the Pillai-trace F, which is near 1 under independence like `f_classif`, instead of a Theil's U ranking score. `f_cat_regression_parallel` gives NaN for a predictor with as many levels as the weight total instead of raising for the whole frame. `association_series` accepts any list-like of column labels in `features`; a bare string raises `TypeError` instead of being split into characters, and repeated labels or the target among them raise `ValueError`. Association functions reject frames with duplicate column labels. A column labeled `0` keeps its label in `cramer_v`, `correlation_ratio` and association matrices instead of becoming `var1`/`var2`; `CollinearityThreshold` therefore treats it like any other label.
- **BoostAGroota.** The default `cutoff` is now 1 instead of 4, which kept nearly every noise column (14.7 of 15 in the new known-truth test). Each round keeps one shadow permutation for all its iterations and fits each iteration on a fresh train/test split drawn from `random_state`. `importance="native"` now fits on the training part of each split instead of all rows, so a classifier needs a feasible stratified 75/25 split (at least two rows per class and at least as many rows as classes in each part), as `shap` and `pimp` already did. `cutoff=4` restores only the old threshold, not the old shadows and splits: keep 5.0.2 to reproduce old selections exactly.
- **GrootCV.** Shadows are drawn once per fit and sliced by every fold instead of redrawn per fold. On the gate's null design (10 noise columns, 20 seeds) per-fold shadows kept 2.5 columns per run; the fix keeps 0.95, against 10/11 ≈ 0.91 for a fair comparison. Binary and multiclass labels are mapped to 0..K−1 in sorted order; binary labels other than 0/1 were all treated as positive. `objective="binary_logloss"` resolves to `"binary"`. Automatic `is_unbalance` applies only to unweighted binary fits whose `lgbm_params` set none of `is_unbalance`, `unbalance`, `unbalanced_sets` or `scale_pos_weight`. `cutoff`, `n_folds` and `n_iter` are validated in `fit`, so `set_params` values are checked too; default folds need `n_folds` of at least 2. `n_features_in_` is set.
- **EnetGLM and LassoFeatureSelection.** The penalty applies to standardized columns, so a selection no longer depends on a column's units or, with an intercept, on its location, and the intercept is not penalized. `alpha` is on the standardized scale: retune stored values. A vector `alpha` needs one value per design column, intercept included, and every `alpha` must be finite and nonnegative. With an intercept, the default grid runs from α_max (the smallest penalty that keeps only the intercept) down to α_max/1000; designs without one keep `logspace(-3, 3)`. `selected_features_` and `transform` no longer include the generated intercept; `design_support_` still does. `EnetGLM` is now recognized as a scikit-learn regressor and `LassoFeatureSelection` as a transformer.
- **Scikit-learn tags.** Estimators declare tags through `__sklearn_tags__` instead of the removed `_more_tags` hook.

## Release details

- Add a known-truth test gate (`tests/test_known_truth.py`, about 25 seconds). It checks MRMR on correlated signal, on mixed nominal/numeric signal and on a 15-level nominal signal, BoostAGroota and GrootCV on Friedman #1 with added noise, GrootCV on null data, and lasso selections under unit and location changes. It fails on 5.0.2 in 9 of 10 tests.
- MRMR follows FCQ: F over the mean pairwise redundancy, with Mazzanti's 0.001 floor. A noise feature whose chance correlation with the selected set reaches the floor scores 1,000 times its F. It can therefore outrank an informative feature that is correlated with earlier picks: on correlated (ρ = 0.5) binary data, 4 of 10 seeds kept 4 of 5 informative features (5.0.2 kept 1). Nominal predictors are scored as one column (ANOVA F, Pillai F, correlation ratio, Cramér's V); a two-level predictor scores exactly like its dummy. Perfect separators get the largest float as relevance and are ordered by redundancy. Pairwise statistics share vectorized passes over the columns: on 50,000 complete rows and 400 numeric columns, a four-pick fit takes about 4 seconds instead of 35. With 1% of each column missing it takes about 5 seconds; 5.0.2 took under 2 because it kept only the 2% of rows without a missing value.
- BoostAGroota draws each iteration's split seed from `random_state` instead of always using 42; with `random_state=None` the splits follow NumPy's global RNG. Leshy keeps its fixed split.
- `EnetGLM` selects on the standardized design and refits the selected columns on the original design, reproducing statsmodels' `refit=True` parameters, standard errors and degrees of freedom. `summary()` reports the refit's iteration count.

# 5.0.2

- Refresh the feature-selection and preprocessing tutorials with small controlled examples, held-out comparisons, and saved figures and tables.
- Add repeated Boston and optional Titanic benchmarks with injected noise, a collinearity importance experiment, and an exposure-weighted motor claims example.

# 5.0.1 — 2026-11-19

- Fix column type detection on pandas 3.1.1, including numeric interval columns.
- Keep missing categories distinct from literal strings such as `"nan"` in isolation forest sampling. Missing values and categories seen only in zero-weight rows use code `-1`. Recheck sampled rows if your categorical columns contain missing values.
- Add an offline first fit, a method chooser, and a contributor guide. Refresh the core and advanced tutorials with runnable examples.

# 5.0.0 — 2026-11-19

## Upgrading to 5.0

- **Leshy and BoostAGroota.** Replace `importance="fastshap"` with `importance="shap"` and replace Leshy's `select_features` call with `fit`. Refit and recheck selections after changes to Leshy's automatic tree count and seeding. Read fitted Leshy configuration from `estimator_` and the fitted importance method from `importance_`. Read BoostAGroota's `sha_cutoff_df` as a final-round table.
- **GrootCV.** Remove the `fastshap` argument. Refit and recheck selections because classification folds, shadow seeds and boosting limits can change the result. Reduce `n_folds` or supply custom folds for rare classes. Supply a reusable splitter or list for repeated fits, and set `num_iterations` explicitly with DART.
- **VariableImportance.** Use the default `fastshap=False`. The argument is still available as an opt-in. The [Python 3.10 documentation check](./reviews/07-final-assessment.md#compatibility-matrix) could not resolve a usable FastTreeSHAP wheel.
- **TreeDiscretizer and TreeGrouper.** Replace mixed-data calls with `TreeGrouper` for categoricals followed by `TreeDiscretizer` for numeric columns. Forward weights to both steps and refit existing discretizers. Read categorical maps from the fitted grouper. Use the native Booster in `tree_dic` directly, without `.model`.
- **MRMR.** Remove `return_scores` and read `selected_features_`, `relevance_`, `redundancy_` and `ranking_` after `fit`. If you use the pair-score table `redundancy`, update consumers for its selected-feature columns.
- **Association and sampling.** Pass `"drop"`, `"fill"` or `None` as `handle_na`. Recheck results if nominal missingness or near-tied Gower distances matter, and budget memory by the number of rows passed to Gower clustering.

## Release details

- Simplify BoostAGroota to array-based round aggregation and construct its final diagnostic table once. Build shared shadow frames in one pass while preserving dtypes and RNG draws. Remove BoostAGroota's `importance="fastshap"` mode; use `"shap"` instead. Validate current parameters during `fit`, reject invalid iteration counts, require completed fitting for selection operations, and expose `n_rounds_` and `n_features_in_`. Constructor defaults, selection rules, learner seeds and fixed validation splits are unchanged.

- Simplify Leshy's selection loop and collect importance history once. Use native LightGBM SHAP contributions in the shared Leshy/BoostAGroota helper, preserving the fixed validation split and aggregation conventions. Replace Leshy's `importance="fastshap"` with `"shap"` and call `fit` instead of the removed `select_features` method. Validate current parameters during fitting, raise `NotFittedError` before selection operations, and expose `n_iter_` and `n_features_in_`. Correct automatic tree sizing for unlimited depth; refit and recheck selections when using `n_estimators="auto"`.

- Simplify GrootCV to native LightGBM SHAP contributions and assemble its fold table once. Remove GrootCV's `fastshap` argument: delete it from existing calls. VariableImportance retains its optional FastTreeSHAP path. Honor LightGBM boosting-round parameters and aliases instead of discarding them; refit and recheck selections when supplying these limits. The fallback ceiling remains 10,000 rounds, with 20-round early stopping where supported. Set an explicit round limit for DART. Explanations still average training rows.

- Calculate Gower sampling distances with native SciPy numeric/categorical operations and pass condensed distances directly to exact complete-linkage clustering. Retained distances now use 4 N(N − 1) bytes (about 10 GB at 50,000 rows and 40 GB at 100,000), before clustering and temporary memory. Requested output size does not reduce this quadratic storage. Direct `gower_matrix` output and its pairwise missing-value/feature-weight rules are unchanged. Recheck downstream results: float64 reduction order can change nearly tied distances and cluster memberships.

- Store MRMR redundancy scores only against selected features needed for later comparisons, reducing table storage from O(p²) to O(p k). The `redundancy` table now omits unselected columns and the final selected column; `redundancy_` and `ranking_` retain their meanings. Vectorize string/NumPy mean and max reducers while preserving arbitrary callable reducers, weights, row sampling and selection rules.

- Keep BoostAGroota's `sha_cutoff_df` and importance plot on the final reduction round's scale, matching `mean_shadow`; earlier rejected features are absent from this table. Rank all input features in `ranking_absolutes_` using first-round means, and color boxes by selected names.
- Honor quiet controls for Leshy, BoostAGroota, GrootCV, VariableImportance and GradientBoosting, including progress bars, early-stopping and routine split/save/load output. Warnings remain visible; supplied estimators retain their own logging controls.
- Replace Leshy's ndarray/Boruta example and invalid VariableImportance summary arguments with bounded runnable examples. Document callable collinearity measures and its zero-diagonal matrix; remove the nonexistent summary attribute claim.
- Reject invalid association/relevance `handle_na` policies. With `"fill"`, keep numeric zero filling and use a collision-free missing category for nominal columns, including nullable strings and Booleans, without modifying inputs. Nominal columns with missing values become categorical; existing category order is retained. Default listwise deletion is unchanged.
- Use repeated stratified default GrootCV folds for recognized classification objectives, requiring at least two classes and `n_folds` observations per class. Reduce `n_folds` or supply custom folds for rarer classes. Regression keeps ordinary repeated folds; supplied splitters and iterables of index pairs take precedence. Refit and recheck selection after the classification fold change.
- Raise an actionable error for empty or exhausted GrootCV fold iterables. Iterators and generators are consumed by fitting; use a reusable list or splitter for refitting, or provide a new iterator.
- Preserve Leshy's caller estimator and constructor parameters; use `estimator_`, `random_state_` and `importance_` for runtime configuration.
- Resolve MRMR's default callbacks at each fit from the current `task` and `n_jobs`, storing them as `relevance_func_` and `redundancy_func_`. Preserve custom callbacks and shared row sampling.
- Remove import-time NumPy seed resets. Add `random_state=None` to BoostAGroota and isolation sampling, and `random_state=2652124` to GrootCV, controlling shadows/default folds or isolation fitting/draws. Integer seeds replay; RandomState instances advance and None can consume global randomness. BoostAGroota preserves its learner's seed, which must be set separately for repeatable stochastic training. Existing fixed internal holdouts are unchanged.
- Adapt binary log loss/error metrics when `VariableImportance` promotes to multiclass, including metric lists and aliases, without mutating caller parameters; reject other incompatible metrics before encoding or training.
- Assign rank 1 to selected features and rank 2 to rejected features in `BoostAGroota` and `GrootCV`, matching `support_` and `feature_names_in_`.
- Respect `VariableImportance` task defaults (`rmse`, `binary`, `multiclass`) when `lgb_kwargs` is `None` or omits `objective`, promote `binary` with more than two target classes to `multiclass` with a `UserWarning`, validate classification labels and `num_class` before encoding or training, and derive validation-split stratification from the resolved objective without mutating caller dictionaries.
- Keep zero-total SHAP and native iterations/folds as finite zeros in `BoostAGroota` and `GrootCV`, require positive summary importance so uninformative fits select nothing, and raise `ValueError` on nonfinite importances.
- Add opt-in MRMR row sampling through `sample_size` and `random_state`.
  Relevance and redundancy share one draw; full-data fitting remains the default.

### Tree preprocessing details
 - `TreeDiscretizer` now bins numeric columns only. `all`, `numerical` and `None` select eligible numeric columns; explicitly selected categories raise an error. Replace mixed calls with `TreeGrouper` for categorical columns, followed by `TreeDiscretizer` for numeric columns. Forward `sample_weight` explicitly to each pipeline step.
 - Add `TreeGrouper(group_features="all", n_groups=10, boost_params=None, raw=False, task="regression")`. Nominal levels use native categorical splits; ordered categories retain their declared relative order with contiguous groups. Cast numeric category codes to categorical dtype explicitly.
 - Both fit one native LightGBM tree on all positive-weight training rows instead of the GBM wrapper's 80% training subset. Task, one round, leaf limit and all-row fitting override conflicting aliases and row-sampling settings without mutating supplied parameters. Validate finite numeric regression targets and numeric/Boolean binary `{0,1}` targets before dropping zero-weight rows. Constant targets remain valid.
 - Refit existing discretizers. `tree_dic` now contains native Boosters; remove `.model` access. Numeric `bin_upper_bound_dic` and `leaf_interval_dic_` remain; categorical `cat_bin_dict` moves to `TreeGrouper`, and the discretizer's `ordinal_encoder_dic` and `cat_features_` are removed. Grouper `category_dtypes_` and `group_dtypes_` record frozen input/output vocabularies. Missing and unseen levels follow native missing routes.
 - Numeric output options and response-scale `raw=True` remain, including binary probabilities. Use categorical bins and factor encoding for separate effects. Grouping/binning does not implement group/fused Lasso, guarantee better predictions or justify ordinary post-selection p-values. The tutorials now use training-only comparisons, explicit factor encoding and local data; preprocessing includes a known-truth factorial experiment and category-renaming counterexample.

# 4.0.1 — 2026-10-16

 - Correct weighted Spearman ranks so zero-weight rows cannot change positive-weight ties; nullable numeric inputs now use explicit float arrays. Recheck feature selections after this rank correction.
 - Reuse centered NumPy products and per-column ranks for Pearson/Spearman; series calls use matrix–vector products. NumPy/BLAS controls numeric threading independently of validated `n_jobs`. Prepare category codes/marginals once for Theil’s U and correlation ratio, with optional joblib batches and unchanged custom callback dispatch.

# 4.0.0 — 2026-10-16

This major release includes the R01–R33 repairs. Refit models and recheck feature
selections and downstream metrics, since corrected behavior can change results.

Migration notes:

 - Remove `VariableImportance(n_iterations=...)`; importance now uses one fit.
 - Replace `cat_var` with fitted `OrdinalEncoderPandas` encoding. It returns a DataFrame, not the old four-item tuple.
 - Replace `validate_pandas_input` with pandas `.to_numpy()` when an array is needed.
 - Refit and save GBM models again; old Booster-only files are rejected. New artifacts require trusted input and a compatible environment.
 - Replace `TreeDiscretizer.tree_imputer` with `leaf_interval_dic_`; categorical maps now use native leaf IDs.
 - Preserve fitted column order for named encoders and prediction schemas; array inputs must have the fitted width.

Changes:

 - Retire the temporary Ruff baseline and require a clean direct check. Remove inherited lint debt while preserving Python 3.9 runtime typing, backend import checks and error wrappers; use immutable encoder defaults and raise the missing FastTreeSHAP error before training. R33 records the completed local release-evidence gates and their support limits.

 - Correct GrootCV's imbalance heuristic to use the largest class frequency, regardless of its integer label; retain the strict 80% unweighted-row cutoff.

 - Repair documentation examples, optional-backend setup, sampling limits and reduced-feature time-series calls. Build HTML from the local docs directory using the project docs extra and a system Pandoc executable; render saved notebook outputs without executing optional or large workloads. Remove unused Pandoc Python/tabs dependencies, fix API markup and qualify method, weighting and validation claims.

 - Use local seeded random draws for synthetic datasets and Titanic/cancer augmentation, including weights, without altering NumPy's global stream. Generate exact odd/even regression row counts and mark Titanic passengers alone only when they have no relatives.

 - Make plots follow the displayed data and fitted selection: preserve target-plot feature labels and single-panel layouts, color Leshy boxes by membership, and honor VariableImportance plot limits and terminal thresholds. Keep cumulative feature positions linear and shares relative to all features; render singleton association matrices without clustering.

 - Preserve mixed integer/string and tuple/MultiIndex labels in parallel association work. Use joblib's negative worker-count semantics, cap workers to nonempty chunks, propagate callback errors and return typed empty results. Sort results with stable ties and a consistent matrix index. Serial Pearson now returns both directions of distinct pairs without diagonal entries, matching the parallel path while retaining its native matrix calculation.

 - Make Gower nearest neighbors use the explicit one-row query, exclude its identifier and return the nearest finite-distance row per remaining key. Use linear distance storage, stable input-order ties and validated nonnegative counts; raise for too few eligible neighbors. Support Series queries and preserve candidate dtype inference. smallest_indices now returns only finite values and empty arrays for zero, without nonfinite-value replacement.

 - Bound isolation sampling to 20 attempts per distinct 5%–95% proper-subset size, starting at 5%. Return empty/single inputs unchanged and full original data on exhaustion. Describe the unweighted KS p-value screen as a heuristic, without representativeness or outlier-removal guarantees.

 - Repair sampling outputs: impute numeric columns separately, preserve feature names (including label), and return original isolation-selected rows and dtypes. Reject unsupported Gower row weights and entirely missing columns; forward validated observation weights to the isolation forest fit while keeping subset draws and KS screening unweighted. Learn isolation category codes from positive-weight rows only; unseen score-only categories use -1.

 - Correct Gower numeric scaling, cross-matrix indexing and pairwise missing-value weights. Return NaN for undefined pairs, validate feature weights and category masks, support nullable dtypes and reference Series, and retain pooled numeric ranges with float64 output.

 - Fit benchmark encoders on training rows only, support ndarray inputs and integer display names, and compare fresh Leshy/BoostAGroota configurations without mutating caller objects. Reject GrootCV in cross-estimator comparisons and refresh Leshy backend flags at fit time.

 - Save versioned GBM artifacts with the offset guard, category names and original prediction schema. Validate metadata before replacing loaded state and clear stale validation data/curves. Reject legacy Booster-only files because their baseline contract is unknown; refit and save again. Stage model and optional PNG writes before replacement; the PNG remains a separate file, and its replacement can fail after the model commits. Joblib artifacts require trusted input and a compatible environment.

 - Reject conflicting GBM group/stratified splitting and mismatched prediction schemas. Handle multiclass objective aliases and finite positional initial-score matrices; clear stale state after successful refits. Restrict automatic categories to pandas category/bool, honor explicit categorical disable, and explain unsupported dtype conversion. Initial-score predictions still require a new external baseline on the raw scale.

 - Preserve TreeDiscretizer, IntervalToMidpoint and PatsyTransformer constructor options across refits. Resolve fitted columns/formulas in bin_features_, cat_features_, cols_ and formula_; normalize array inputs consistently and preserve Patsy dictionary names. Named tree transforms require the full fitted schema; arrays require its width. Honor scalar midpoint names and Patsy's NA_action/add_intercept options. Explicit Patsy dropping removes predictor rows only, so targets and weights must be aligned by the caller.
 - Make TreeDiscretizer bins follow exact fitted thresholds and leaf IDs, preserve predictor columns, and use copied current one-tree parameters. Apply categorical encoding in raw mode; binary raw values are probabilities. Missing/unknown values follow native routes, including all-missing single-leaf bins. Categorical maps now use leaf IDs; leaf_interval_dic_ replaces tree_imputer.
 - Remove the public legacy helpers cat_var and validate_pandas_input. Use OrdinalEncoderPandas for fitted categorical encoding/inverse decoding; use pandas .to_numpy() for array extraction and keep existing NumPy arrays directly. The encoder returns a DataFrame, not cat_var's four-item tuple; no compatibility shim is provided.
 - Keep OrdinalEncoderPandas full input/output names separate from categorical validation, preserve inverse inputs and honor output_dtype on refit. Nullable strings and booleans are encoded with native missing/unknown handling; transforms require the fitted column order.
 - Validate response and observation-weight inputs, preserve category identity, and correct weighted association arithmetic.
 - Correct MRMR ranking, categorical shadow controls, Leshy support/history, weighted permutation scoring, and GrootCV output/threshold aggregation.
 - Return negative response-scale GLM deviance for sklearn scoring, preserve BIC minimization, and repair weighted CV splits, NumPy inputs and fold isolation.
 - Reuse fitted GLM designs for single-row inference, align named schemas, preserve supplied constants and resolve current family/link parameters at fit. Input/support metadata now excludes generated intercepts.
 - Omit zero-weight GLM rows before fitting/scoring/tuning, correct AIC/BIC dimensions and reject nonfinite search criteria. Document unpenalized post-selection refits and reject unsupported pure ridge fits.
 - Reject duplicate threshold-selector names, align labelled statistics, validate current parameters and expose fitted feature counts. Preserve named projection and strict threshold equality; handle empty collinearity stages and break ties in input order.
 - Make VariableImportance use one fit and remove n_iterations. Keep the cumulative crossing feature, exclude zero importance, reject nonfinite contributions and fix array multiclass/optional-backend errors. Training remains weighted; global importance averages validation rows equally.
 - Test installed wheels on Python 3.9–3.12 with locked dependencies, exact direct runtime minima on Python 3.9, and a newer Python 3.12 snapshot. Add a fixed held-out selection screen and document support and calibration limits.

# 3.0.0

 - [ENHANCEMENT] Upgrade to newer SHAP and lightgbm version
 - [ENHANCEMENT] Migrate project management to `uv`

# 2.4.0
 - [BUG] Add a safety for the array size in the weighted correlation ratio
 - [DOC] Contribution for better documentation, typos and fixing docstrings

# 2.3.3
 - [BUG] Fix range, which should run from 1 to `max_iter`

# 2.3.2
 - [BUG] Fix errors generated when updating dependencies with different naming for arguments
  
# 2.3.1
 - [BUG] replace np.Inf by np.inf for compatibility purpose

# 2.3.0
 - [BUG] corrected the column names for the GrootCV scheme, setting the shadow var in last position to guarantee the real names are used
 - [ENHANCEMENT] support user defined cross-validation scheme for time series applications for GrootCV

# 2.2.6
 - [BUG] fix the calculation of the SHAP feature importance for multi-class
 - [ENHANCEMENT] Update pandas aggregation to get rid of the future deprecation warnings

# 2.2.5
 - [BUG] fix the calculation of the SHAP feature importance for multi-class
 - [ENHANCEMENT] return the feature for the importance

# 2.2.4
 - [BUG] add axis=1 to compute the max on the right dimension in _reduce_vars_sklearn
 - [BUG] remove merge causing duplication of the feature importance in _reduce_vars_sklearn

# 2.2.3
 - [BUG] change the default of the weighted correlation for consistency with existing doc
 - [ENHANCEMENTS] speedup the correlation feature selector
# 2.2.1
 - [BUG] add copy() to prevent modifying the input pandas DF in the mrmr when fitting the mrmr selector
# 2.2.0
 - [BUG] fix the collinearity feature elimination
 - [BUG] fix the feature importance if fasttreeshap not installed
 - [REFACTORING] refactor the association module for removing redundancy and faster computation
# 2.1.3
 - [BUG] fix the hardcoded threshold in collinearity elimination, closes #33
# 2.1.2
 - [BUG] fix a bug in computing the association matrix when a single column of a specific dtype is passed in the sub_matrix (nom-nom, num-num) calculators.
# 2.1.1
 - Refactor TreeDiscretizer
# 2.1.0
 - Add a mechanism to the TreeDiscretizer that restricts the length of combined strings for categorical columns, preventing excessively lengthy entries.
# 2.0.7
 - implement link for the lasso feature selection, e.g. log for ensuring positivity 
# 2.0.6
 - downgrade the lightgbm version to 3.3.1 for compatibility reasons (with optuna for instance)
## 2.0.5
 - Fix: strictly greater than threshold rather than geq in the base threshold transformer
 - Update: due to a change in the lightgbm train API (v4), update the code for GBM
## 2.0.4
 - Documentation: fix the format of some docstrings and remove old sphinx generated files
## 2.0.3
 - Fix: remove unnecessary `__all__` in the preprocessing module and improve the consistency of the module docstrings 
## 2.0.2
 - Fix: when the L1 == 0 in fit_regularized, statsmodels returns the regularized wrapper without refit, which breaks the class (statistics not available)
## 2.0.1
 - Build: remove explicit dependencies on holoviews and panel
## 2.0.0
 - Add fasttreeshap implementation as an option to compute shap importance (fasttreeshap does not work with XGBoost though)
 - New feature: lasso feature selection, especially useful for models without interactions (LM, GLM, GAM)
 - New feature: pass lightgbm parameters to GrootCV
 - Bug: fix sample weight shape in mrMR
 - Documentation: update and upgrade tuto NB
## 1.1.4
 - update the required python version >= 3.9
## 1.1.3
 - Change tqdm to auto for better rendering in NB for variable importance selector
 - User defined n_jobs for association matrix computation
## 1.1

 - Corrected an issue in Leshy that occurred when using categorical variables. The use of NumPy functions and methods instead of Pandas ones resulted in the modification of original data types.

## 1.0.7

 - Patch preventing zero division in the conditional entropy calculation
  
## 1.0.6

 - Return self in mrmr, fixing error when in scikit-learn pipeline

## 1.0.5

 - Patching classes where old unused argument was causing an error

## 1.0.2

 - Distribute a toy dataset for regression by modifying the Boston dataset adding noise and made up columns

## 1.0.1

 - Fix pkg data distribution
  
## 1.0.0

 - Parallelization of functions applied on pandas data frame
 - Faster and more modular association measures 
 - Removing dependencies (e.g. dython)
 - Better static and interactive visualization
 - Sklearn selectors rather than a big class
 - Discretization of continuous and categorical predictors
 - Minimal redundancy maximal relevance feature selection added (a subset of all relevant predictors), based on Uber's MRmr flavor
 - architecture closer to the scikit-learn one
  
## 0.3.8

 - Fix bug when compute shap importance for classifier in GrootCV

## 0.3.7

 - Add defensive check if no categorical found in the subsampling of the dataset
 - Re-run the notebooks with the new version
## 0.3.6

 - Fix clustering when plotting only strongly correlated predictors
 - Remove palettable dependencies for plotting 
 - Add default colormap but implement the user defined option
## 0.3.5

- Enable clustering before plotting the correlation/association matrix, optional
- Decrease fontsize for the lables of the correlation matrix

## 0.3.4

 - Update requirements 

## 0.3.3

 - Upgrade documentation

## 0.3.2

 - Fix typo for distributing the dataset and pinned the dependencies
## 0.3.1 

 - Update the syntax for computing associations using the latest version of dython

## 0.3.0

 - Fix the Boruta_py feature counts, now adds up to n_features
 - Fix the boxplot colours, when only rejected and accepted (no tentative) the background color was the tentative color
 - Numpy docstring style
 - Implement the new lightGBM callbacks. The new lgbm version (>3.3.0) implements the early stopping using a callback rather than an argument
 - Fix a bug for computing the shap importance when the estimator is lightGBM and the task is classification
 - Add ranking and absolute ranking attributes for all the classes
 - Fix future pandas TypeError when computing numerical values on a dataframe containing non-numerical columns
 - Add housing data to the distribution
 - Add "extreme" sampling methods
 - Re-run the NBs
 - reindex to keep the original columns order

## 0.2.3

 - Update syntax to stick to the new argument names in Dython

## 0.2.2

 - Check if no feature selected, warn rather than throw error

## 0.2.1

 - Fix a bug when removing collinear columns

## 0.2.0

 - Prefilters now support the filtering of continuous and nominal (categorical) collinear variables

## 0.1.6

 - improve the plot_y_vs_X function
 - remove gc.collect()

## 0.1.5

 - fix readme (typos)
 - move utilities in utils sub-package
 - make unit tests lighter

## 0.1.4

 - fix bug when using catboost, clone estimator (avoid error and be sure to use a non-fitted estimator)

## 0.1.3

 - change the defaut for categorical encoding in pre-filters (pd.cat to integers as default)
 - fix the unit tests with new defaults and names

## 0.1.2

 - change arguments name in pre-filters

## 0.1.1

 - remove old attribute names in unit-tests

## 0.1.0

 - Fix lightGBM warnings
 - Typo in repr
 - Provide load_data utility
 - Enhance jupyter NB examples
 - highlighting synthetic random predictors
 - Benchmark using sklearn permutation importance
 - Harmonization of the attributes and parameters
 - Fix categoricals handling

## 0.0.4

 - setting optimal number of features (according to "Elements of statistical learning") when using lightGBM random forest boosting.
 - Providing random forest, lightgbm implementation, estimators

## 0.0.3

 - Adding examples and expanding documentation

## 0.0.2

 - fix bug: relative import removed
