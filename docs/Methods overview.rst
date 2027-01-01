Methods overview
================

Leshy
-----

Leshy builds on `Boruta <https://doi.org/10.18637/jss.v036.i11>`_ and
`BorutaPy <https://github.com/scikit-learn-contrib/boruta_py>`_. It counts
how often real features beat a percentile of the shadow importances across
iterations. Choose native, permutation or SHAP importance for a compatible
tree estimator. Each choice measures a different aspect of the fitted model.

Leshy configures an owned estimator clone and leaves the caller's estimator
and constructor options unchanged. Its ``estimator_`` records the runtime
learner configuration; importance helpers train separate clones. Leshy and
BoostAGroota expose the fitted importance method in ``importance_``.

By default Leshy keeps the estimator's own number of trees
(``n_estimators=None``), so the tree count stays paired with its learning rate.
Shadow features are compared with real ones fitted by the same model, so the
tree count changes how often weak signals are found, not how often noise is
kept, and robust importance does not need the most accurate model. At
LightGBM's default learning rate of 0.1, its own 100 trees recovered every
informative feature of the known-truth design as 1000 did, with a similar noise
rate, in about a tenth of the time. A small learning rate needs
more trees: set ``early_stopping_rounds`` with a LightGBM or CatBoost
estimator to stop each fit on the validation part of the split that also
supplies the SHAP or permutation rows, with ``n_estimators`` as the cap.

BoostAGroota
------------

BoostAGroota builds on `BoostARoota <https://github.com/chasedehan/BoostARoota>`_,
which removes low-scoring predictors over successive reduction rounds.

Use ``importance="shap"``, ``"pimp"`` or ``"native"``. Replace the removed
``importance="fastshap"`` mode with ``"shap"``. LightGBM uses native SHAP
contributions; other compatible estimators use TreeExplainer. Supply a tree
estimator and positive integer ``iters`` and ``max_rounds``. Current parameters
are checked during ``fit``, including changes through ``set_params``; invalid
round limits raise an error instead of being coerced. ``n_rounds_`` counts
completed rounds and ``n_features_in_`` records input width. Selection operations
require a successful fit, and a failed refit invalidates the previous selection.

In each model iteration, BoostAGroota uses a single normalization total across
real and shuffled features. For SHAP and native importances it sums all scores.
For permutation importance it sums their absolute values and preserves each
score's sign. A zero-total iteration contributes zeros.

In each reduction round it averages the normalized scores across iterations.
The threshold is the largest shadow mean divided by ``cutoff``. Real features
with positive means at or above that threshold are kept. For example, one
iteration with real scores ``[.3, .1]`` and shadow scores ``[.5, .1]`` has a
single total of ``1.0`` and a threshold of ``.5`` when ``cutoff=1``. These
empirical thresholds do not establish false-discovery control.

``sha_cutoff_df`` now contains only the final reduction round: one row per
iteration, with real candidate columns followed by their shadows. Features
eliminated in earlier rounds are absent. The boxplot shows those final-round
candidates against ``mean_shadow``, the threshold from the same normalized
scale, and colors boxes by selected feature names. Earlier versions mixed
rounds in this table; update consumers that expected all input columns.
``ranking_absolutes_`` orders every input feature by descending first-round
mean importance, preserving input order on ties. It is a model-dependent
ordering, separate from the selected/rejected ranks in ``ranking_``.

GrootCV
-------

GrootCV uses LightGBM's native SHAP contributions. Remove the former
``fastshap`` argument from existing calls. Boosting-round limits in
``lgbm_params`` follow LightGBM's parameter precedence instead of being
discarded. With no supplied limit, training uses a 10,000-round ceiling, with
20-round early stopping where supported. Set an explicit ``num_iterations``
for DART, which disables early stopping. A previously ignored limit can change
selected features, so refit and check downstream results.

- SHAP importance is the mean absolute contribution over each fold's training
  rows, summed over outputs for multi-output models, then normalized across
  real and shadow features; a zero-total fold contributes zeros. Validation
  rows drive early stopping where supported; the training rows are not scored
  during boosting.
- ``max_shap_rows`` (default 2,000) explains at most that many training rows
  per fold, drawn at random without replacement from ``random_state``; pass
  ``None`` to explain every training row. SHAP contributions take most of the
  fit time and grow with the rows explained, while on most data the mean
  settles with a few thousand rows. Real and shadow features share the drawn
  rows. A feature that matters only on rare rows can be missed: with 20 such
  rows in a 100,000-row fold, a 2,000-row sample misses all of them about two
  times in three. Selections can therefore change with the cap; raise it or
  pass ``None`` when rare rows matter.
- Take each feature's median across all folds and repeats, then the maximum
  shadow median divided by ``cutoff``. Keep positive real medians at or above
  this threshold. Summary columns do not enter either calculation.
- For real scores ``[.57, .57, .16]`` and shadows ``[.35, .05, .70]`` and
  ``[.05, .35, .05]`` across three folds, the real median is ``.57`` and the
  threshold is ``.35`` at ``cutoff=1``, so the real feature is kept.
- Recognized multiclass classification objectives resolve to softmax, including
  binary classification with more than two target classes. SHAP aggregation
  follows the returned output axes rather than the objective's spelling.
- Default classification folds use ``RepeatedStratifiedKFold``; regression uses
  ``RepeatedKFold``. The resolved objective, including one supplied through
  ``lgbm_params``, determines the fold type. Default stratification requires at
  least two classes and at least ``n_folds`` observations per class. Reduce
  ``n_folds`` or supply custom ``folds`` when this is infeasible. Supplied
  splitters or iterables of index pairs take precedence over default folds and
  retain their own splitting policy. Iterators and generators are consumed by
  each fit; use a reusable list or splitter for refitting, or supply a new
  iterator. Empty or exhausted folds raise ``ValueError`` with this guidance.
- Shadows are drawn once per fit and shared by every fold.
- This empirical comparison does not establish calibrated false-discovery control.

Fixed groups and selection evidence
-----------------------------------

Leshy and GrootCV expose ``evidence_`` after fitting. Read the decision and
shadow reference together with the importance and selection frequency.
For columns that should enter or leave a model together, pass a mapping such
as ``groups={"demographics": ["age", "income"]}``. Use the names that arrive
at the selector after upstream pipeline steps. Each unlisted column forms a
singleton. The selectors still transform individual columns, with a shared
decision for every member of a group.

Read :doc:`statistical_spec` for the decision rules, the interpretation of
the evidence columns and the conditions that emit exploratory warnings.

Pass an integer ``random_state`` to replay selector shadows and GrootCV's
default repeated folds. Leshy also draws integer learner seeds. BoostAGroota
preserves the learner's seed: set that seed separately for reproducible
stochastic training. GrootCV's default seed is ``2652124``; supplied splitters
keep their own RNG policy and learner seeds stay in ``lgbm_params``. A
``RandomState`` instance advances across fits, while ``None`` uses NumPy's
global RNG. Imports no longer reset that global stream. Leshy keeps its fixed
internal holdout. BoostAGroota keeps one shadow permutation per round and draws
each iteration's train/test split seed from ``random_state``; its default
``cutoff`` is 1.

Use Leshy's ``verbose=0``, BoostAGroota/GrootCV's ``silent=True``, or
VariableImportance's ``verbose<=0`` to disable routine output and progress
bars. GradientBoosting's ``verbose_eval<=0`` also suppresses its split,
training, save and load messages. Warnings remain visible. Configure the
supplied Leshy/BoostAGroota learner's own logging separately.

MRMR
----

ARFS adapts the FCQ form of MRMR (Zhao, Anand and Wang, 2019): the raw F
statistic over the mean absolute redundancy with earlier picks, for continuous
and nominal predictors without encoding. The default statistics use, for each
predictor and each pair, the positive-weight rows where the values are
observed, and need at least 10 residual degrees of freedom on those rows.
Mixed-type relevance scores are ranking heuristics, not calibrated significance
tests. MRmr's selected set need not be a subset of an all-relevant selector's set.

``fit`` always returns the selector. Remove the former ``return_scores``
argument and read ``selected_features_``, ``relevance_``, ``redundancy_`` and
``ranking_`` after fitting. Default callbacks resolve from the current ``task``
and ``n_jobs`` on each fit, in ``relevance_func_`` and ``redundancy_func_``;
custom callbacks and the shared row-sampling contract are preserved.

MRMR's pair-score table, ``redundancy`` (without the trailing underscore), now
retains columns only for selected features used in later comparisons, in
selection order. The last selected feature has no column because no later step
uses it. With p available predictors and k selections, storage is O(p k), rather
than O(p²); input frames and temporary calculations still add to process memory.
Code inspecting the former full square must adapt. ``redundancy_`` and
``ranking_`` retain their meanings. The string reducers ``"mean"``/``"max"``
and NumPy ``mean``/``max`` use vectorized row reductions; other callables retain
the labeled-Series row path. Floors and stable input-order ties are unchanged.
The perfect-association penalty now applies to an aggregate redundancy within
1e-12 of 1, not only to exactly 1. With ``only_same_domain=True``, redundancy
with earlier picks is kept after a domain runs out instead of being reset.

Association and relevance functions accept only ``handle_na="drop"``,
``"fill"`` or ``None``. The default ``"drop"`` deletes rows listwise across
the supplied frame and aligns responses and observation weights with those
rows. It does not use a separate row subset per feature. ``"fill"`` uses zero
for numeric missing values and a collision-free category for nominal missing
values, including strings and Booleans. Nominal columns with missing values
become categorical; existing categories (including unused levels) and their
order are retained. Caller data is not modified. ``None`` passes rows unchanged
to custom callbacks; built-in statistics still require complete inputs, except
``f_cat_classification_parallel``, which leaves a row with a missing predictor
value out of that predictor's table and scores the predictor on the rest.
Relevance functions reject missing or nonfinite responses before applying the
predictor policy, and weights must remain finite, nonnegative and have positive
retained mass. Frequency-weight degrees of freedom are unchanged.

- Theil's U statistics for the categorical-categorical association (correlation).
- Variance ratio for continuous-categorical association.
- Pearson or Spearman correlation for continuous-continuous association.

``CollinearityThreshold`` takes callable association measures, with defaults
``weighted_theils_u``, ``weighted_corr`` (Spearman), and ``correlation_ratio``.
Use callables or ``functools.partial`` to change these measures; string names
are not supported. Its ``assoc_matrix_`` has a zero diagonal so self-association
does not remove unrelated features.

Lasso
-----

Performing a simple grid search with enforced lasso regularization.
The best model minimizes training BIC (``score="bic"``) or mean total validation
deviance across five folds (``score="deviance"``), and all non-zero coefficients are selected.
``EnetGLM.score`` returns negative response-scale deviance so sklearn searches
can maximize it. Weights enter as variance weights; the loss uses unit scale
and is not divided by fold size or weight mass.
Each fold fits an independent clone. Classifiers and binomial GLMs with discrete
targets use stratified folds; regressions, including two-valued numeric responses,
and fractional binomial responses use ordinary folds. Splits do not shuffle rows.
Fit records one design for prediction and transformation. Nonzero training
constants are preserved without adding another intercept; ``fit_intercept=False``
disables automatic addition and preserves supplied columns. A generated column
is named ``Intercept`` (with a numbered suffix to avoid input-name collisions).
It is not penalized, and it is left out of ``selected_features_`` and
transformed output; ``design_support_`` still records it.
``feature_names_in_``, ``n_features_in_`` and ``support_`` describe original
inputs; ``design_feature_names_`` and ``design_support_`` describe the selector's
coefficient design. Named inference inputs align to the fitted names; missing,
extra and duplicate columns are rejected. Arrays require fitted input width
and order. Family/link parameters are resolved at each fit.

The default link of Gamma is the inverse, which does not keep means positive. ARFS
fits only models whose means are positive on the training rows, but predictions on
new rows can still be negative; ``score`` is then minus infinity. ``link="log"``
avoids this, and is the usual choice for claim amounts.

Zero-weight rows are omitted after response/weight validation, before fitting,
scoring and forming GLM validation folds. Positive weights are not normalized.
``alpha`` is penalty strength; ``L1_wt`` is the L1 fraction of the selection
penalty. Surviving columns are refit without regularization, so returned
coefficients do not retain ridge shrinkage. Pure ridge (``L1_wt=0``) is unsupported.
Summary p-values do not account for using the same data to select variables.
The wrapper's AIC/BIC use the returned log-likelihood, retained row count and
selected design rank, counting mean parameters without dispersion. For Gamma and
Tweedie, these attributes use each fit's own dispersion and must not be compared
between models. The BIC search instead minimizes the deviance divided by one
common dispersion, plus ``log(n)`` per parameter. The dispersion comes from the
least penalized fit that converged and uses at most half of the rows as
parameters. ``tweedie_power`` sets the Tweedie variance power (1.5 by default). Backend
summary information criteria are unchanged and can differ from these corrected
attributes. A nonfinite candidate score aborts the search. The error names its
penalty, or for Gamma and Tweedie BIC the missing common dispersion;
invalid candidates are not silently discarded. There is one exception: if a fold
gets impossible predictions, such as negative Gamma means under the inverse link,
that penalty has the worst deviance score and the search goes on. It stops if this
happens for every penalty. Variance-weighted fixed-scale
likelihoods are quasi-likelihoods; finite BIC does not establish calibrated
selection or post-selection significance.
The loss function can belong to the exponential family, as seen in the statsmodels GLM documentation.
Using the bic metric is faster since it is evaluated on the training data, making it unsuitable for the test data, whereas the deviance is cross-validated.

Combine ``TreeGrouper`` (categorical predictors) followed by ``TreeDiscretizer``
(numeric predictors) to introduce supervised univariate partitions. Both fit one
native LightGBM tree per selected feature using all positive-weight training rows;
the general GBM wrapper's validation split is not used. Validate outcomes and
weights before omitting zero-weight rows. Nominal levels use native categorical
splits; ordered categoricals use their declared order with contiguous groups.
Missing and unknown levels follow the fitted missing route, without an Other
level. Output category vocabularies are frozen at fit.

Fit these steps inside every training fold, forwarding observation weights to
each. Encode groups and numeric bins as factors (``num_bins_as_category=True``)
when they should have separate model effects. Use ``groups`` to select each
original variable as a whole (see below). There is no fused Lasso, which would
merge levels during selection. Supervised partitioning and selection invalidate ordinary
post-selection interpretations of reported p-values. Neither the partitions nor
a passing example establish predictive improvement.

Whole variables in a GLM
------------------------

In an encoded design, ``LassoFeatureSelection`` selects single columns by default. It can keep some
levels of a categorical variable and drop others, and the choice depends on the
reference level. Two methods select the original variable instead, with all its
columns or none: ``StepwiseFeatureSelection``, and ``LassoFeatureSelection`` with
``groups`` or with categorical columns. Selecting single columns remains useful when the question is which
levels matter.

The simplest input is the original table. Each text or categorical column is then
one variable. It is encoded internally, and the original column is returned:

.. code-block:: python

   from arfs.feature_selection import StepwiseFeatureSelection

   selector = StepwiseFeatureSelection(family="poisson")
   selector.fit(
       df[["make", "region", "age"]], frequency, sample_weight=exposure
   )
   selected = selector.transform(df)

Numeric codes, such as a region number, need the pandas ``category`` type to count
as levels. Missing values need a level of their own. A column with more than one
level per two rows is refused, because it looks like an identifier. Selection
ignores levels that first appear in later data, but predictions of
``best_estimator_`` do not accept them. With an intercept, that model predicts a
declared level without training rows like the reference level, which is the last
one. Without an intercept, such a level adds nothing to the linear predictor.

A table that is already encoded needs ``groups``, because column names and values do
not show reliably which columns belong together. A mapping gives the columns of
each variable. ``"infer"`` reads one variable per Patsy term, for splines for
example, and needs the selector directly after ``PatsyTransformer``:

.. code-block:: python

   from sklearn.pipeline import make_pipeline

   from arfs.feature_selection import StepwiseFeatureSelection
   from arfs.preprocessing import PatsyTransformer

   selector = make_pipeline(
       PatsyTransformer("C(make) + C(region) + bs(age, df=5) + power"),
       StepwiseFeatureSelection(family="poisson", groups="infer"),
   )
   selector.fit(X, frequency, stepwisefeatureselection__sample_weight=exposure)
   selector[-1].evidence_

Declare categorical columns with all their levels (``pandas.Categorical``), so
that a cross-validation fold without a rare level still has the same columns.
``"infer"`` refuses interactions, which could otherwise be kept without their main
effects. Use a mapping to choose their group.

Each variable is replaced by an orthonormal basis of its columns. With an
intercept, the selected variables therefore do not depend on the reference level
or the contrast.

**Stepwise search.** The criterion of a set of variables is its deviance divided
by a dispersion, plus a cutoff for each variable. The cutoff is the chi-square
quantile with upper-tail probability ``level / m``, for as many degrees of freedom
as the variable has independent columns, among ``m`` candidate variables. BIC
charges ``log(n)`` for every column instead, which makes a variable with many
levels much harder to select than a numeric one.

Classical stepwise selection can depend on where the search starts and on the
order of the columns. Four rules limit this:

* Variables are processed in the order of their labels, so shuffling the columns
  does not change the selected variables. Arrays have no labels: their
  columns are named by position.
* The search runs from the empty model and from the full model, and keeps the end
  point with the lower criterion. ``starts_`` shows both.
* Besides adding or removing a variable, the search swaps two variables. If
  nothing else helps, it tries to add two variables together, because some only
  help as a pair.
* ``models_`` lists the best models met, so close alternatives, such as two
  correlated variables that can replace each other, stay visible.

A better model can still be missed if it differs by more than one such move. To
save time, a swap or a pair is refitted only if its score statistic is not far too
small, and rows with extreme values can mislead that shortcut.

``evidence_`` gives, for each variable, the scaled deviance drop and its cutoff.
``level`` is a tuning parameter, not an error rate: the same data select and assess
the variables. This also applies to p-values of a GLM refitted on these data.

For counts, the dispersion is 1 by default. Real counts often vary more than a
Poisson model allows, and noise can then be selected. ``dispersion="pearson"``
estimates the dispersion from the model with every variable. This estimate is
unreliable when most levels have few expected events. Pool rare levels before
selection, by exposure and not by observed response.

**Group lasso.** ``LassoFeatureSelection(groups=...)`` penalizes the size of all
coefficients of a variable together, in proportion to the square root of its
number of independent columns, then refits the kept variables without a penalty.
``score`` chooses the penalty: ``"bic"``, ``"aic"``, ``"deviance"`` (cross-validated)
or ``"level"``, which applies the stepwise criterion along the lasso path. The
default 10 penalties are coarse for groups. Raise ``n_iterations`` for the training
criteria, which are cheap. With a nonconvex loss, such as a Gaussian family with a
log link, the solution may be local.

Both methods can miss a variable in which only one of many levels has an effect.
Neither has been compared in a registered ARFS benchmark yet.


See :doc:`arfs.feature_selection` for constructor signatures and fitted
attributes.
