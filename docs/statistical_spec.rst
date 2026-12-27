Statistical specification for shadow selection
==============================================

Leshy and GrootCV compare the importance of observed predictors with the
importance of shuffled copies called shadows. Their working null is that a
unit carries no information about the target and that its shadow provides a
comparable score under the chosen learner and fitting procedure. A unit is
one input column in feature mode and one group of columns in group mode.
Dependencies among predictors can move importance between units. The
observed and shuffled columns need not have the same score distribution,
even under this null.

Leshy
-----

Each iteration draws fresh row permutations for the current candidate set.
Confirmed units remain available to the learner. Rejected units leave the
fit. The engine doubles the set of shadows until it has at least five.
Each original score gets a hit if it strictly exceeds the ``perc``
percentile of the shadow scores. A tie is a non-hit. The default score is
SHAP importance. Feature mode also accepts permutation or native learner
importance. Use an integer seed to replay the permutations and learner
seeds. The importance helpers keep their existing internal holdout and
assume its input rows are exchangeable under the shuffle.

At iteration *t*, a unit with *h* hits is tested against
:math:`H \sim \mathrm{Binomial}(t, 1/2)`. The unadjusted acceptance
probability is :math:`P(H \ge h)` and the unadjusted rejection probability
is :math:`P(H \le h)`. With ``two_step=True``, apply Benjamini–Hochberg
separately to the two tails among active units. Each passing probability
must also be at most ``alpha / t``. With ``two_step=False``, compare each
tail with ``alpha`` divided by the original number of units. Both paths
change only undecided units. The procedure stops once every unit has a
decision or the iteration limit is reached.

An undecided unit is tentative when its median importance strictly exceeds
its median shadow reference. ``keep_weak=True`` includes these units in
support alongside confirmed units. Repeated fits reuse data and the chance
of beating the shadow percentile need not be one half. The binomial
probability and any nominal error rate are conditional on assumptions that
the procedure does not establish.

``evidence_`` reports the median importance, median reference, number of
iterations and hit fraction through the first formal accept or reject
decision. A unit without a formal decision uses the full run. ``p_value``
is the raw upper-tail probability over that window, also for rejected and
tentative units. The support rule uses the full sequence of tests and the
final median check.

GrootCV
-------

Draw one shadow per feature at the beginning of the fit. Group mode can draw
more, as described under `Fixed groups`_. Every fold slices those same shadows and their original columns. Train a LightGBM model on
the training portion and explain its training rows, or a reproducible
sample when ``max_shap_rows`` limits their number. Across each fold, divide
all real and shadow scores by their combined total. A zero total leaves
every score zero.

Take each unit's median score across the folds. The reference is the
largest shadow median divided by ``cutoff``. A positive real median at or
above that reference is confirmed. This is an empirical decision rule
with no calibrated error-rate guarantee.

``evidence_`` reports those real medians and final references. Its
``selection_frequency`` is the fraction of folds in which a unit scored
positively and at or above its final reference. The reported resample
count is the number of folds actually used, and ``p_value`` is NaN.

Signals on few rows
~~~~~~~~~~~~~~~~~~~

With uniform weights and squared-error loss, LightGBM cannot isolate a signal
in its own leaf if it is active on fewer training rows per fold than the
minimum leaf size, ``min_data_in_leaf``. A leaf can still capture part of the
signal by including both affected and unaffected rows. GrootCV keeps LightGBM's
default minimum of 20 rows. Pass a smaller ``min_data_in_leaf`` in
``lgbm_params`` to change it.

LightGBM estimates the rows in a candidate leaf from its Hessian sum, so the
minimum is exact only when every row has the same Hessian. With non-uniform
weights, or with objectives whose Hessian varies by row such as Poisson and
binary log loss, the effective leaf size in rows changes. In a LightGBM 4.6.0
probe with ``min_data_in_leaf=20``, weight 100 on 10 of 1,000 rows produced a
10-row leaf, and unweighted Poisson and binary fits on 510 rows formed leaves
of 8 and 2 rows.

In the `registered learner ablation
<https://github.com/ThomasBury/arfs/blob/512cc625e7a8ad2cb7c075d317682f2f9b28b30c/benchmarks/results/m03-23a0fa9/ablation/summary.md>`_
(``benchmarks/results/m03-23a0fa9/ablation/summary.md``), the rare
regression design places its signal on about 14 training rows per fold.
Under defaults GrootCV recovered it in 0 of 20 fits, and with
``min_data_in_leaf`` set to 3 or 10 in 20 of 20, over development seeds 0–19
of ARFS 8.1.1. The result covers that design, 2,400 rows and GrootCV's
default settings. Rare classification improved less, to at most 0.2 recall.
The maintainer kept the default learner settings.

Fixed groups
------------

Supply a mapping of group names to sequences of input column labels. A pandas
index or one-dimensional NumPy array can supply the labels. Each unlisted
column forms a singleton. An empty mapping requests singleton group mode. Evidence
rows use fitted column order, with groups ordered by their first member.
Every member receives its group's decision. The support mask and the
transformed data still describe individual columns.

Each shadow group uses one row permutation shared across its members. This
preserves the within-group relationships and can disrupt relationships with
other groups. Only SHAP is supported in group mode. For each explained row
and each output, sum the signed contributions of the group's columns.
Take the absolute value, sum across outputs and average across rows. The
same calculation applies to real and shadow groups. Opposing contributions
can cancel within a group. GrootCV normalizes the group scores with the
combined fold total described above.

Compare a group with shadows that have the same number of columns. Both modes
double complete shadow groups separately at each width, singletons included,
until at least five are available at that width. A single group therefore gets
eight shadow groups. Leshy redraws them in each iteration and uses their
percentile. GrootCV draws them once, slices the same copies in every fold and
uses the largest same-width shadow median divided by ``cutoff``. A width that
already has five groups keeps one shadow per group, but its scores can change
because the shadows added at other widths enter the training matrix and the
fold total. In feature mode GrootCV keeps one shadow per column, so with fewer
than five columns singleton group mode uses more shadows than feature mode.
Even eight shadow groups are a small reference, and a noise group can still
pass it by chance. Matching widths controls the number of summed contributions. Dependence and
the learner can still affect the score distribution.

In the `registered singleton-recall benchmark
<https://github.com/ThomasBury/arfs/blob/ce99aece085bc14df066538eedb89db0e1c07cc8/benchmarks/results/m02-b5500ee/decision/results.json>`_,
GrootCV in ARFS 8.1.1, with one shadow per group, kept the eight-column noise
block in 16 of 40 fits with fixed groups.
The recorded singleton-recall result measures recall for the neighboring
individual signal columns. The false-group counts describe selection of
noise groups.
The `equal-compute decision benchmark
<https://github.com/ThomasBury/arfs/blob/main/benchmarks/results/m04-458fedf/decision/summary.md>`_
repeated that check with the current group reference on seeds 300–319. Leshy
and GrootCV both recovered every neighboring signal column, grouped or not.

The `registered group reference comparison
<https://github.com/ThomasBury/arfs/blob/ecc9dcbd138e40283b77495a90dc4c0fc1e80d2c/benchmarks/results/m03-e1d387b/groups/candidate/summary.md>`_
(``benchmarks/results/m03-e1d387b/groups/candidate/summary.md``) paired the
current reference with 8.1.1 on seeds 200–219. On the design with an
eight-column noise block beside two signal and two noise singletons, GrootCV
kept the block in 6 of 40 fits instead of 24 under default settings, and in 5
instead of 18 with both versions at 192 trees. Group and singleton recall
stayed at 1 in every fit of the designs with signals, which are strong, so the
comparison does not show how weaker signals fare. With no signal at all, 14 of
40 default fits still selected at least one group, down from 33. With a pair of
substitutes beside ten singletons, only the pair gained shadows, and false
selections did not change detectably. Selection took longer because the
training matrix is wider.

Association-based grouping is outside this procedure. Defining it would
require decisions about asymmetric measures such as Theil's U, signed
associations and pairs for which the measure is undefined.

Exploratory results and observed errors
---------------------------------------

Each fit records applicable conditions in ``exploratory_reasons_``, emits a
``UserWarning`` for each, and marks the evidence rows as exploratory.

* For user-supplied GrootCV folds, row exchangeability is unverified. Index
  pairs and splitters do not identify which permutations would preserve
  dependence within clusters or over time.
* Non-uniform observation weights allow shadows to move feature values
  between differently weighted rows.
* Unequal group widths use separate shadow references. Width matching does
  not establish comparable score distributions across groups. GrootCV's
  warning states the number of shadow groups drawn at each width.

The benchmark measures the number of false features and the share of null
runs with any selection. With fixed groups it also reports selected declared
groups with no relevant member. A noise column in a selected mixed group
still counts as a false feature. Cluster-constant and autocorrelated noise
designs show what happens when row-wise shuffles break known dependence.
The benchmark also reports held-out loss, recall and compute, separately
from any nominal probability in the evidence table.
