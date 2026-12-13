# M02 benchmark registration

This registration follows the approved M02 criteria in [PLAN.md](../PLAN.md).
The pilot used development seed 0. The decision runs use seeds 100–119 with
2,400 rows per dataset. Run the existing full benchmark separately on seeds
0–19. The full results are descriptive and include the established outside
comparators. Only the decision runs determine R1, R2 and the group power check.

## Panels and settings

The two matched panels target 96 and 192 fitted trees. Each uses the 23
established scenario-task pairs for R1 and additionally includes clustered
noise and temporal noise for R2. The added noise column is constant within
each cluster or autoregressive over time. Its random draws are independent
of the target and the true predictors. Default-settings runs use the 23
established pairs.

| Selector | Matched settings | Default-settings panel |
| --- | --- | --- |
| Leshy | 12 iterations at most, with 8 or 16 trees per fit at the respective targets. Keep the 90th shadow percentile, 0.05 alpha, both correction steps and confirmed-only support. Allow the normal early exit once all decisions resolve. | Supply a task-appropriate 100-tree LightGBM estimator with the registered learner settings. Use the selector defaults apart from its fit seed. |
| GrootCV | Three of the existing design-specific folds, with 32 or 64 trees per fold and the early-stopping callback removed. Keep the default cutoff. | Use the default repeated folds on independent rows and the existing design-specific folds on clustered or temporal rows. Keep early stopping and the default iteration ceiling. Set the task objective, fit and learner seeds, and one thread. |
| BoostAGroota | One round of six fits with 16 or 32 trees per fit. Keep the default cutoff and delta. | Outside R1 and the default-settings panel. |

Use the existing seeded train/test splits and single-thread LightGBM
settings in `designs.py` and `learners.py`. Downstream loss is from the
same 40-tree task-specific learner or the intercept-only fallback when the
selection is empty. Exclude these fits from the selection tree count and
selection runtime. Use held-out log loss for classification, mean squared
error for regression and weighted mean Poisson deviance for Poisson.

For 12 candidates and `T=12`, a unit with eleven hits has a raw upper-tail
probability of `13 / 4096 = 0.003173828125`. Both the isolated-feature and
iteration cutoffs are `0.05 / 12 = 0.0041666667`. Leshy can therefore pass
both with one non-hit at the cap. The pilot also observed early exits under
the tree target. Those cohorts remain unmatched under the registered rule.

A matched cohort requires exactly one successful row per registered seed
for each compared method. Its fitted tree counts must all be within
`target / 21` of the target. Record tree counts, elapsed selection time,
worker peak RSS, outer training row counts and the observed pairs of
learner training rows and augmented widths. Report unmatched cohorts and
leave the affected decisions inconclusive.

The pilot completed 88 workers, including 12 default-setting fits. With two
concurrent workers, the default-setting fits took about 12.5 seconds per
worker on average including process startup and scoring, and at most 26.4
seconds in the pilot. At observed throughput the 920-fit default panel
alone would take about 96 minutes. Fit time varies by design and the
registered runs use up to four workers. The estimate excludes any serial
runtime tiebreaker.

## Fixed groups and group power

Run the four fixed-group designs with both SHAP selectors at the 192-tree
target. The declared groups cover correlated substitutes, a large noise
block amid noise singletons, the same large block beside two signal
singletons, and a block containing both signal and noise. Report group
recall using known relevant blocks, false declared groups with no true
feature, and false individual features including those in mixed groups.
Report singleton recall against the true singleton members of the declared
groups.

Fit the group's permutation comparator once on each of three inner splits
using 64 trees, the task loss and the fit and validation weights. For each
declared group, average the validation loss increase over five row shuffles
per fold, holding the fitted model fixed. Use one permutation for all
members of the group. Rank by mean loss increase, breaking ties in fitted
group order. For each SHAP result, evaluate the same count from the top of
the ranking on the untouched outer test set. Include repeated validation
scoring in its runtime. The comparator measures model reliance. Any use
with dependent rows is exploratory.

For each mode, pair its grouped and individual SHAP fits at the 192-tree
target on the signal-singleton design across regression and classification.
The lower bound of the paired 95% interval for grouped minus individual
singleton recall must be at least −0.05. An unmatched, inconclusive or
failing result returns to the maintainer.

## R1 and R2

Pair by scenario, task and seed, average the scenario-task differences
equally within each seed, then bootstrap those seed means with 2,000 draws
and RNG seed 42. Report the 2.5th and 97.5th percentiles. Use raw recall and
false-feature counts. Omit null cases from recall only. Scale paired loss
differences by the common all-feature loss for each cell. Missing or
nonpositive scales leave that loss comparison inconclusive.

For R1, a mode qualifies when the lower bound of its recall difference is
at least −0.05. Among qualifying modes, prefer fewer false features, higher
recall, lower normalized loss, then lower runtime. When both qualify, a
metric separates them only if its interval excludes zero. If reached,
measure runtime with serial fits using the same settings. Recommend a new
mode only when all three panels agree. Otherwise retain GrootCV and report
which decisions were inconclusive.

For R2, require a decisive R1 outcome and test the recommended mode
against BoostAGroota in both matched panels. Across ordinary regression,
ordinary classification, weighted including Poisson, clustered and
temporal families, the upper bounds for degradation must be at most 0.25
false features per fit, 0.05 recall and 0.01 normalized loss. Keep
BoostAGroota if any required cohort is unmatched or a margin fails. Keep
it also if, in any matched scenario-task cell, it beats both modes on the
same quality metric with both intervals excluding zero. Otherwise add a
deprecation notice and document migration and later removal.

The decision output stores the raw rows, `decisions.json` and the generated
report. Retain the harness and wheel hashes, package versions, settings and
seed lists. Any change to the registered procedure requires maintainer
approval and a new decision seed range.
