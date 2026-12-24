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

# M03-B learner ablation registration

This registration follows step B1 of the approved M03 plan in
[PLAN.md](../PLAN.md). It is registered before any GrootCV learner default
changes. The ablation is descriptive. It informs the maintainer's choice in
B2, and the paired test in B3 on fresh seeds 200–219 decides adoption.

## Run

Run `benchmarks/selection.py --profile m03-ablation` from the released ARFS
8.1.1 wheel (SHA-256
`f2f4ab7246740b9109340789652739fa9cbdf2f30e9602971a1f3c9d505eda2a`, checked
against the release's `SHA256SUMS`), installed with the locked benchmark and
test requirements. Write the output to
`benchmarks/results/m03-<harness sha>/ablation/`, where the harness SHA is the
commit that holds this registration and the profile. Render `summary.md` with
`benchmarks/report.py` and commit both files with the worker log.

Use development seeds 0–19 with 2,400 rows per dataset and the 23 established
scenario-task pairs of the M02 default-settings panel, without the stress
designs. Every fit is GrootCV with its default settings as in that panel: the
default repeated folds on independent rows and the existing design-specific
folds on clustered or temporal rows, early stopping and the default iteration
ceiling, the task objective, fit and learner seeds, and one thread. The arms
differ only in the explicit `lgbm_params` they add:

| Arm | Added `lgbm_params` |
| --- | --- |
| defaults | none (the 8.1.1 defaults) |
| leaf3 | `min_data_in_leaf=3` |
| leaf10 | `min_data_in_leaf=10` |
| leaf3_bin1 | `min_data_in_leaf=3`, `min_data_in_bin=1` |
| leaf10_bin1 | `min_data_in_leaf=10`, `min_data_in_bin=1` |

## Report

For each arm, report feature recall (omitting null designs), false features,
held-out loss, normalized loss (held-out divided by the all-feature loss of
the same fit), fitted trees, selection runtime and peak worker RSS, with
rare-signal recall reported separately. For each arm other than the defaults,
report paired arm-minus-defaults intervals by scenario, task and seed, using
the M02 bootstrap (2,000 draws, RNG seed 42) and loss scaling, over all 23
pairs, over rare regression and rare classification separately, and within
each M02 R2 family restricted to these pairs. A missing, duplicate or failed
row prints NA for the affected comparison. Rows on clustered or temporal data
keep their exploratory labels.

The ablation applies no gate. Runtimes come from up to four concurrent
workers and are descriptive.

# M03-C group reference registration

This registration follows step C3 of the approved M03 plan in
[PLAN.md](../PLAN.md). It is registered before any fit on seeds 200–219. The
candidate draws at least five shadow groups for every group width in GrootCV's
group mode, doubling complete groups. B2 kept GrootCV's learner defaults, so
both wheels use the same learner settings in each panel.

## Run

Run `benchmarks/selection.py --profile m03-groups` once from each wheel, with
the same harness commit and the locked benchmark and test requirements:

- Candidate: a wheel built from the commit that holds this registration, the
  profile and the selector change.
- Reference: the released ARFS 8.1.1 wheel from tag `8.1.1` at
  `5c7c3e110eb188d98b1564d21dbd1f2e44c56e8d` (SHA-256
  `f2f4ab7246740b9109340789652739fa9cbdf2f30e9602971a1f3c9d505eda2a`, checked
  against the release's `SHA256SUMS`).

Write the outputs to `benchmarks/results/m03-<harness sha>/groups/candidate/`
and `.../groups/reference/`. Render the report with
`benchmarks/report.py <candidate> --reference <reference>`, which writes
`summary.md` and `decisions.json` beside the candidate results. Commit them
with both raw results and worker logs.

Use seeds 200–219, 2,400 rows per dataset, regression and classification, and
the four M02 fixed-group designs. Every fit is a grouped GrootCV:

| Panel | Settings |
| --- | --- |
| groups | The M02 group settings: three design-specific folds, 64 trees per fold, early stopping removed and the registered learner. Every fit in both arms must land within `192 / 21` trees of 192. |
| group_defaults | GrootCV's default settings: repeated folds, early stopping and the default iteration ceiling, with the task objective, fit and learner seeds and one thread. Fitted trees are reported and not matched. |

## Gates

Differences are candidate minus reference, paired by scenario, task and seed.
Average the two tasks within a seed, then use the M02 bootstrap (2,000 draws,
RNG seed 42). Adopt the change only if every gate holds in both panels:

| Design | Metric | Rule |
| --- | --- | --- |
| group_singletons | selection of the declared `noise_block` | upper 95% bound below 0 |
| group_singletons | false groups | upper 95% bound below 0 |
| group_singletons | singleton recall | lower 95% bound at least −0.05 |
| group_correlated, group_singletons, group_mixed, each separately | group recall | lower 95% bound at least −0.05 |

A missing, duplicate, failed or off-target row, or a pair whose data differ
between the wheels, makes the affected gate inconclusive. If any gate is not
met or is inconclusive, revert the selector change, keep the evidence and
return the result to the maintainer. On group_null, report false groups, false
features and the share of fits that select any group, without a gate.

## Pilot and cost

The pilot ran development seed 0 for every cell with both wheels, 32 workers
at three concurrent. All matched fits used 192 trees. Including startup and
scoring, a matched worker took about 6 seconds with either wheel. A
default-settings worker took 31 seconds on average with the candidate and 22
with 8.1.1, at most 47. Peak worker RSS was at most 281 MiB. The 640
registered fits should take about 50 minutes with four workers. Runtimes come
from concurrent workers and are descriptive.

# M04 equal-compute decision registration

This registration follows the approved M04 plan in [PLAN.md](../PLAN.md). It is
registered before any fit on seeds 300–319. It repeats the M02 decision runs
above and changes only the matching rule, the learner in the default-settings
panel and the seeds.

## Run

Run `benchmarks/selection.py --profile m04-decision` from an installed wheel of
the merged M03 code (`fe8f9c29dc622a8d3f54f1a00cb74f5d2ec65f3f`, wheel SHA-256
`d5672ba83f7e6f11634a2d5c259d3c485330a199208755f8b56fe341809dfddc`) with the
locked benchmark and test requirements. Write the output to
`benchmarks/results/m04-<harness sha>/decision/` and render it with
`benchmarks/report.py`. Commit the raw results, worker log and both reports.

Use seeds 300–319, 2,400 rows per dataset and every M02 decision panel: 96 and
192 trees, default settings, fixed groups, individual fits on the
signal-singleton design, and the grouped permutation comparator.

## Changes from M02

- **Matching.** A fit matches its target when its fitted trees are within
  `target / 21` of the target, or when it fitted fewer trees and its row has
  `stopped_resolved` set to true. Leshy sets it when it ends before `max_iter`,
  which it does only once every unit is confirmed or rejected. Those decisions
  are final, so the unused trees could not change the selection. Every other
  selector reports false. Any other shortfall, and any excess beyond the
  tolerance, stays unmatched.
- **Default-settings panel.** Leshy's 100-tree learner uses the LightGBM
  parameters GrootCV passes by default: the task objective, the learner seed,
  one thread and LightGBM's own values for the rest. GrootCV sets
  `is_unbalance` only when a class exceeds 80% of an unweighted binary target,
  which no registered design reaches.
- **Compute.** Report fitted trees for every fit. Runtime is the time each fit
  took, so a fit that stops early is charged only for the work it did.

R1, R2, the C6 group power check, the pairing and the bootstrap (2,000 draws,
RNG seed 42) are unchanged. If a cohort is still unmatched, the decision that
needs it stays inconclusive and returns to the maintainer. Do not change the
protocol during the run.

## Pilot and cost

The pilot ran every cell once on development seed 0, 236 workers at three
concurrent, in 985 seconds. Every matched-panel fit met the rule, 27 of them by
stopping once resolved. Including startup and scoring, a default-settings
worker averaged 64 seconds for Leshy and 21 for GrootCV, at most 100. Other
workers averaged about 5 seconds. Peak worker RSS was at most 269 MiB. The
4,720 registered fits should take four to six hours. If R1 reaches its runtime
tiebreaker, serial fits add about ten hours for the default-settings panel and
about one hour for each matched panel.
