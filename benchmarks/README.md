# Selection benchmark

Use Python 3.12 and run these commands from the repository root.

```sh
uv sync --project benchmarks/powershap --locked --python 3.12
uv run --locked --group benchmark python -I benchmarks/selection.py --profile smoke --output /tmp/arfs-smoke
uv run --locked python -I benchmarks/report.py /tmp/arfs-smoke
```

The smoke run uses two seeds for the null, signal, mixed-type and Poisson
designs. The full run uses 20 seeds across all designs and takes longer. Run the
full baseline from a checkout of the base SHA. Invoke `selection.py` from the
milestone branch with Python from an environment containing the base wheel and
the locked benchmark dependencies. The working directory supplies the ARFS
source SHA. The JSON also records the harness file hashes, package versions
and wheel provenance, including the archive hash when available.
Keep `results.json` and the generated `summary.md`. Rerunning the same command
with the same inputs resumes from its last checkpoint. It reuses successful
cells and retries unavailable ones.

The M02 ``decision`` profile uses the seeds, settings and decision rules in
[DECISIONS.md](DECISIONS.md). Run it from an installed wheel with the locked
benchmark dependencies and a separate output directory. Generate its report
with the same ``report.py`` command. The registered full and decision runs
are manual.

The ``m04-decision`` profile repeats those runs on fresh seeds. It accepts a
Leshy fit that stops below its tree target once every unit is decided, and
gives Leshy GrootCV's LightGBM parameters in the default-settings panel. Its
registration is in the same file. The grouped-permutation rows in
`results/m04-458fedf/decision/` lack a tree count. `results/m04-458fedf/comparator/`
holds a later rerun of those 160 fits from the same wheel: identical results
at 192 trees each.

For feature-mode equivalence, run `python -I benchmarks/shadow_diagnostics.py
OUTPUT.json` from each installed wheel with the same locked dependencies and
single-thread settings. Compare the saved captures with
`python -I benchmarks/shadow_diagnostics.py CANDIDATE.json --reference M01.json`.
Names, masks, ranks and missing positions must match exactly. Numeric scores
and thresholds use absolute tolerance `1e-12` and zero relative tolerance.

## Data and costs

Each seed generates a fresh dataset. Clustered data hold out whole groups for
the final test, and temporal data hold out later observations. Selectors that
accept the supplied inner folds use GroupKFold for clustered data and
TimeSeriesSplit for temporal data. Leshy and BoostAGroota draw their own random
inner splits, stratified by class for classification, across groups or time.
All other final test sets are independent rows. Permutation importance uses an
inner held-out fold. The final test rows are used only to score the downstream
model. Correlated substitutes count as
relevant features and as one group. The rare-signal design places signal on at
most 1% of the rows. The Poisson design models count divided by exposure and
uses exposure weights in fitting and scoring.

Every selection fit uses one thread. Smoke runs process one cell at a time.
Full runs use up to four concurrent cells on multiprocessor machines. The
recorded worker count is part of the timing protocol. LightGBM-based methods share tree shape,
thread, seed and objective settings. Iterations target 96 trees. The harness
disables the LightGBM early-stopping callbacks for the budgeted GrootCV and
VariableImportance fits. The driver counts trees grown before any other early
stopping trims the returned model. For each scenario and task, a method joins
the matched comparison when all seeds are present and each ran within 96 / 21
trees of the target. That puts any two matched runs within 10% of each other.
Each method's seeds stay together when the report computes means and intervals.
Fixed feature-budget and unmatched methods have separate sections. Observation
weight support is recorded as an exploratory condition. The budget excludes
downstream evaluation models. Peak memory is the selection worker's high-water
RSS through the end of selection. On Linux the worker reads its own `VmHWM`
from `/proc/self/status`. The PowerShap worker reports its own RSS and package
versions from the separate lock. BorutaPy, PowerShap and ProbeFeatureSelection
use numeric category codes because their adapters require numeric inputs.

The report gives feature and group recall, the number of selected noise
features, test loss, selection time, peak RSS and trees grown. It includes test
loss for the fixed downstream model with all features and with the declared
relevant features. An empty selection uses a fitted intercept-only estimator.
The intervals resample seeds within each method, scenario and compute group.

## Selection rules and assumptions

| Method | Null reference and decision | Interpretation |
| --- | --- | --- |
| Leshy | Independently shuffle each shadow column across rows. A real feature scores a hit when its importance exceeds the configured shadow percentile. The default tests hits against a binomial probability of one half, with feature-level FDR and an iteration correction. | The binomial reference is nominal. It assumes fair, independent hits under the null. Refits share data, and the percentile and fitted learner affect that assumption. |
| GrootCV | Draw row-wise shadows once per fit and slice them across folds. Compare the median importance of each real feature to the largest shadow median divided by `cutoff`. | Empirical cutoff. The report measures observed false selections. There is no nominal per-feature error rate. |
| BoostAGroota | Make independently shuffled shadow columns and compare mean importance to the largest shadow mean divided by `cutoff` each round. | Empirical cutoff with repeated fits. Report observed false selections. |
| VariableImportance | Uses no permutation null. Sort features by held-out mean absolute SHAP contribution and keep the prefix that reaches the configured cumulative contribution threshold. | A ranking rule. Report observed false selections. |
| MRMR | Uses no permutation null. Rank weighted relevance against redundancy and stop at `k`, supplied from the synthetic ground truth. | Fixed-budget baseline with information about the true feature count. Report observed false selections. |
| BorutaPy | Independently shuffle shadow columns. Test repeated hits above the maximum shadow importance against the binomial reference. | The reference assumes independent fair hits and is nominal with repeated fits on the same data. The benchmark reports confirmed features. |
| PowerShap | Add an independent random probe in each fit. Compare the distribution of mean absolute SHAP values with the random probe and use the selector's percentile test. | The reference assumes the independent probe represents null importance. The benchmark uses a fixed iteration count and reports observed false selections. |
| ProbeFeatureSelection | Generate random probe features and compare cross-validated feature importance with the probe reference. | Empirical cutoff. Report observed false selections. |
| Permutation importance | Shuffle one predictor at a time in the inner validation fold. Keep a feature if the mean score decrease exceeds twice its standard deviation over five shuffles. | Empirical cutoff. Report observed false selections. Correlated predictors can share or mask their effects. |

Row-wise perturbations break dependence in the clustered and time-series
designs. The benchmark flags those results as exploratory in the worker log and
the output. It also flags weighted designs for selectors that cannot consume
weights. Downstream fits and losses still use the design's weights.
In weighted and Poisson fits, BoostAGroota uses the supplied weights to fit the
model, but its shadows shuffle feature values across rows with different
weights. The M02 decision report flags this condition alongside the random
inner splits on dependent data.
