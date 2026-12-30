# ARFS plan progress

## M01 — Reproducible pipelines, packaging and baseline benchmark

- Status: merged
- Risk: medium
- Depends on: none
- PR unit: M01

- Base SHA and branch: `8daac1eadaf8a50423b77e62e64523221856da99` on `main`.
- Approved plan: `6d1e938ebdb54aaa6957716f5e8c5c312a4c8852` on `feat/m01-reproducible-pipelines`, amended at `c0ea88f`.
- Acceptance tests: `tests/test_m01_acceptance.py` frozen at `f119b6267b2e8cddadf150983724294cde26bacc` and `tests/test_pipeline_contract.py` frozen at `4537c261307e1355aa024b82fde86150ace988f0`. Both files are unchanged since the pipeline test commit.
- Host: Codex. The medium tier calls for high effort for the host and reviewer. Claude Code 2.1.341 supports the required read-only options and high effort.
- Subscription preflight: both API keys unset. `codex login status` confirmed ChatGPT sign-in. `claude auth status` confirmed Claude Pro subscription sign-in.
- Base checks:
  - `uv lock --check` → 0.
  - `uv run --frozen python -m pytest -q` → 2. Pytest discovered dependencies’ tests in the local `docs/_build/tutorial-validation` cache, causing 67 collection errors.
  - `uv build` and `uv pip check` → 0. The installed wheel import and metadata version check passed on Python 3.12.7 with locked dependencies.
  - `python -I -m pytest tests -q --tb=short -p no:cacheprovider` in the clean installed-wheel environment → 0. 2,403 passed and 2 skipped.
  - `ruff check --no-cache .` with the CI-pinned Ruff 0.17.0 → 0. The plan’s `uv run --frozen ruff` commands failed to spawn Ruff because it is provided separately by CI.
  - `ruff format --check --no-cache .` with Ruff 0.17.0 → 1. The base has 21 files that Ruff would reformat. The repository’s Ruff workflow runs lint only.
  - GitHub Actions passed on the base SHA. [Ruff](https://github.com/ThomasBury/arfs/actions/runs/48886770531), [Installed wheel on six configurations](https://github.com/ThomasBury/arfs/actions/runs/48886770703).
  - The median `arfs.association` import took 5.95 seconds across three fresh Python 3.12.7 processes using the locked wheel environment. All three loaded `lightgbm` and `matplotlib`. `shap` was absent in all three.
- Review round 1 reviewed `981ae644ca05b5559a914f2cfe179649420170ae` using Claude Code at high effort in plan mode, exit 0. Output is in `.venv/arfs-m01/review/review-981ae64.md`.
- Review round 2 reviewed `cb37713aeccd846f9e8de2d59177b2e28a014dd4` using the same read-only settings, exit 0. Output is in `.venv/arfs-m01/review/review-cb37713.md`.
- Review round 3 reviewed `833ebd5bb501e9b3213dab3dc6d76d229fe539e0` using the same read-only settings after the full baseline was committed, exit 0. Output is in `.venv/arfs-m01/review/review-833ebd5.md`.
- Review round 4 reviewed `d630a776c1e2064db0862fabfd880134fa99cfc6` at the maintainer's request using the same read-only settings, exit 0. Output is in `.venv/arfs-m01/review/review-d630a77.md`.
- Review round 5 reviewed `f3558d72221f3e242e551afd900fc5fa75323123` using the same read-only settings, exit 0. Output is in `.venv/arfs-m01/review/review-f3558d7.md`.
- Review round 6 reviewed `d5accdcf8502738d5956fe0ce63cea6c126a6196` using the same read-only settings, exit 0. Output is in `.venv/arfs-m01/review/review-d5accdc.md`.
- Approved clarifications: recorded in `PLAN.md`. They apply to the summary API and its tests, weight routing, the scenario ground-truth check, benchmark comparability and the full baseline run.
- Claude authorization: automatic approval review initially rejected the request. The maintainer then explicitly authorized the scoped transfer to Anthropic for acceptance-test design and the later read-only review. The test author received only the M01 plan excerpt, public API signatures and historical example inputs and outputs. The CLI confirmed plan permissions with all tools disabled.
- Acceptance-test design: the initial Claude run produced no output before it was stopped. The streaming retry used `claude-opus-5-5` and reached its seven-minute timeout (exit 124) without returning test files. The retry now asks for one test file per fresh session at medium effort.
- Base acceptance results for C–F: `python -I -m pytest tests/test_m01_acceptance.py -q --tb=short -p no:cacheprovider` → 1, with 10 expected failures and 4 passes. The missing summary, rendering, Patsy output, migration and lazy import behavior accounts for the failures. The four preserved Gower ranking cases passed. Rich was installed as a test prerequisite in the isolated base environment. Before freezing, the host formatted the returned tests with Ruff and added the explicit `check=False` that Ruff requires. The rerun gave the same results, and the file passed the pinned Ruff lint and format checks.
- Base pipeline acceptance draft: `python -I -m pytest tests/test_pipeline_contract.py -q --tb=short -p no:cacheprovider` → 1, with 49 passes and four failures. Two preprocessing steps lack pandas output configuration. The ordinal encoder rejects `sample_weight` destined for the next step. The fourth failure came from a draft fixture that expected `MissingValueThreshold` to change its selection with weights. Its public contract says the weights are ignored.
- Base pipeline acceptance after correction: the host corrected the fixture's weight-sensitivity classification before freeze, retaining the routed-versus-direct assertion. The same command returned 1 with 50 passes and the three expected preprocessing failures. The authoring transcript and base logs are under `/tmp/arfs-m01-acceptance.ry1Dqs/`.
- Packaging preflight: `uv pip compile --only-binary :all:` resolved the proposed runtime and test dependencies on Python 3.13, 3.14 and 3.15. Python 3.14.7 was installed in a temporary directory for the wheel test. Installed-wheel tests on those versions are pending.
- Further approved clarifications: use a separate locked PowerShap environment. A minimal `uv lock` probe confirmed that PowerShap 0.1.0.1 requires `shap>=0.45.0,<0.46`, which conflicts with ARFS's `shap>=0.47.0`. A standalone Python 3.12 binary dependency probe resolved PowerShap with `shap==0.45.1` and `numpy==1.26.4`. The maintainer also approved updating the doctest and installed-wheel assertions for the DataFrame and Rich contract.
- Implementation checks: 246 focused source tests passed before the Gower removal, and the focused transformer and benchmark regression run passed all 68 tests after the added row-alignment checks. The first Python 3.13 pre-removal wheel run passed with 2,453 tests and two existing skips. Focused 3.14 and 3.15 wheel runs passed 99 tests each. The 3.14 full suite reproduced a subprocess serialization failure in Joblib 1.4.2. The same two reproducing tests passed with Joblib 1.6.0, now required on Python 3.14 and newer. A fresh full rerun is in progress.
- The first parallel matrix run filled the temporary filesystem while extracting dependencies. Local matrix environments and logs now live under `.venv/arfs-m01/`. The isolated PowerShap installation and its representative regression and Poisson comparisons passed. Ruff 0.17.0 keeps the previous inferred `py39` lint target explicitly, avoiding a change to lint expectations when the package's Python floor changes. The frozen tests are unchanged.
- The reference branch `reference/gower-topn` points to the approved base SHA. GitHub installed-wheel CI passed on that base before API removal. The pre-removal candidate passed the full local Python 3.13 and 3.14 suites. Final-branch GitHub CI remains pending branch publication authorization.
- The first smoke run completed 126 cells in 552.99 seconds. The revised compute-matched smoke run completed all 126 cells in 683.23 seconds, and the complete-smoke validator passed. The one-seed adapter check exercised all 207 scenario, task and method combinations, and all nine methods reproduced a same-seed selection. The initial full run was stopped after the compute-matching finding. The next full run was stopped after the provenance finding. Their checkpoints are diagnostic evidence.
- The first complete 20-seed baseline finished in 7,368.13 seconds using the verified base wheel. All 4,140 expected cells succeeded. Commit `833ebd5` contains this first run. Round 4 found a defect in its Linux peak RSS readings, and the corrected run below replaces those results.
- All 14 frozen C–F tests passed against the final Python 3.13 wheel after adding the removed function names to the upgrade entry. The actual CHANGELOG recipe returned the historical positions for both frame and array queries. Final six-configuration wheel verification is in progress.
- Import measurement on the final Python 3.12 wheel: alternating three fresh-process imports for each wheel gave medians of 3.519 seconds on the base and 3.478 seconds on the candidate. The candidate left LightGBM, Matplotlib and SHAP unloaded in every process. Treat the times as observations because the installed dependency snapshots differed and other verification was running.
- The three focused parallel-processing tests passed on Python 3.13.15 with Joblib 1.4.2. The format check flags the same 21 baseline files after formatting the new README example.
- Review findings and dispositions:
  - **Confirmed, fixed.** G7 and S2 require committed full baseline results. The full run, raw results and generated report are recorded above.
  - **Confirmed, fixed.** Adaptive tree budgets made key ARFS methods incomparable. Per-seed cohort assignment biased interval membership. Revised iteration counts and fixed-round GrootCV and VariableImportance training address the cost gap. Cohorts now use every seed in a scenario, task and method. Weight metadata is reported separately. Both null and signal probes put Leshy, GrootCV, VariableImportance, BorutaPy, PowerShap, ProbeFeatureSelection and permutation importance in the matched cohort across both smoke seeds.
  - **Confirmed, fixed.** An array-returning preprocessing step led the following selector to report placeholder feature names. The regression initially failed with phantom `x0` and `x1` rows. The summary now supplies the fitted names carried from the previous step when the next step lacks its own. The regression passed after the fix.
  - **Confirmed, fixed.** The migration test now executes the actual CHANGELOG snippet on the historical undefined-distance examples, including requests with too few finite neighbors. The upgrade note explains the shorter result.
  - **Confirmed, recorded.** Both import-time medians and the fresh-process module check are recorded above.
- Round 2 findings and dispositions:
  - **Confirmed, partially resolved.** The 20-seed baseline is complete and verified. Hosted workflow results remain outstanding.
  - **Confirmed, fixed.** Array-backed Patsy designs retain logical passthrough labels in the summary, including through a later selector. The new regression also checks the pipeline feature names through Patsy.
  - **Confirmed, fixed.** The duplicate import was removed from the migration example.
  - **Rejected in part.** The initial clarifications were already in `6d1e938:PLAN.md`, including the weight scope, signal scenario check and manual full profile. **Confirmed and fixed in part.** CI now runs the validator in `tests/test_benchmark_harness.py` against the entire smoke result and generated report. The validator passed against the local revised run.
  - **Confirmed, improved.** The README now uses seeded MRMR and asserts identical support at each refit. The documentation and transformer checks passed, 62 tests total.
  - **Confirmed provenance gap, fixed.** Results record the installed ARFS build identity and archive hash when available. Before the final run, the runner verified the installed wheel's SHA256 `4feed1ed1bb36747b2bf45f2fe38fd3c5ed8bb53798a03f0534498c80c27a6d1` and compared all 19 packaged source and resource files byte for byte with `8daac1e`.
- Round 3 findings and dispositions, corrected in `e64e608`:
  - **Confirmed, fixed.** A nested pipeline can provide `get_feature_names_out` and raise `AttributeError` because a child cannot name its outputs. The regression failed against the previous installed wheel and passed with the correction. The summary skips that column and continues with subsequent steps.
  - **Confirmed, fixed.** The Upgrading section now documents removal of the published `highlight_discarded` helper and gives terminal and HTML alternatives.
  - **Confirmed, fixed.** The signal design test now checks all applicable regression, binary classification and Poisson tasks. The 21 ground-truth checks passed.
  - **Confirmed, fixed.** The generated report discloses fixed LightGBM rounds for GrootCV and VariableImportance. It marks 37 exploratory cohorts in the tables. The raw baseline file and the benchmark measurement code are unchanged by this report revision.
  - **Confirmed, open.** Final GitHub Actions wheel and smoke jobs require branch publication. The 15-minute hosted smoke timeout also covers environment setup and report validation.
- The round 3 correction passed 106 focused source tests, including the new regressions and frozen acceptance suites. Ruff lint, lock validation, report regeneration and the complete revised smoke result validator returned 0.
- The `981ae64` wheel passed all six local configurations. Each had two existing skips. Python 3.11 minimum passed 2,440 tests, and each other configuration passed 2,424. The `cb37713` Python 3.12 wheel passed 2,430 tests and two existing skips.
- The corrected `5be12bd` wheel passed all six local configurations. `uv pip check`, the isolated installed-wheel import and metadata check, and `python -I -m pytest tests -q --tb=short -p no:cacheprovider` returned 0 for each environment. Python 3.11 minimum passed 2,447 tests. Python 3.11 through 3.14 locked and Python 3.15 with newer dependencies each passed 2,431 tests. Each configuration retained the same two skips. The frozen acceptance diff returned 0. Logs are under `.venv/arfs-m01/final-round2/`.
- The final `e64e608` wheel passed all six configurations with the same build, installation, metadata and pytest commands used for `5be12bd`. Python 3.11 minimum passed 2,458 tests, and each other configuration passed 2,442. Each retained the two existing skips. Ruff's format check identifies the same 21 files as on the base, and the final frozen acceptance diff is empty. Logs are under `.venv/arfs-m01/final-round3/`.
- The maintainer authorized publication of `feat/m01-reproducible-pipelines`. At `d630a77`, all six [installed-wheel jobs](https://github.com/ThomasBury/arfs/actions/runs/48959035434), [Ruff](https://github.com/ThomasBury/arfs/actions/runs/48959035499), and the [benchmark smoke job](https://github.com/ThomasBury/arfs/actions/runs/48959035488) passed. The smoke job took about 3 minutes 19 seconds from setup to completion.
- Round 4 findings and dispositions:
  - **Confirmed, fixed.** The previous Linux worker and its deliberately memory-heavy parent both reported 298,819,584 bytes with `getrusage`. The runner and the isolated PowerShap worker now read Linux's per-process `VmHWM`, and the same regression passed. The corrected 20-seed run uses the same verified base wheel and an updated harness snapshot.
  - **Confirmed, fixed.** An unfitted selector before a stateless final step yielded an empty summary. The regression failed against the previous wheel. The summary now checks fitted steps and propagates `NotFittedError` separately from missing feature names. The regression and the nested-pipeline preservation case passed against the corrected source.
  - **Confirmed, fixed.** The changelog now names Jinja2 as a separate requirement for pandas HTML styling.
  - **Confirmed, documented.** Joblib fails to serialize a fitted Patsy design on the base wheel and the candidate. B4 applies to steps with a random state. The unchanged serialization limitation is now in the public transformer docstring.
- The `fcab73e` wheel built and installed in a clean Python 3.12 environment. The isolated suite passed 2,444 tests with two existing skips. Eight focused summary checks passed against the Python 3.11 minimum environment. A nested unfitted selector also raised `NotFittedError` on the corrected wheel.
- The corrected 20-seed baseline finished in 7,322.02 seconds. From the detached base checkout, `python -I /path/to/benchmark-snapshot/selection.py --profile full --output DIR` returned 0 using the verified wheel. Validation found each of the 4,140 expected cells exactly once, all successful, and matched the recorded base SHA, wheel hash and harness source hashes. The tree budget matched in 180 of 207 cohorts. Four BoostAGroota cohorts had unmatched budgets and 23 MRMR cohorts used a fixed feature budget. The output flags 740 exploratory cells. Against the first complete run, all measured differences were confined to wall time and peak RSS. `python -I benchmarks/report.py benchmarks/results/baseline-8daac1e` returned 0 and reproduced the report byte for byte. [Raw baseline](benchmarks/results/baseline-8daac1e/results.json), [generated report](benchmarks/results/baseline-8daac1e/summary.md).
- The corrected baseline commit `f3558d7` passed [all six wheel jobs](https://github.com/ThomasBury/arfs/actions/runs/48970639967), [Ruff](https://github.com/ThomasBury/arfs/actions/runs/48970639964), and the [benchmark smoke job](https://github.com/ThomasBury/arfs/actions/runs/48970640073). Round 5 independently verified baseline coverage and provenance, and confirmed the two frozen test files are unchanged.
- Round 5 findings and dispositions:
  - **Confirmed, fixed.** Checking every step with `check_is_fitted` rejected custom stateless transformers in fitted pipelines. The regression failed against the previous installed wheel. The summary now relies on the pipeline's fitted-state check and preserves `NotFittedError` from steps that report it through `get_feature_names_out`. The previous unfitted-pipeline regression still passes.
  - **Confirmed, fixed.** The previous wheel produced indistinguishable feature labels and truncated states at 80 columns. Terminal tables fold cells, and redirected tables use enough width for all names and states.
- All ten focused summary tests passed on Python 3.12 and on Python 3.11 with minimum dependencies. `d5accdc` passed [all six wheel jobs](https://github.com/ThomasBury/arfs/actions/runs/48971420068), [Ruff](https://github.com/ThomasBury/arfs/actions/runs/48971420063), and the [benchmark smoke job](https://github.com/ThomasBury/arfs/actions/runs/48971420071).
- Round 6 found two minor defects and no blocking or major findings:
  - **Confirmed, fixed.** Narrow terminals could crop trailing selector columns. Tables that cannot fit all state columns are rendered at full width without cropping. The regression covers both terminal and redirected output at 80 columns.
  - **Confirmed, fixed.** A model after an unnamed array step could introduce all-NA placeholder rows. The summary now generates anonymous input rows only when the step can supply its output feature names. The model-input regression failed before the correction and passed afterwards.
- The final summary corrections passed 12 focused checks each on Python 3.12 and Python 3.11 with minimum dependencies. Ruff lint passed, the frozen acceptance files are unchanged, and the benchmark files match `f3558d7`.
- The final implementation commit `f7be4f6e0b1433de0200b5aab6637c3dc9ddb7fa` passed [all six wheel jobs](https://github.com/ThomasBury/arfs/actions/runs/48972036286), [Ruff](https://github.com/ThomasBury/arfs/actions/runs/48972036337), and the [benchmark smoke job](https://github.com/ThomasBury/arfs/actions/runs/48972036350), including validation of the complete smoke output. The same 21 baseline files remain in Ruff's format-check output.
- PR delivery prepared ARFS 8.0.0 in `138db29`. The clean Python 3.12 installed-wheel suite passed with 2,448 tests and two existing skips. All 16 GitHub Actions jobs passed on that commit. [PR #85](https://github.com/ThomasBury/arfs/pull/85), [Codex review](https://github.com/ThomasBury/arfs/pull/85#issuecomment-7660455249).
- CodeRabbit review of `138db29` reported three findings. Its coverage report excludes the lockfiles and flags the raw baseline JSON as too large for full review. The raw baseline and generated report still match the completed run byte for byte. [Review](https://github.com/ThomasBury/arfs/pull/85#pullrequestreview-6315710735).
  - **Confirmed, fixed.** Resume previously treated unavailable cells as completed. The regression reproduces the stale PowerShap result, then verifies that a retry replaces it and leaves successful cells alone. [Finding](https://github.com/ThomasBury/arfs/pull/85#discussion_r4900855418).
  - **Confirmed, fixed.** Polars output could assign renamed input columns to the wrong fitted names. The installed-wheel probe reproduced the swapped values with Polars 2.2.0. The transformer now checks fitted names before wrapping either pandas or Polars output. The same probe verifies correct output on matching inputs and the default output behavior. [Finding](https://github.com/ThomasBury/arfs/pull/85#discussion_r4900855422).
  - **Confirmed, fixed.** The previous Intel macOS Python 3.11 lock selected llvmlite 0.36.0 and Numba 0.53.1, and binary-only installation failed. The platform-specific lock constraint selects Numba 0.62.1, llvmlite 0.45.1 and NumPy 2.3.5. `uv lock --check` passed with uv 0.12.15. A binary-only install into a temporary target from Linux downloaded and installed all 35 locked Intel macOS runtime dependencies. The Linux probe did not execute Mac binaries. Runtime pins matched the previous lock across 24 other platform and Python combinations. [Finding](https://github.com/ThomasBury/arfs/pull/85#discussion_r4900855446), [Numba release notes](https://numba.readthedocs.io/en/stable/release/0.62.0-notes.html).
- The rebuilt wheel passed 149 focused tests across the benchmark harness, transformers and frozen acceptance suites. Ruff lint passed, the formatter flagged the same 21 files as on the base, and the frozen test and baseline result diffs were empty.
- [PR #85](https://github.com/ThomasBury/arfs/pull/85) merged into `main` at `63be2b1773f66b2b45f3e4c8c942457edc483ee7`. The merge tree matches the reviewed head `80b11b4b7c74554d951664892e3b2e4e9f811d44`, which passed all 16 CI jobs and the local Python 3.12 installed-wheel suite with 2,450 passed and two skips. All three review threads were resolved. The reference branch `reference/gower-topn` is local. [Checks](https://github.com/ThomasBury/arfs/pull/85/checks), [Codex](https://github.com/ThomasBury/arfs/pull/85#issuecomment-7660809808), [CodeRabbit](https://github.com/ThomasBury/arfs/runs/150817786108).

## M02 — Shared shadow engine, evidence table and group selection

- Status: merged. Implementation in PR #86, closeout in PR #87 at `8ff7d58`. S2's equal-compute comparison is recorded as unmet and carried into M04.
- Risk: high
- Depends on: M01 merged with its benchmark baseline committed. Verified at `63be2b1773f66b2b45f3e4c8c942457edc483ee7` on `main`.
- PR unit: M02
- Base and branch: `63be2b1773f66b2b45f3e4c8c942457edc483ee7`, `feat/m02-shared-shadow-engine`.
- The maintainer approved M02 as written and authorized Claude to design acceptance tests from the approved M02 requirements, public interfaces and baseline test evidence, and to review the committed M02 and combined M01–M02 diffs and relevant source.
- Checks on the prospective base: `uv lock --check --offline` with uv 0.12.15 → 0. `ruff check --no-cache .` with Ruff 0.17.0 → 0. `python -I -m pytest tests/test_known_truth.py -q --tb=short -p no:cacheprovider` against the installed 8.0.0 wheel with the same source tree → 0, 12 passed. The baseline files match `f3558d7`. [Installed wheels](https://github.com/ThomasBury/arfs/actions/runs/49099184440), [Ruff](https://github.com/ThomasBury/arfs/actions/runs/49099184412), [benchmark smoke](https://github.com/ThomasBury/arfs/actions/runs/49099184428).
- Rechecked the lock with uv 0.12.15, Ruff 0.17.0, the base wheel build, PowerShap lock and install, and the twelve installed-wheel known-truth tests locally. All exited 0. The Python 3.12 Sphinx build with locked docs dependencies and the base wheel exited 1 with four undefined-substitution errors in existing association and MRMR docstrings.
- Captured diagnostics for 62 fixed-seed, one-thread fits on the reviewed M01 wheel. They cover the smoke matrix and known-truth cases, plus Leshy permutation, native, early stopping and scikit-learn forest paths and multiclass contributions from each selector. The wheel SHA-256 is `7e252ed6a1be1714247c74a3f1c5fc6b2ad2b04a53ed1d23e053682e3f13d543`. The local capture is `.venv/arfs-m02/diagnostics-63be2b1.json`.
- Frozen acceptance tests: `b83052b`, `tests/test_m02_acceptance.py`. Claude Code 2.1.346 authored the suite at high effort and corrected two base-order and fitted-state assumptions before the freeze. `python -I -m pytest tests/test_m02_acceptance.py -q --tb=short -p no:cacheprovider` on the base wheel → 1, all 16 preservation tests passed and all 130 new cases failed for the missing M02 behavior. Ruff on the acceptance file → 0.
- The shared permutation wheel and the subsequent evidence/group wheel each reproduced all 62 base diagnostic records byte for byte. The shared permutation wheel passed 172 targeted tests with two skips. The evidence/group wheel passed 339 targeted tests with two skips and the decision CLI case deselected during development. The benchmark reference and harness tests passed 29 cases.
- The development-seed pilot completed 88 workers. The registration in `benchmarks/DECISIONS.md` records settings, match rules and the default-settings duration estimate before any run on seeds 100–119.
- The first full candidate run reproduced ten failures in the existing Leshy support tests. The evidence code assumed the private helper returned the new iteration windows and a NumPy threshold history. `b5500ee` restores the helper's final threshold and accepts its existing list history. The interrupted smoke results are retained locally and contain no decision seeds.
- Approved deviation from M01: GrootCV's configured DataFrame outputs align values with fitted feature names when the historical selection order differs from input order. The default transform order and recorded selection diagnostics are preserved. The issue reproduced on the M01 wheel with `selected_features_` in `a, z` order under column names `z, a`. The registered benchmark uses `fit` and `get_feature_names_out`, and remains pinned to `b5500ee`.
- The `b13a804` installed wheel passed `python -I -m pytest tests -q --tb=short -p no:cacheprovider` on Linux CPython 3.12.7 → 0, 2,601 passed and two skipped. Its 196-case focused run passed, including the frozen M02 suite and both new pandas output regressions. Both regressions failed on the M01 wheel because the values were swapped. A Polars 2.2.0 probe checked names, order and values. The `b13a804` wheel SHA-256 is `07ca95f2d6aea7d48a84ff7e90ee64be6a90dc3d444c1d88724313a6bb99e1c3`.
- The installed `b5500ee` wheel passed all 126 smoke cells and the repository's complete-smoke validator. Its wheel SHA-256 is `58a1017d38c3dea02240dff9b65da711663b6a9505812442f7ae514b489037c2`. The registered group power cohorts run first in the decision checkpoint. The full profile and the remaining decision cohorts use that same checkout and wheel.
- The registered group power comparison completed all 160 SHAP fits and their 40 permutation companions. GrootCV passed with a paired singleton recall interval of `[0, 0]`. Leshy was inconclusive under the registered tree match. All grouped and individual regression runs stopped at 128 trees, as did 10 of 20 grouped classification runs. The result was referred to the maintainer under C6.
- Claude `xhigh` code review completed against `b13a804`, exit 0. Output is stored in `.venv/arfs-m02/review-b13a804.md`. The reviewer independently checked the 62 recorded diagnostics and 20 additional feature-mode fits against M01.
  - **Confirmed.** Leshy's early exit caused the C6 outcome above. Development-seed fits also show the risk of unmatched R1 cohorts. The registered match rule already defines unmatched cohorts as inconclusive. The remaining decision run is held for the maintainer's decision. Changing the registered comparison requires approval and fresh seeds.
  - **Pending.** The full and decision results and their method chooser and CHANGELOG citations are incomplete. The smoke and group-power checkpoints are available.
  - **Confirmed.** The decision summary omitted exploratory labels present in the raw rows. The reporting correction identifies the benchmark conditions and the fit's reasons. The raw benchmark checkout and its verified protocol hashes are unchanged.
  - **Confirmed.** The CHANGELOG needed explicit warning conditions. It now lists them.
  - **Confirmed.** The diagnostic comparison needed a durable comparator and reference. The standardized captures match byte for byte, and the comparator checks exact metadata, labels, ranks and missing positions with `atol=1e-12, rtol=0` for scores.
  - **Confirmed.** Added reference cases for incomplete matched cohorts, the BoostAGroota cell veto, group power, group false counts, and the stress designs.
  - **Confirmed, pre-existing.** Sphinx has the same four substitution errors on base and candidate. Maintainer acceptance is pending.
- Independently reproduced group support and transform failures for fitted columns labelled `None`, `pd.NA`, or `NaN`. Commit `47561f4` preserves the group's fitted labels and all members in support and output. The isolated wheel passed 38 focused tests. The registered data uses string column labels throughout, and this fix leaves its fitting and scoring logic unchanged.
- The final review and combined M01–M02 review remain pending until the benchmark evidence and corrections are committed. Treat concurrent-run wall times as descriptive. The registered R1 runtime comparison uses serial measurements only if reached.
- Checkpoint at `0368508`. The follow-up Claude `xhigh` review exited 1 with the subscription limit reached and a reset time of 16:30 Europe/Brussels. The output is stored in `.venv/arfs-m02/review-0368508.md`. The quality-first implementation skill requires a checkpoint at this point. A same-provider substitute requires maintainer approval.
- `uv lock --check --offline`, `uv build --offline` and the installed-wheel dependency check passed for `0368508`. Python 3.11 minimum-dependency checks for the corrected output and benchmark rules passed all 18 cases. The post-review focused run passed 181 tests, including the frozen acceptance suite. The diagnostic comparison passed all 62 cases. The `0368508` wheel SHA-256 is `baa3838e8d052d0c9398057799aae9afa4c699df79b2099e076dee947a6310ad`.
- Linux Python 3.11 locked and Python 3.12 locked both completed with 2,601 passes and two skips on `b13a804`. The exact `0368508` Python 3.12 full suite and the remaining `b13a804` Linux matrix runs were still active at the checkpoint. Hosted checks have not run for M02.
- Stable evidence is committed under `benchmarks/results/m02-b5500ee/`. `decision/results.json` is the C6-only checkpoint with 200 successful rows. The remaining decision cohorts are held before launch. The full benchmark had recorded 351 of 4,140 successful cells at the checkpoint and continues in the detached `b5500ee` checkout. It writes its separate `full/` checkpoint and report on completion.
- The maintainer chose plan mode. Claude Code 2.1.346 completed an independent read-only challenge at xhigh against `63be2b1`, exit 0. The output is stored locally in `.venv/arfs-m02/plan-challenge-63be2b1.md`. Its new simulation runs are challenge evidence and the draft does not use them to choose a default.
- Plan challenge findings and dispositions.
  - **Confirmed.** Leshy's default reference is the configured percentile. At eight iterations, seven hits give a raw upper-tail probability of 0.03516 against the 0.00625 iteration cutoff. The revised draft specifies the actual rule, a feasible iteration cap and a separate default-settings panel.
  - **Confirmed.** The current report uses per-method intervals. Across the original classification cells, a paired seed bootstrap of Leshy minus BoostAGroota loss gives a mean of about 0.00322 with an interval above zero. Restricting the same calculation to matched cohorts gives about −0.00021 with an interval spanning zero. BoostAGroota missed the budget in four cells, including both null cases. The revised draft registers cohorts and paired differences, holds out fresh seeds and requires complete matched evidence and explicit quality margins.
  - **Confirmed.** Private helper patches in existing tests constrain the extraction, and the smoke JSON lacks full diagnostics. Keep the existing fit paths and test seams. Capture diagnostics in the same environment from the merged wheel and preserve the original assertions.
  - **Confirmed.** The selector arguments and evidence window needed definitions. Propose keyword-only groups on the two named selectors, exact evidence rules and tests for both fit paths. In particular, Leshy's tentative state follows its weak-feature support and the p-value uses the deciding iteration.
  - **Confirmed with a different remedy.** Unequal widths can raise the shadow reference for singletons. The approved plan keeps the requested power check and compares to same-width shadows. It specifies multi-output aggregation, rejects missing members and counts both false groups and false features.
  - **Confirmed.** Fold index pairs carry no row-dependence metadata. Warn on custom folds, document Leshy's assumption and add benchmark cases with dependent predictors. Run the full benchmark with an installed wheel because the harness rejects editable installs.
  - **Kept as one PR.** Use sequential verification checkpoints within M02. M01 is merged, and 8.0.0 had no remote tag or release at plan review. Publication timing remains a separate maintainer decision.
- The [full benchmark](benchmarks/results/m02-b5500ee/full/summary.md) completed all 4,140 cells successfully on the registered `b5500ee` wheel and seeds 0–19. The raw results cover every expected scenario, task, method and seed exactly once. The harness hashes match the pinned checkout and the report regenerates byte for byte. Concurrent timings are descriptive. The C6-only decision checkpoint remains separate.
- The full Linux Python 3.12 installed-wheel suite on `0368508` completed with 2,614 passes and two skips.
- Seven regression cases reproduced findings from the CodeRabbit review on `fc85424`. Both selectors now resolve fitted labels on the column axis, and group validation requires exact labels. GrootCV keeps selected NaN labels in its support and passes categorical positions for real and shadow columns. The registered R2 evaluator records unmatched stress cohorts as blockers. The acceptance recorder uses targets to identify the real rows and checks every fit matrix with the original permutation assertions.
- The rebuilt wheel passed all 18 targeted review checks. The benchmark artifacts retain their original wheel and harness hashes. CodeRabbit reported a coverage gap on the full raw JSON, which was independently checked against all registered cells and the regenerated report.
- The rebuilt wheel matched all 62 M01 feature-mode diagnostics and passed 357 selector and benchmark tests. Hosted CI exposed a test spy that still expected categorical names from the private GrootCV training helper. The spy now checks positions and looks up their original feature names in the fitted LightGBM model. All 30 shadow-contract tests passed locally after the correction.
- Further label checks reproduced a conversion of nanosecond datetime and timedelta labels to integers. The lookup now constructs the object index directly in pandas. The rebuilt wheel passed 57 shadow, output and benchmark tests, and exact temporal and Boolean lookups also passed with pandas 2.2.3.
- Codex reproduced a failure when Leshy built evidence from MultiIndex columns after fitting. The evidence table now preserves the tuple labels through the shared label index. The rebuilt wheel passed all 58 focused tests, including a real Leshy fit and transform with MultiIndex columns.
- The CodeRabbit follow-up exposed a pandas 2.2.3 lookup failure when a NumPy datetime scalar compared equal to a fitted pandas timestamp but had a different hash. Temporal labels are normalized before exact lookup. Group validation and transform passed with both NumPy and pandas representations of datetime and timedelta labels on the minimum dependency environment.
- [PR #86](https://github.com/ThomasBury/arfs/pull/86) merged at `dd29d24319856e3ab1343f7f617b04935c832ec3`. Its tree matches the PR head `ce99aece085bc14df066538eedb89db0e1c07cc8`. The installed-wheel matrix, Ruff and benchmark smoke workflows succeeded on the PR head and the merge commit. Local closeout branch `feat/m02-closeout` starts at the merge commit.
- The maintainer accepted the inconclusive Leshy C6 result and approved running the remaining registered benchmarks. The GrootCV pass and the Leshy tree-budget mismatch remain the recorded C6 results. The resumed decision run uses the original `b5500ee` wheel and harness, seeds 100–119, and all 200 completed rows. The runner's complete protocol matched the committed checkpoint before launch. The working checkpoint and log are under `.venv/arfs-m02/decision-resume-b5500ee/`.
- The maintainer approved the merged acceptance-recorder correction at `bff5d1585e98b39a26f47240d6b2e1297ae0fd77` as an amendment to the frozen M02 suite. The correction identifies input rows by target value, so matrices with a shadow permutation shared across columns are checked. `git diff --exit-code bff5d15 -- tests/test_m02_acceptance.py` returned 0, as did the equivalent comparisons for the two M01 freezes.
- The maintainer approved a documentation-only fix for the four pre-existing Sphinx substitution errors. The affected absolute-value expressions are now literal text in the association and MRMR docstrings. `uv build --offline --no-build-isolation` with cached build tools produced an sdist and a wheel after isolated offline resolution could not find `wheel`. The dependency check and `python -I -m sphinx -W --keep-going -b html` using the rebuilt wheel and locked docs dependencies passed. The build logs are under `.venv/arfs-m02/docs-fix.pT40AP/`.
- Closeout verification of the merged implementation: all 20 packaged source and resource files in the installed Python 3.12.7 wheel match `ce99aec` byte for byte. The wheel SHA-256 is `64c8510e53700a5af07f120d967d34e328c9d0ada6191c2cac4a4a06f8bcfdde`. From a separate test directory, `python -I -m pytest tests -q --tb=short -p no:cacheprovider` returned 0 with 2,625 passed and two skips. The offline lock check, installed-wheel dependency check and pinned Ruff lint passed.
- Claude `xhigh` reviewed `23bdc34` against `63be2b1` in plan mode, exit 0. The output is stored in `.venv/arfs-m02/review-23bdc34-closeout.md`. The reviewer independently checked the 62 feature-mode diagnostics and reported 330 passing tests, two skips and six deselections in a focused run.
  - **Confirmed, open.** The committed decision results contain the 200-row C6 checkpoint. The remaining registered fits are running. R1 and R2 documentation and sign-off depend on the complete report.
  - **Confirmed, approved deviation.** The maintainer approved the existing GrootCV spy amendment at `b5e23ec`. It checks categorical positions at the training call and checks the corresponding original feature names in the trained model.
  - **Confirmed, approved deviation.** The maintainer approved the categorical-position correction even though refitting can change results relative to M01. On the isolated wheels with LightGBM 4.6.0 and seed 1, the integer labels `(0, 3, 1, 5, 6)` selected two features on M01 and all five on 8.1.0. Renaming those columns to strings selected all five on both wheels. The changelog documents the affected refits.
  - **Confirmed, corrected.** Decision output records the hash of the evaluator used to generate it separately from the original evaluator in the registered run metadata. The `bff5d15` evaluator correction enforces the registered R2 rule for unmatched stress cohorts without changing how any fit is produced.
  - **Confirmed, corrected.** Both selectors accept pandas indexes and one-dimensional arrays as group member sequences. The regression checks fitted column order and rejection of empty, scalar and two-dimensional inputs.
- The two new review regressions failed on the original code and passed with the rebuilt 8.1.0 wheel and updated report. The focused installed-wheel run passed all 232 selector, frozen acceptance and benchmark tests. Three minimum-dependency checks passed on Python 3.11.10 and pandas 2.2.3. On Python 3.12.7 the rebuilt wheel matched all 62 M01 diagnostics. The strict Sphinx build with the rebuilt wheel and pinned Ruff lint passed. The full and smoke benchmark summaries regenerated byte for byte with the updated report. The wheel SHA-256 is `3fd01f39342e6ca6ac275517c8788c2027f4935ba364467661bd15515592233b`. Logs are under `.venv/arfs-m02/review-fixes.7GolpF/`.
- Claude `xhigh` reviewed `208e43e` against `63be2b1` in plan mode, exit 0. The output is stored in `.venv/arfs-m02/review-208e43e-closeout.md`. The reviewer confirmed the priority and pairing logic, the 62 M01 diagnostic comparisons and 218 targeted test passes.
  - **Confirmed, open.** The registered decision evidence must be committed before sign-off. The resumed checkpoint contains each of the 1,620 registered 96-tree rows exactly once, all successful. The 192-tree panel is running.
  - **Confirmed, disclosure approved.** The maintainer chose to keep the registered GrootCV rule and explain its single-shadow reference when a group is the only one of its width. The committed C6 results confirm the eight-column noise block in 16 of 40 GrootCV fits and one of 40 Leshy fits. The statistical specification and API documentation describe this limitation alongside the singleton-recall metric. The GrootCV unequal-width warning now explains why an unrelated group can beat a single shadow by chance. The strict Sphinx build with the initial documentation wheel passed. The log is under `.venv/arfs-m02/unique-width-docs.74wYZU/`.
- The warning regression failed on the previous wheel and passed on the rebuilt wheel with 21 other targeted checks, including the frozen exploratory-warning cases. The wheel SHA-256 is `e2f0a8428b18d0c32ca216c458bdaac81cfae793acea5616f6ce490d0361a7cf`. The dependency and pinned Ruff lint checks passed. The logs are under `.venv/arfs-m02/unique-width-warning.xsUpp3/`.
- The rebuilt wheel's 20 installed package files match `7366e55` byte for byte. The full isolated Python 3.12.7 suite for that commit, `python -I -m pytest tests -q --tb=short -p no:cacheprovider`, returned 0 with 2,627 passed and two skips. The full test log is in the same verification directory.
- The decision driver exited on a 180-second worker timeout during the 192-tree panel. It had saved 2,682 successful rows. The original command resumed from that checkpoint without changes to the protocol, inputs or worker timeout and continued beyond the stopping point. The first attempt's traceback is recorded in `.venv/arfs-m02/decision-resume-b5500ee/run-first-timeout.log`.
- The resumed decision driver returned 0. The final [decision results](benchmarks/results/m02-b5500ee/decision/results.json) contain all 4,720 registered rows, all successful and unique, with the original 200-row C6 checkpoint unchanged. This comprises 1,620 fits for each budget panel, 920 defaults, 400 group or individual SHAP fits and 160 grouped-permutation fits. The protocol is identical to the checkpoint. The raw results SHA-256 is `2fa1b26051724888503051e96f7bbc8a59d9de4ca9ec9904cf4d10304b1928c0`. The [decision report](benchmarks/results/m02-b5500ee/decision/summary.md) and [machine-readable decisions](benchmarks/results/m02-b5500ee/decision/decisions.json) regenerate byte for byte. The verification log is under `.venv/arfs-m02/decision-resume-b5500ee/`.
- R1 is inconclusive. GrootCV won the default-settings panel, and 18 cohorts in the 96-tree panel and 11 in the 192-tree panel failed the registered budget matching. GrootCV remains the recommendation for ordinary feature mode. R2 retains BoostAGroota. GrootCV met the C6 singleton recall margin with an interval of `[0, 0]`. Leshy remains inconclusive, as accepted by the maintainer. The report distinguishes that statistical outcome from an approval status. The method chooser and changelog cite the decision report.
- The final report, benchmark harness and documentation workflow checks passed all 66 selected tests on the installed wheel. The strict Sphinx build passed again with the updated method chooser. The recorded versions of both M01 acceptance files and both approved M02 test amendments have empty diffs.
- The combined Claude `xhigh` review of `8daac1e...2905ead` exited 0. The report is stored in `.venv/arfs-m02/review-2905ead-combined.md`. The reviewer independently reproduced the decision output from all 4,720 recorded rows. The archived full installed-wheel suite on `2905ead` returned 0 with 2,627 passed and two skips. The committed decision outputs regenerated byte for byte.
  - **Confirmed, fixed.** `make_fs_summary` treated a column reorder as a rename when consecutive steps had the same number of names. The regression reproduces a default-output GrootCV selection followed by `MissingValueThreshold` dropping `a`. The old summary reported `z` as dropped. The corrected summary retains the fitted names by identity when they are a permutation.
  - **Confirmed, fixed with maintainer approval.** MRMR in configured pandas mode labeled rank-ordered values with input-order names. The focused probe moved 51 missing values from `a` to `m` on the merged M01 and M02 wheels. The maintainer approved the focused exception to the M02 scope. Configured pandas and Polars output now arrange values by the fitted names the output adapter uses. Default transforms retain rank order.
  - **Confirmed, fixed.** The changelog and method chooser disclose that in 20 default rare-signal regression fits, GrootCV recovered the signal zero times and Leshy recovered it 20 times. This does not change the result of the registered decision rule.
  - **Confirmed, fixed.** The legacy Gower changelog entry links to the reachable source commit and identifies the recorded reference branch as local.
  - **Confirmed, fixed.** The classification and regression tutorials link to version-independent installation instructions. Their saved outputs still identify the version that produced them.
- The pipeline-summary and tutorial-link regressions failed before the corrections. The rebuilt wheel passed all 138 focused tests, including the unchanged M01 acceptance suite and pipeline contract suite. The strict Sphinx build with the corrected tutorials passed. The wheel SHA-256 is `757c7f9a2aaa15c0832c2861d488f3e33bb9412e01ee93ea449abec491c2c572`. The logs are under `.venv/arfs-m02/integration-review.3OobZ4/`.
- All 20 installed package files in that wheel match `7140027` byte for byte. The full isolated Python 3.12.7 suite on that commit returned 0 with 2,630 passed and two skips. The full log is under `.venv/arfs-m02/combined-7140027.CU7eCN/`. The offline lock check, pinned Ruff lint and frozen-test diffs passed. The previously validated benchmark artifacts are unchanged.
- The MRMR regression first failed against the prior wheel because the values under `a` were wrong. On the rebuilt wheel, all 225 focused MRMR, pipeline, M01 acceptance and documentation tests and the strict Sphinx build passed. The regression also passed with the Python 3.11 minimum dependencies. A separate Polars 2.2.0 probe checked names and values through `fit_transform` and through `transform` with reordered input columns. The wheel SHA-256 is `3545b37e36610a4f3e34a42c3973131ce8eea220eb91339253a24b0a0497a08e`. Logs are under `.venv/arfs-m02/mrmr-output.Z61tHT/`. The benchmark files and frozen tests are unchanged.
- All 20 installed package files match `15c6234` byte for byte. The full isolated Python 3.12.7 suite on that commit returned 0 with 2,631 passed and two skips. The full test log is under `.venv/arfs-m02/combined-15c6234.1x8JfL/`. Ruff 0.17.0, the offline lock check and the recorded frozen-test comparisons passed.
- The combined Claude `xhigh` re-review of `8daac1e...15c6234` exited 0 with no blocking or major findings. The report is stored in `.venv/arfs-m02/review-15c6234-combined.md`. It verified the locked and frozen-test state and regenerated the results of the 4,720 registered decision fits.
  - **Confirmed, deferred.** With integer column labels, a default rank-ordered selector followed by a step that lacks `feature_names_in_` can make `make_fs_summary` report the wrong dropped feature. The host reproduced `VarianceThreshold` dropping column `1` while the summary marked column `2` as dropped. The actual transformed values and selection are correct. Repairing this separate summary path is outside the configured MRMR output correction.
  - **Confirmed duplication, legacy script retained.** `benchmarks/selection.py` is the current registered harness. `tests/selection_screen.py` and its test still support reproducing the historical R33 review evidence. The plan describes the new harness as superseding the old one and does not specify removal of the earlier evidence workflow.
- [PR #87](https://github.com/ThomasBury/arfs/pull/87) merged into `main` at `8ff7d58aab22d3e3cf002444ba808d025b0f21c7` on 2026-12-19. Its head `6f4b5938f1cb5cec3a06a38f0d0e0ea693531173` passed all 16 GitHub Actions jobs, and Codex reported no major issues on `d25ff29` or `6f4b593`. The PR added three commits after the last recorded review. In `d1bec3b` and `6f4b593`, `make_fs_summary` keeps generated feature aliases, including after the output configuration used for fitting has exited. `d25ff29` clarifies the benchmark limits and release history.
- Disposition of the deferred integer-label summary finding:
  - **Confirmed, fixed after merge.** The cause is in MRMR, not in the summary. MRMR's default output used rank order while `get_feature_names_out()` used input order, so a later step without `feature_names_in_` received names that did not describe its columns. On `fix/mrmr-names-and-m02-closeout`, MRMR's names and `inverse_transform` follow rank order and the separate configured-output branch is removed. `make_fs_summary` is unchanged. The summary and `inverse_transform` regressions in `tests/test_mrmr_ranking.py` failed against `8ff7d58` and pass with the fix. The configured-output regression now expects rank order with each value under its own name.
  - **Confirmed, deferred to M03.** GrootCV has the same defect in feature mode: its default output follows the historical sorted-label order while its names follow input order. With integer columns `[3, 1, 2, 0]`, `VarianceThreshold` dropped column `3` and the summary reported column `0`. Aligning GrootCV's output with its names changes the contract asserted by `_check_support` in the frozen `tests/test_m02_acceptance.py`, so it requires an approved amendment.
- Sign-off conditions. S1 and S3 are met. S2 is partially met: every registered fit completed, but all 32 unmatched cohorts were Leshy fits that stopped once every unit was decided, below the tree-count match. R1's matched panels, R2 and Leshy's C6 check are inconclusive. The maintainer accepted these results. M04 carries the equal-compute comparison.
- Checks on `297b8c2`: the installed Python 3.12 wheel, SHA-256 `6faecd30b715f426b959f0398411b39600036075a04ebfebf4a40921c2612227`, passed `uv pip check` and `python -I -m pytest tests -q --tb=short -p no:cacheprovider` → 0, with 2,635 passed and two skips. In the editable development environment, 2,629 tests passed; the eight fresh-process cases in `tests/test_gbm_persistence.py` failed there only because they require `arfs` to load from an installed wheel. `uvx --from ruff==0.17.0 ruff check --no-cache .` → 0, `uv lock --check --offline` → 0, and `python -m sphinx -W --keep-going -b html` in an isolated locked docs environment → 0. The frozen M01 and M02 acceptance files are unchanged.
- Next action: merge the fix branch and publish 8.1.1, then validate M03 and M04 with `quality-first-implementation plan`.

## M03 — GrootCV output order, signals on few rows and group references

- Status: merged and released in 9.0.0 on 2026-12-28 (PR #96, tag on `b763b9d`,
  GitHub and PyPI). M03-A merged in PR #89 (merge commit
  `04063ab`, 2026-12-20), its three deferred items in PR #90, M03-B in PR #91
  and M03-C in PR #92 (merge commit `fe8f9c2`, 2026-12-23). The maintainer approved the revised M03 on 2026-12-20,
  with decisions 1 to 4, the three PR units and the five-shadow rule for every width,
  width one included.
- Risk: high
- Depends on: ARFS 8.1.1 published. Met on GitHub: PR #88 merged at
  `5c7c3e110eb188d98b1564d21dbd1f2e44c56e8d` on 2026-12-20, with CI (Ruff,
  installed wheel, benchmark smoke) passing on that commit. Annotated tag `8.1.1`
  points to it. The [GitHub release](https://github.com/ThomasBury/arfs/releases/tag/8.1.1)
  carries the wheel (SHA-256 `f2f4ab7246740b9109340789652739fa9cbdf2f30e9602971a1f3c9d505eda2a`),
  the sdist (`ee14a00fe6d58dac8111b2932b37155464ddd561706b83e403d5bb49c5a521f9`)
  and `SHA256SUMS`, built from a clean export of the merge commit; the downloaded
  assets pass `sha256sum -c`. The PyPI upload waits for the maintainer's credentials.
- PR units: M03-A (output order), M03-B (learner ablation and decision), M03-C
  (group references, after the B decision).
- Host model and effort: Claude Opus 5.5, high. Plan challenger: Codex CLI 0.178.0,
  `codex exec -s read-only -c model_reasoning_effort=xhigh`, output kept outside
  the repository.
- Plan challenge on 2026-12-20 against `5c7c3e1`. Verdict: not ready to approve.
  Twelve points, each checked against the repository:
  1. S2 asks every milestone for an outside-tool, equal-compute comparison.
     Accepted: decision 4 defers it to M04 and M03 reports compute.
  2. C conflicts with frozen M02 checks that assume one GrootCV shadow per group
     (`tests/test_m02_acceptance.py` copy count at 674–675, `_check_single_draw`
     at 286–292, normalization at 700–711). Confirmed by reading them. Accepted:
     decision 3 names the amendments.
  3. The C gates were undefined for group-null (no true groups) and could pass
     while the block selection stayed flat. Confirmed in `benchmarks/designs.py`
     and the M02 rows (16 block and 23 singleton false selections). Accepted.
  4. The ablation ran from the candidate wheel and the reference was unpinned.
     Accepted: B1 runs from the 8.1.1 wheel before any selector edit.
  5. The pairing, family membership and incomplete-row rules were unstated.
     Accepted.
  6. Leaf and bin settings were changed together, and B5 overstated the limit.
     Confirmed with LightGBM 4.6.0: weight 100 on 10 of 1,000 rows gave a 10-row
     leaf under `min_data_in_leaf=20`. Accepted: separate arms and a scoped claim.
  7. "`lgbm_params` overrides every default" contradicts GrootCV forcing
     `verbosity` and `num_threads`. Confirmed in `_set_lgb_parameters`. Accepted:
     the promise covers newly defaulted parameters and their aliases.
  8. The group benchmark bypassed the shipped learner defaults. Accepted: a
     second panel with shipping defaults.
  9. Decision 3 and C1 disagreed on singletons, and "unchanged" widths still
     change through normalization. Accepted with one change. Codex proposed
     keeping one shadow per singleton. The M02 rows show 23 of GrootCV's 39
     false groups on group-singletons are noise singletons (8 when scored one
     feature at a time, 0 for Leshy, which doubles width one), so the revision
     applies the five-shadow rule to width one as well. The frozen C4 test uses
     eight columns and is unaffected. The maintainer chose this rule over the
     one-shadow alternative.
  10. LassoFeatureSelection has no `inverse_transform`, the empty-selection
      inverse raises in scikit-learn 1.10.0, and `tests/test_grootcv_output.py`
      asserts the historical order. Confirmed. Accepted.
  11. Persisted pipelines need a migration. Accepted: A5 Upgrading entry.
  12. Editing `benchmarks/report.py` changes a regenerated M02 report through
      its embedded hashes. Accepted: regenerate M02 in scratch with the 8.1.1
      renderer.
- M03-A base: `5c7c3e110eb188d98b1564d21dbd1f2e44c56e8d` (tag `8.1.1`). Branch:
  `fix/m03a-grootcv-output-order`.
- M03-A acceptance tests: frozen at `583b361425daee720bf71eecfb7382ec3f2900c3`,
  `tests/test_m03_acceptance.py` and the approved decision-1 amendment to
  `_check_support` in `tests/test_m02_acceptance.py`. Codex CLI 0.178.0
  (`-s workspace-write`, xhigh) wrote them from `PLAN.md` and the public
  interface in a fresh session. On the 8.1.1 code both files gave 17 failed and
  233 passed, every failure from GrootCV's default output order. Polars cases
  are collected only when Polars is installed.
- M03-A implementation: `c9e11e3` (GrootCV `transform` selects by
  `get_feature_names_out()`, CHANGELOG "Unreleased" Upgrading entry) and
  `9852776` (group mode selects through the exact `selected_features_` again).
  Only GrootCV needed a fix: an audit of the other nine contract selectors found
  their output already in name order. Two existing tests changed with the
  approved decision. `tests/test_grootcv_output.py` expects input order.
  `tests/test_dependency_apis.py` used GrootCV as the step that reorders
  columns; it now uses MRMR, which still returns rank order, with the same
  assertions.
- M03-A checks:
  - `uvx --from ruff==0.17.0 ruff check --no-cache .` → 0. `ruff format --check`
    on the changed files → 0. Repository-wide, 23 files have formatting drift
    that predates M03 (CI runs `ruff check` only).
  - `uv lock --check --offline` → 0.
  - `git diff 583b361 -- tests/test_m03_acceptance.py tests/test_m02_acceptance.py`
    → empty. `git diff 8.1.1 -- tests/test_m01_acceptance.py tests/test_pipeline_contract.py`
    → empty.
  - Installed-wheel suite on `c9e11e3` (Python 3.12, locked benchmark and test
    groups, wheel SHA-256 `e5caa904604dadc81b6cadfd67488b12fc4577c589fb1dbfd4727d39c3b7e8c1`)
    → 0: 2,740 passed, 2 skipped.
  - Installed-wheel suite on `9852776`, same setup (wheel SHA-256
    `5920071e7f7dec35c3dd3e376774712f2bb8f749aa4befc13dc5d3d2b820b029`), `uv pip check`
    → 0, pytest → 0: 2,741 passed, 2 skipped.
  - `tests/test_m03_acceptance.py` from the `c9e11e3` wheel with Polars 2.2.0
    added in a scratch environment → 0: 123 passed, including the 20 Polars
    cases.
  - `uv run --isolated --locked --group docs python -m sphinx -W --keep-going -b html docs`
    → 0.
- M03-A review round 1, Codex xhigh read-only on `c9e11e3`:
  1. Major, confirmed regression, fixed in `9852776`: with a nullable `Int64`
     column index holding a missing label, `feature_names_in_` converts to
     float64 and `2**53 + 1` equals `2**53`, so group-mode `transform` returned
     one column twice. Group mode selects through `selected_features_` again,
     as 8.1.1 did; fits pickled under 8.1.1 need that path too. The new
     regression in `tests/test_grootcv_output.py` failed on `c9e11e3` with the
     second column's values under the first label.
  2. Major, deferred: `inverse_transform` raises "Input contains NaN" when a
     retained column has a missing value. It predates M03: the 8.1.1 code and
     scikit-learn's own `VarianceThreshold` raise the same error from
     `SelectorMixin.inverse_transform`. Changing it means overriding inherited
     validation for every selector, beyond the output-order fix.
  3. Minor, deferred: CI never runs the 20 Polars cases, because the locked test
     group has no Polars. Verified by hand above. Adding Polars to the test group
     changes dependencies and the minimum-version job, a maintainer decision.
- M03-A review round 2, Codex xhigh read-only on `9852776`. The first attempt
  was stopped by Claude Code under host memory pressure and rerun in a fresh
  session.
  1. Major, deferred: the same float64 conversion makes group-mode
     `get_feature_names_out()` report `2**53` twice, configured pandas output
     repeat that name, and, when the confirmed group contains the missing label,
     the support mark the wrong column and `transform` raise `KeyError`. The
     8.1.1 code gives identical output in both scenarios. The root cause,
     `X.columns.to_numpy()` for fitted names and `isin` for group support, is
     shared by every selector that stores names this way. The fix (exact object
     labels and support from fitted positions) changes `feature_names_in_`
     dtypes and belongs in its own change.
  2. and 3. Repeat round-1 findings 2 and 3, deferred as above.
  Two corrective cycles ran. The second found no regression from M03-A, so the
  remaining items go to the maintainer as scope decisions.
- Residual risks: the deferred items above. Consumers that rely on the
  historical GrootCV output order, including persisted pipelines, must follow
  the Upgrading entry. The version is chosen when M03 is released.
- Version: unchanged at 8.1.1. Under the Releases section of `PLAN.md`, M03 is
  released after its last PR unit merges, and its version is chosen then.
- M03-A review on GitHub: Codex reported no major issues on `9a19e75`, and
  CodeRabbit reported no actionable comments. CI passed on every job.
- M03-A follow-up: on 2026-12-20 the maintainer decided to fix the three
  deferred items before M03-B, on `fix/exact-labels-nan-inverse-polars-ci` from
  `04063ab`.
  - Nullable integer labels. With a missing label, a nullable integer index
    turns its labels into floats, so 2**53 + 1 became 2**53: 7 of the 10
    contract selectors raised in fit or transform, and Leshy, BoostAGroota and
    MissingValueThreshold reported merged names. Missing labels stay supported,
    as the M02 tests promise. Selectors now read such an index as object
    labels at fit (`exact_column_labels`), CollinearityThreshold computes by
    position, and CollinearityThreshold, MRMR and VariableImportance build
    their support with index lookups, which match a missing label. Without a
    missing label, VariableImportance, `OrdinalEncoderPandas`,
    `TreeDiscretizer` and `TreeGrouper` rejected their own fitted columns at
    transform. They now store exact labels at fit and compare labels as
    objects, so they also reject reordered columns whose labels share a float.
    GrootCV's group-mode transform keeps selecting by `selected_features_`,
    as in 8.1.1, so models fitted before this change still select exact
    columns.
  - Threshold selectors and VariableImportance now select from the caller's
    frame by index lookup. With a `None` or `pd.NA` label among string labels,
    every selector now works under pandas 2 (CollinearityThreshold, MRMR and
    VariableImportance raised on `pd.NA`), and under pandas 3
    CardinalityThreshold, CollinearityThreshold, UniqueValuesThreshold and
    VariableImportance now work.
  - Deferred: under pandas 3, GrootCV, LassoFeatureSelection, MRMR and
    MissingValueThreshold still raise on such a label, as on `04063ab`.
    pandas 3 infers a string dtype for a list of strings and a missing label,
    which turns the missing label into NaN, and these selectors look columns
    up by list. Eight strict xfails in `tests/test_selector_labels.py`, active
    only under that inference, record the cases. The first push marked them
    unconditionally, and CI's pandas 2.2.3 minimum job failed on the eight
    unexpected passes.
  - `inverse_transform` keeps missing and infinite values in the nine selectors
    that have one. LassoFeatureSelection has none.
  - Polars 2.2.0 is in the locked test group, locked with CI's uv 0.12.15, and
    in the Python 3.15 snapshot. Five runtime jobs run the Polars cases. The
    minimum job pins declared runtime minima only and still skips them.
  - Checks: `tests/test_selector_labels.py` has 74 cases. On `04063ab` with
    the locked pandas 3, 42 failed, 24 passed and the 8 strict xfails held:
    22 nullable-label cases (18 with a missing label and VariableImportance's
    4), 7 string-label cases, the 9 inverse cases, the 2 transformer cases,
    the GrootCV group case with a missing label and the CollinearityThreshold
    drop case. With CI's minimum pins (pandas 2.2.3, scikit-learn 1.6.1,
    Python 3.11), 38 failed and 36 passed: the same cases, except that only
    the 3 `pd.NA` string-label cases of CollinearityThreshold, MRMR and
    VariableImportance fail. On the branch, 66 passed and 8 xfailed with
    pandas 3, and 74 passed with the minimum pins. After the review fixes
    the file has 96 cases: 84 passed and 12 xfailed with pandas 3.
    Installed-wheel suite with Polars,
    Python 3.12, wheel `beaec60c…` built from `22f9264`, `uv pip check` OK →
    0: 2,827 passed, 2 skipped (catboost not installed), 8 xfailed. Ruff check
    → 0. Strict Sphinx build → 0. CI's uv 0.12.15 `uv lock --check` → 0. The
    frozen acceptance files and `tests/test_grootcv_output.py` are unchanged.
- Follow-up review, PR #90. First head `499f241`:
  - Codex P2 (comment 4994040437) and CodeRabbit major (comment 4994069569):
    the unconditional strict xfails fail under pandas 2.2.3. Confirmed by CI's
    minimum job, and fixed in `434c293`.
  - CodeRabbit minor (comment 4994069565), and Codex P2 on `9726117`
    (comment 4994077302) with the same finding: `OrdinalEncoderPandas`,
    `TreeDiscretizer` and `TreeGrouper` stored and compared float labels, so
    with a missing label they accepted swapped 2**53 + 1 and 2**53 columns.
    Confirmed with a reproduction, and fixed. The transformer test now covers
    both nullable variants and `TreeGrouper` and rejects the swap; its 3
    missing-label cases failed on `9726117`, and all 6 failed on `04063ab`,
    where the transformers rejected their own columns.
- Second head `4ad928e`: Codex found no major issues. CodeRabbit minor
  (comment 4994151827): explicit `get_feature_names_out(input_features)` used
  `np.array_equal`, which raises `TypeError` on a `pd.NA` label. Confirmed, and
  wider than reported: scikit-learn's `_check_feature_names_in` (every
  selector, and `OrdinalEncoderPandas`), Lasso and the preprocessing helper all
  compared names that way, on `04063ab` too for any `pd.NA` label. A
  `Pipeline` passes each step's names to the next, so it could not report
  names over such columns. Fixed with `arfs.utils.same_labels`, used by
  `_SelectorMixin.get_feature_names_out`, Lasso, `_fitted_feature_names` and a
  new `OrdinalEncoderPandas.get_feature_names_out`. `IntervalToMidpoint` now
  stores exact labels too, and MRMR's rank lookup uses an index lookup instead
  of `list.index`. Given `input_features`, selectors and the encoder return the
  fitted names, so integer labels keep their integer dtype instead of object.
  The label tests now check explicit names, swapped names and a pipeline: 31
  of their cases failed on `4ad928e`. Installed wheel `d696a5a0…` of this
  fix: pandas 3 with Polars, Python 3.12 → 2,834 passed, 2 skipped, 8
  xfailed; CI's minimum pins (Python 3.11, pandas 2.2.3, scikit-learn 1.6.1)
  → 2,838 passed, 2 skipped. Strict Sphinx → 0. Ruff check → 0.
  - Also deferred: under pandas 3, `TreeDiscretizer` fails at fit with a
    `pd.NA` label among string labels, the same list lookup as above.
- CodeRabbit's summary for `4ad928e` adds an architecture finding (minor,
  inferred): a group-mode GrootCV fitted by 8.1.1 or `04063ab` with rounded
  `feature_names_in_` would, after this PR removed the group-mode transform
  branch from `9852776`, select columns by the rounded names, and could return
  one column twice. Confirmed with a test that stores the rounded names an
  older fit held: it failed on `3b7f451` with a `KeyError`. Fixed by restoring
  the branch; new fits agree on both paths. CodeRabbit marked `3b7f451` as
  skipping after its hourly review allowance ran out; Codex found no major
  issues on it, and CI passed.
- Head `37b0a31`: Codex found no major issues; CI passed (2,835 passed, 2
  skipped, 8 xfailed on 3.12; 2,839 passed, 2 skipped on the minimum pins).
  CodeRabbit minor (comment 4994309692): `same_labels` relied on
  `Index.equals`, which matches `None` with `NaN`, so swapped `None` and `NaN`
  names passed the explicit name checks and the transformers' column checks.
  Confirmed in every selector and transformer with pandas 3.1.2 and 2.2.3. On
  `04063ab`, transformers accepted that swapped frame, and selectors rejected
  even their own names with a `NaN` label. Fixed: `same_labels` also requires
  `None` at the same positions. New tests cover selector names and transformer
  checks with `None` and `NaN` labels: 10 cases failed on `37b0a31`.
  - Deferred, as on `04063ab`: BoostAGroota, GrootCV, MRMR and
    MissingValueThreshold fail to fit a frame holding both `None` and `NaN`
    labels (strict xfails). `Index.get_indexer` takes the same `equals`
    shortcut for a full permutation of the labels, so pandas selection with
    both labels present inherits that limit.
  - Checks: the 28 test files that touch feature names or the transformers,
    from wheel `68ad2f23…` with CI's minimum pins → 1,610 passed, 2 skipped, 4
    xfailed. With pandas 3 in the editable environment → 1,612 passed, 12
    xfailed, and the 8 fresh-process persistence cases failed because they
    require an installed package; from the same wheel with pandas 3, those
    and the label tests → 121 passed, 12 xfailed. Ruff check → 0.
- Follow-up merged in PR #90 (merge commit `8c183b7`).
- M03-B base: `8c183b7be565e1cb4bae3b898c141b01ee8d3cc4` on `main`. Branch:
  `feat/m03-b-few-row-signals`. Host: Claude Opus 5.5 (Claude Code), high
  effort as the tier requires; reviewer: Codex CLI 0.178.0 at xhigh.
- M03-B preflight: both API keys unset; `codex login status` reports a
  ChatGPT sign-in.
- M03-B base checks on `8c183b7`, with the Verification commands: `uv lock
  --check` → 0; Ruff 0.17.0 check → 0; `uv build`, locked export, Python 3.12
  venv, install and `uv pip check` → 0; installed-wheel suite → 0 (2,845
  passed, 2 skipped, 12 xfailed); strict Sphinx → 0. No pre-existing failures.
- M03-B sequencing: the plan puts a maintainer decision (B2) between the
  ablation (B1) and the selector change (B3 to B5), so acceptance tests are
  frozen in two parts. Part one covers B1 only. Part two, for the approved
  configuration or the documentation-only outcome, is frozen after B2 and
  before any selector edit.
- M03-B part-one acceptance tests: frozen at
  `ef088bf1100b4a8a3ec413218a483fe4fead87dd`,
  `tests/test_m03b_ablation_acceptance.py`. Codex CLI 0.178.0 (`-s
  workspace-write`, high) wrote them from `PLAN.md` and the public benchmark
  interface in a fresh session. On the base: 2 failed, both because the
  `m03-ablation` profile and its committed results are missing. Interface
  assumptions it chose, listed in its docstring: the arm label lives in
  `panel` (defaults, leaf3, leaf10, leaf3_bin1, leaf10_bin1), each row records
  its `lgbm_params`, and `summary.md` has one table row per arm under `Panel`
  with the named metric columns.
- M03-B B1 harness and registration: `23a0fa9e91cd504cea0253b6e1df1aa37be1c1d3`
  (`benchmarks/selection.py --profile m03-ablation`, its report in
  `benchmarks/report.py`, the registration in `benchmarks/DECISIONS.md`, and
  `tests/test_m03_benchmark.py`). Harness tests: `tests/test_m03_benchmark.py`,
  `tests/test_benchmark_harness.py` and `tests/test_m02_benchmark.py` → 41
  passed. Ruff check → 0.
- M03-B B1 run: the released 8.1.1 wheel from the GitHub release, checked with
  `sha256sum -c SHA256SUMS`, installed with the locked benchmark and test
  requirements into a separate Python 3.12 environment (`uv pip check` → 0).
  Command: `python -I benchmarks/selection.py --profile m03-ablation --output
  benchmarks/results/m03-23a0fa9/ablation` from HEAD `23a0fa9`.
  Claude Code stopped the first attempt at 162 of 2,300 fits because the
  machine ran low on memory (workers peak near 270 MiB each); the harness
  resumed from its checkpoint with an identical protocol and completed all
  2,300 fits. Outputs committed under `benchmarks/results/m03-23a0fa9/ablation/`
  (`results.json`, `summary.md` rendered by `benchmarks/report.py`, `workers.log`).
- M03-B B1 outcome (descriptive, no gate): `min_data_in_bin=1` changes almost
  nothing beside either leaf size. Rare regression recall rises from 0 to 1 in
  every non-default arm; rare classification recall rises to 0.2 with leaf 3
  and 0.15 with leaf 10. Across the 23 pairs, leaf 3 changes recall by +0.057
  [0.05, 0.067], false features by −0.057 [−0.15, 0.041] and normalized loss by
  −0.064. Within the R2 families on these development seeds, the false-feature
  upper bound exceeds the B3 margin of 0.25 once per leaf size: clustered for
  leaf 3 (0.325) and weighted for leaf 10 (0.3).
- B2 decision (maintainer, 2026-12-22): keep the current default. B3 does not
  run; B4 and B5 apply, and GrootCV's learner defaults stay as in 8.1.1.
- M03-B part-two acceptance tests: frozen in
  `tests/test_m03b_default_acceptance.py` (SHA in the commit that adds it).
  Codex CLI 0.178.0 (`-s workspace-write`, high) wrote them in a fresh session
  from `PLAN.md`, the B2 decision and the public interface. On `512cc62`: 7
  passed (default learner parameters and `lgbm_params` pass-through by key and
  alias) and 3 failed, each on the missing B4 or B5 text.
- M03-B B4 and B5: `11ad2732120ccc14df9193c38bd4f49c0905be8b`. The GrootCV
  `lgbm_params` docstring, the method chooser in `docs/index.rst` and a new
  "Signals on few rows" subsection of `docs/statistical_spec.rst` state the
  minimum-leaf limit, the effect of weights and the `lgbm_params` override,
  citing the ablation summary at the results commit `512cc62`; CHANGELOG
  "Release details" entry. No package behaviour changed. Checked claim: the
  rare regression design has 14.4 active rows per default training fold on
  seeds 0–19 (range 10–18).
- M03-B verification on `11ad273`, with the Verification commands: `uv lock
  --check` → 0; Ruff 0.17.0 check → 0; build, export, venv, install, `uv pip
  check` → 0; installed-wheel suite → 0 (2,861 passed, 2 skipped, 12 xfailed:
  the base plus 16 new tests); strict Sphinx → 0. A first attempt failed at
  install with a disk quota error on the RAM-backed `/tmp`; it was rerun after
  removing old scratch environments. Both frozen M03-B test files are
  unchanged since their freezing commits. `git diff 8c183b7` leaves the M01,
  M02 and M03-A acceptance files unchanged and adds no skip, xfail, `noqa` or
  `type: ignore`. `benchmarks/results/m02-b5500ee/` is unchanged since 8.1.1,
  and the 8.1.1 renderer and evaluator regenerate its `summary.md` and
  `decisions.json` byte for byte.
- M03-B review round 1: reviewed SHA `11ad273`; Codex CLI 0.179.0 (it
  updated itself from 0.178.0 during the session), `-s read-only`, xhigh,
  given only the reviewer brief, `PLAN.md`, M03-B and base `8c183b7`. Two
  earlier attempts never started: run from the Bash tool, `codex exec` waited
  on an open stdin, and the second was stopped for low memory. The completed
  run closed stdin with `< /dev/null`, a departure from the skill's command
  form. Output kept outside the repository. Five findings:
  1. Blocking, confirmed: `tests/test_m03b_ablation_acceptance.py` calls
     `git ls-files`, and the installed-wheel CI workflow runs the tests from a
     copy without Git metadata, so the test exits 128 there. Fixing it
     required maintainer approval to amend the frozen test. See the follow-up
     below.
  2. Major, confirmed: the B5 statement held only for squared error.
     LightGBM 4.6.0 estimates leaf rows from Hessian sums; with
     `min_data_in_leaf=20` and uniform weights, a probe on 510 rows formed
     smallest leaves of 20 rows (regression), 8 (Poisson) and 2 (binary).
     Fixed in `820b0e7`: the spec scopes the limit to uniform weights and
     squared error and states the Hessian estimate. The frozen test still
     passes; it was not changed.
  3. Major, confirmed: the ablation report built pairs from the observed
     rows, so a cohort missing from every arm vanished from the intervals,
     and one missing from a single arm raised `KeyError`. Fixed in `820b0e7`:
     the report uses the 23 registered pairs and prints NA for an incomplete
     arm or cell, and lists the incomplete cohorts. The two new
     missing-cohort tests fail on the `11ad273` renderer. The committed B1
     `summary.md` regenerates byte for byte. The run's recorded `report.py`
     hash is the pre-fix renderer's.
  4. Minor, confirmed: the worker test passed with early stopping stripped.
     Fixed in `820b0e7`: it asserts that every LightGBM fit receives the
     early-stopping callback; a 5-round fit with the callback stripped fails
     the assertion.
  5. Minor, confirmed: `workers.log` is ignored by `*.log` and was not
     committed, though the registration requires it. Fixed in `820b0e7` by
     force-adding it, leaving the hashed registration unchanged.
- M03-B follow-up, approved by the maintainer: the B1 acceptance test reads
  the copied benchmark artifacts directly and still validates the protocol,
  fit rows and byte-for-byte report regeneration. The statistical spec now
  explains that a leaf can capture part of a rare signal by including both
  affected and unaffected rows. The 19 M03-B tests passed in the checkout
  and from a newly built wheel in a copy without Git metadata using the
  existing dependencies. Ruff 0.17.0 and strict Sphinx passed locally.

- M03-B merged in PR #91 (merge commit `cd6b6c6`).
- M03-C base: `cd6b6c6a62b8fc38cc9f9ec77dd8f50be6aed65a` on `main`. Branch:
  `feat/m03-c-group-references`. Host: Claude Opus 5.6 (Claude Code), session
  effort auto where the tier calls for high; reviewer: Codex CLI 0.179.0 at
  xhigh. Both API keys unset; `codex login status` reports a ChatGPT sign-in.
- M03-C base checks: `uv lock --check` → 0; Ruff 0.17.0 check → 0;
  installed-wheel suite, split over parallel processes → 0 (2,864 passed, 2
  skipped, 12 xfailed). No pre-existing failures.
- M03-C acceptance tests: frozen at `b4eb679`, `tests/test_m03c_acceptance.py`
  and the three decision-3 amendments to `tests/test_m02_acceptance.py`. Codex
  CLI 0.179.0 (`-s workspace-write`, xhigh) wrote them in a fresh session from
  `PLAN.md` and the public interface, before any selector edit. On the base: 6
  failed, each on the missing shadow groups or warning text, and 150 passed.
  They cover C1, C2 and the C5 warning. The host wrote the C3 harness and gate
  tests (`tests/test_m03c_benchmark.py`).
- M03-C implementation, harness and registration: `e1d387b`. Extra copies come
  after one shadow per group, so group fits whose widths all have five groups
  reproduce 8.1.1. `fab0442` only restores unrelated formatting (same AST).
  `tests/test_grootcv_output.py` changed where it asserted the single-shadow
  warning and the categorical shadow positions.
- M03-C C3 run: harness `e1d387b`, candidate wheel built from it (SHA-256
  `45389e44e447b94a42c7807ba124512a7414477b50670f38300a372664189222`), reference
  the released 8.1.1 wheel, checked with `sha256sum -c SHA256SUMS`. Claude Code
  stopped the run at 572 of 640 fits because the machine was low on memory; it
  resumed from its checkpoint with an identical protocol. A time limit stopped
  the resumed run once more at 635. Other programs loaded the machine during
  the reference arm, so the paired runtimes are only indicative.
- M03-C C3 outcome: all 12 gates met, so C1 is adopted. Noise-block selection
  on group-singletons fell by 0.325 [0.2, 0.45] in the matched panel and 0.45
  [0.275, 0.625] under defaults; false groups fell by 0.475 [0.275, 0.675] and
  0.65 [0.425, 0.875]. Every recall difference is 0. A separate script
  recomputed the gates from the raw rows with the same result. Evidence
  committed at `ecc9dcb` under `benchmarks/results/m03-e1d387b/groups/`.
- M03-C verification on `92eaf86`: `uv lock --check` → 0; Ruff 0.17.0 check →
  0; build, install, `uv pip check` → 0; installed-wheel suite from a copy
  without Git metadata → 0 (2,900 passed, 2 skipped, 12 xfailed); strict
  Sphinx → 0. Frozen files unchanged since their freezing commits; no new skip,
  xfail, `noqa` or `type: ignore`. Twelve feature-mode fits, twelve grouped
  fits with six equal-width pairs and one grouped Leshy fit gave the same
  support and exact evidence as the 8.1.1 wheel. The 8.1.1 renderer and
  evaluator regenerate the M02 decision report byte for byte.
- M03-C reviews: Codex CLI 0.179.0, read-only, xhigh, fresh session each time,
  reviewer brief plus plan path, milestone and base only. An earlier attempt
  never started because Codex waited on open stdin; the runs below add
  `< /dev/null`. Reports are kept outside the repository.
  1. On `5b33c4c`: three major findings, all reproduced. LightGBM parameters
     that list columns break on refit: migration documented; mapping them to
     shadows is new behavior outside the plan and deferred. The host also found
     that an old `interaction_constraints` silently leaves added shadows
     unused; documented. A gate could pass on one task, and the report took any
     reference wheel: both fixed with tests in `1fad967`.
  2. On `1fad967`: two major, one minor, all confirmed. The report trusted the
     seed list in its input and took a candidate without a wheel digest; the
     shadow column order documented in `1fad967` was wrong. Fixed with tests in
     `03b97d6`.
  3. On `03b97d6`: two major, both reproduced. Added shadow
     names can collide with real labels after LightGBM normalizes trailing
     spaces (`ShadowVar4` beside `ShadowVar4 `); 8.1.1 fails the same way with
     `ShadowVar3` in both modes. A missing or off-target matched `group_null`
     fit did not block `adopt`; the committed run has none. Escalated after two
     corrective cycles; the maintainer then asked for PR delivery with
     `oss-pr`, which requires open findings to be handled. Fixed with tests in
     `48f83d0` (also Leshy and BoostAGroota) and `f395d8d`. No local review
     covers these two commits; the GitHub reviews on the PR do.
- M03-C verification on `03b97d6`: `uv lock --check` → 0; Ruff check → 0;
  strict Sphinx → 0; smoke benchmark and its report → 0. Installed-wheel suite
  → 1: three subprocess tests hit their 60-second timeouts while a review ran
  on the same machine. The three pass when rerun alone; no clean full run
  exists on this commit. On `1fad967` the suite → 0 (2,918 passed, 2 skipped,
  12 xfailed). Frozen files unchanged. The CI matrix has not run.
- M03-C verification on `f395d8d`: `uv lock --check` → 0; Ruff check → 0;
  installed-wheel suite from a copy without Git metadata → 0 (2,938 passed, 2
  skipped, 12 xfailed); strict Sphinx → 0; smoke benchmark and report → 0.
  Frozen files unchanged.
- M03-C version: unchanged at 8.1.1. M03 is released after this unit merges,
  and its version is chosen then.
- M03-C residual risks: recall was at its ceiling in every design, so the
  gates cannot show a loss on weak signals. On group-null, 14 of 40 default
  fits still select a group. Grouped fits take longer.

## M04 — Equal-compute mode decision

- Status: merged in PR #95 (merge commit `7e177df`, 2026-12-27), after the
  label fix in PR #94. Released in 9.0.0 on 2026-12-28 (PR #96). Approved by the maintainer on
  2026-12-24. CI and Codex passed on both final heads; CodeRabbit was rate
  limited there and had reviewed the commits before them.
- Decisions: 1 and 2 approved as proposed. The outside-tool part of S2 moves to
  M05, which has no specification yet.
- Risk: medium
- Depends on: M03 merged
- PR unit: M04
- Base and branch: `4671744` (local plan approval on top of `fe8f9c2`),
  `feat/m04-equal-compute`.
- Host: Claude Code, Opus 5.6. Preflight: API keys unset, Codex CLI 0.179.0 on a
  ChatGPT sign-in. The base passed `uv lock --check`, Ruff 0.17.0 and the
  installed-wheel suite (2,938 passed, 2 skipped, 12 xfailed).
- Frozen acceptance tests: `46c99b8`, `tests/test_m04_acceptance.py`, written by
  Codex at high effort from the plan. On the base, 15 failed for the missing
  behavior and 5 preservation cases passed.
- Registration and harness: `458fedf`, committed before any fit on seeds
  300–319. The pilot ran development seed 0 only.
- Run: `selection.py --profile m04-decision` from the wheel built at `fe8f9c2`
  (SHA-256 `d5672ba83f7e6f11634a2d5c259d3c485330a199208755f8b56fe341809dfddc`),
  four workers. All 4,720 rows are ok and no cohort is unmatched. In the
  matched and group panels, 635 Leshy fits match only because they stopped with
  every unit decided. Evidence is under
  `benchmarks/results/m04-458fedf/decision/`.
- R1, Leshy minus GrootCV. At 96 trees: recall 0.007 [−0.005, 0.021], false
  features −0.324 [−0.411, −0.241], Leshy. At 192 trees: −0.013
  [−0.024, −0.004] and −0.337 [−0.450, −0.224], Leshy. Defaults: 0 [0, 0] and
  0.228 [0.109, 0.352], GrootCV. The panels disagree, so the rule retains
  GrootCV. The serial runtime tiebreaker was not reached.
- R2: BoostAGroota stays, because R1 has no overall winner. No deprecation and
  no package change. C6: both selectors pass with 0 [0, 0].
- A separate script, sharing no code with `decisions.py`, recomputed every
  interval, the matching and the seed coverage from the raw rows with the same
  result.
- Documentation: the method chooser, CHANGELOG, statistical specification and
  benchmark README give the new result. The README needs no change because the
  recommendation did not change. Under defaults with the same LightGBM
  parameters, both selectors recover the rare regression signal in 0 of 20
  fits. M02 had 20 of 20 for Leshy with another learner on other seeds; no
  ablation isolates the cause.
- Verification on `c76a0e3`: `uv lock --check` → 0; Ruff check → 0; build and
  `uv pip check` → 0; installed-wheel suite from a copy without Git metadata →
  0 (2,961 passed, 2 skipped, 12 xfailed); strict Sphinx → 0. The wheel built
  there has the same file contents as the tested one. Frozen files are
  unchanged; no new skip, xfail, `noqa` or `type: ignore`.
- Review on `ed6be60`: Codex CLI 0.179.0, read-only, high, reviewer brief plus
  plan path, milestone and base only. The report is kept outside the repository.
  1. Major, regenerated M02 reports differ in bytes: rejected. The 8.1.1
     renderer regenerates `summary.md` and `decisions.json` byte for byte. The
     current one changes only its own two recorded hashes, as after every
     harness edit since M02, and the frozen test masks only those.
  2. Minor, the 160 grouped-permutation rows lack fitted trees and stop status:
     confirmed. The harness now records both, with a test. The committed rows
     are raw evidence and stay as they are, so the report shows NA. Rerunning
     all 160 fits reproduced their ranks and comparisons exactly, each with 192
     trees. The rerun, from harness `386a8aa` and the registered wheel, is
     committed under `benchmarks/results/m04-458fedf/comparator/`. No decision
     uses these rows.
  3. Minor, the CHANGELOG gave an untested cause for the rare-signal
     difference: confirmed and reworded there, in the method chooser and here.
- Combined M03 and M04 review on `91d48fa`, base `5c7c3e1`: Codex CLI 0.179.0,
  read-only, xhigh. The reviewer also regenerated both M02 decision reports
  byte for byte with the 8.1.1 tools.
  1. Major, `CollinearityThreshold` passes integer positions instead of column
     names to custom association measures since PR #90: confirmed against
     8.1.1. It is a package change outside M04, so it is fixed with a test on
     the separate branch `fix/collinearity-callback-labels`, PR #94. Merge it
     before releasing M03.
  2. Major, the early-stop rule also reached the M03-C gate: confirmed with
     failing tests and fixed in `b1537c6`. No committed M03-C result changes.
  3. Major, the harness accepts another wheel or fewer seeds under the M04
     profile: rejected. The frozen acceptance tests call this profile's metadata
     from any installed wheel and render two-seed reports.
     `tests/test_m04_benchmark.py` pins the wheel, seeds and every cell of the
     committed run.
  4. Minor, the committed report shows NA for the comparator's trees: the
     committed rerun described above supplies them. The raw rows stay as
     recorded.
  5. Minor, 12 strict xfails: they came with new tests in PR #90, cover label
     failures that 8.1.1 also has, and are recorded there as deferred. M04 adds
     none. The maintainer decides whether to accept them as an exception.
- Verification on `b1537c6`: Ruff check → 0; installed-wheel suite → 0 (2,966
  passed, 2 skipped, 12 xfailed). Strict Sphinx → 0 on `91d48fa`; the docs have
  not changed since. The GitHub reviews cover `b1537c6`.
- `main` moved to `967a590` (PR #93, isolation sampling). Merged locally in
  `e40ece6`, keeping both CHANGELOG entries. On that commit: `uv lock --check` →
  0; Ruff check → 0; suite from a wheel built there → 0 (2,968 passed, 3
  skipped, 12 xfailed). The third skip comes with a PR #93 test.
- Strict Sphinx on `0005ab1` → 0. The maintainer asked for delivery with `oss-pr`;
  the label fix has its own PR.
- Version: the milestone PRs stayed at 8.1.1. The maintainer approved a 9.0.0
  release PR for M03 and M04 on 2026-12-27.
- GitHub review of PR #95 on `2c6a2f3`, CI green. Codex P2: a rerun of the M02
  profile would use M04's early-stop rule. Confirmed with a failing test and
  fixed in `386a8aa`. CodeRabbit minor: commit the comparator rerun separately.
  Done.
- Second round on `64f1078`, CI green. Codex: no major issues. CodeRabbit minor:
  the report's early-stop note was wrong for an M02 rerun. Fixed with a test.
- Residual risks: recall is at its ceiling in most designs. Default-panel
  runtimes come from four concurrent workers and are descriptive. S2 stays
  open until M05 compares outside tools.
