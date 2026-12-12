# ARFS plan progress

## M01 — Reproducible pipelines, packaging and baseline benchmark

- Status: in-progress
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
- Review rounds and findings: pending.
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
- The complete local benchmark smoke run used the base wheel and passed all 126 cells in 552.99 seconds. The one-seed adapter run exercised all 207 scenario, task and method combinations on the base, and all nine methods reproduced a same-seed selection. The full 20-seed run is in progress from the detached `8daac1e` checkout, with a snapshot of the benchmark harness. Its checkpoint is `.venv/arfs-m01/baseline-8daac1e/results.json`.
- All 14 frozen C–F tests passed against the final Python 3.13 wheel after adding the removed function names to the upgrade entry. The actual CHANGELOG recipe returned the historical positions for both frame and array queries. Final six-configuration wheel verification is in progress.
- Next action: complete the installed-wheel and benchmark checks, then request the independent review on the committed implementation.
