# ARFS plan progress

## M01 — Reproducible pipelines, packaging and baseline benchmark

- Status: blocked
- Risk: medium
- Depends on: none
- PR unit: M01

- Base SHA and branch: `8daac1eadaf8a50423b77e62e64523221856da99` on `main`.
- Approved plan: `6d1e938ebdb54aaa6957716f5e8c5c312a4c8852` on `feat/m01-reproducible-pipelines`.
- Acceptance tests SHA and paths: pending.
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
- Blocker: automatic approval review rejected the Claude acceptance-test call because the transfer of the plan and public interface details to Anthropic needed explicit authorization. The maintainer has been asked to authorize that transfer and the later read-only review.
- Next action: run Claude acceptance-test design after authorization, then run the tests against the base and commit them independently.
