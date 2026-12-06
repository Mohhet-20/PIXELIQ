# PIXELIQ — Reproducibility

How to reproduce every artifact and report, what is pinned, and how to check that nothing frozen has changed.

## 1. What is pinned

| Item | How |
|---|---|
| Python packages | exact pins in `ml/requirements.txt` and `backend/requirements.txt` (Python 3.11); the Docker image installs `docker/requirements-backend.txt`, whose pins equal the tested ones (`backend/tests/test_deployment.py`) |
| Frontend packages | `frontend/package-lock.json` (`npm ci`) |
| Source photographs | `ml/source_lists/wikimedia_commons_qi.jsonl` (ids, URLs, licences); the sources manifest SHA-256 is recorded in the model metadata |
| Dataset generation | master seed 20261205; per-sample seeds and every operation's parameters in `ml/datasets/manifests/samples.jsonl` |
| Features | schema 1.0.0 with fingerprint `4954989d7cd119f98bcc97225db1578d7b57703289958afe0629d945cbcf1119`; golden vectors in `ml/tests/golden_features.json` |
| Model | training seed 20261205, config SHA-256 in `metadata.json`; the frozen `model.joblib` SHA-256 `275dd294…30bb` is checked at every start-up |
| Test-split use | every evaluation recorded in `ml/reports/test_evaluations.jsonl` (two so far, both disclosed) |

## 2. Reproducing

| Artifact | Command | Needs | Time (this machine) |
|---|---|---|---|
| Dataset, features, model, feature reference | the eight commands below ("Rebuilding the model") | network for the photographs | hours |
| Regional reference and report | `python -m ml.scripts.build_regional_reference` | local dataset | ~1 min |
| Failure gallery | `python backend/scripts/failure_gallery.py` | local dataset | ~1 min |
| Stress test and reliability tables | `python backend/scripts/stress_test.py` | local dataset | ~8 min (6 workers) |
| Sample predictions | `python backend/scripts/analyze_samples.py` | committed samples | seconds |
| Frontend contract and fixtures | `python backend/scripts/export_frontend_contract.py` | committed model | seconds |
| Real-world evaluation | `python backend/scripts/evaluate_real_world.py …` | labelled real images (none yet) | — |
| Model-family experiment (ExtraTrees, Isolation Forest) | `python -m ml.scripts.model_family_experiment` | local dataset (train and validation only) | about 6 min |
| Relative tile-flag experiment | `python backend/scripts/localization_relative_experiment.py` | local dataset (train and validation only) | about 12 min (6 workers) |
| Readiness audit (motion-blur direction, saturation) | `python backend/scripts/readiness_probe.py` | local dataset (validation only) | about 5 min (6 workers) |

**Rebuilding the model.** The application needs only the committed release in `ml/artifacts/release/`. To
rebuild the dataset, features and model (details in [dataset-engineering.md](dataset-engineering.md) §10 and
[model-training.md](model-training.md) §9):

```powershell
.venv\Scripts\python -m ml.scripts.acquire_commons --from-metadata ml/source_lists/wikimedia_commons_qi.jsonl
.venv\Scripts\python -m ml.scripts.prepare_dataset --source wikimedia_commons_qi=ml/datasets/source/wikimedia_commons_qi
.venv\Scripts\python -m ml.scripts.generate_degradations
.venv\Scripts\python -m ml.scripts.validate_dataset
.venv\Scripts\python -m ml.scripts.extract_features
.venv\Scripts\python -m ml.scripts.train_models
.venv\Scripts\python -m ml.scripts.freeze_model --run ml\artifacts\runs\<run_id>
.venv\Scripts\python -m ml.scripts.build_feature_reference
```

Every use of the locked test split is recorded in `ml/reports/test_evaluations.jsonl`. The split has been used
twice, so evaluating a new bundle (`ml.scripts.evaluate_test`) is refused unless a declared extension discloses
the re-use ([model-training.md](model-training.md) §7).

The generated dataset (`ml/datasets/`) is not committed. Reports built from it are committed. Tests that check
them read only the committed files, so they run without the dataset:
- the regional reference against the code;
- the gallery against the release metadata (its macro F1 equals the recorded validation macro F1 exactly);
- the stress report against its JSON.

Floating-point results can differ in the last digits across CPUs and BLAS builds. The feature golden test
allows for this; the frozen model is never retrained to "fix" a difference.

## 3. Verifying a checkout

```bash
bash scripts/verify.sh           # lint, types, all tests with coverage, integrity, frontend checks and build
bash scripts/verify.sh --quick   # without coverage and the frontend build
```

The integrity steps fail if:
- the model SHA-256 or the feature fingerprint differs;
- the release, training code, test reports or test-access records differ from the Phase 3 commit `f213b14`;
- the feature engine or golden vectors differ from the Phase 2 commit `fc8e2ae`.

`.github/workflows/ci.yml` runs the same script, then the Docker Compose smoke test (`docs/deployment.md` §6).
**It has not run on GitHub Actions**, because the repository has not been pushed to a remote; only the
script and the smoke test have been run locally. `bash scripts/ci-local.sh` reproduces the verify job as CI
would see it: a fresh clone of HEAD in a clean `python:3.11-bookworm` container with Node 24, without the
local venv, `node_modules`, datasets or git-ignored files. On 2026-12-06 (commit `9792750`) it passed every
step: 471 tests, 89 % coverage. That shows the checks do not depend on local files; it is still not a
GitHub Actions run (runner image, caching and the docker job were not exercised there).

## 4. Docker

`docker compose up --build -d` builds both images from pinned inputs: Python and Node base image tags, pinned
wheels, `npm ci`. Base images are referenced by tag, not digest, so a rebuild months later can pull patched
base layers. The application's Python and npm dependencies stay pinned. Recorded runs, including a clean-clone
build without cache, are in `docs/benchmarks/docker-verification.md`.

## 5. Commit ids in raw outputs

The Git history was rewritten on 2026-12-06 to correct commit metadata and wording before publication. The
code, model, data references and reports in each commit are unchanged, but every commit id changed. The
documents above quote the current ids. Raw output files in `docs/benchmarks/` are kept exactly as they were
written, so they quote the earlier ids:

| Earlier id | Current id | Quoted in |
|---|---|---|
| `fc48467` | `f213b14` | `benchmark-2026-12-06-windows.json` |
| `069bdc1` | `59198ba` | `benchmark-2026-12-06-final-windows-069bdc1.txt` (also in its name), `benchmark-2026-12-06-final-windows-threads0.json` |
| `18abd2b` | `613c98e` | `benchmark-2026-12-06-final-windows-battery.json`, `docker-latency-2026-12-06.txt`, `docker-latency-2026-12-06-run5.txt` |
| `4d01cf9` | `13d15f9` | `docker-latency-2026-12-06.txt` |
| `14a75dc` | `7630264` | `docker-latency-2026-12-06-run5.txt` |
| `1e410af` | `953f834` | `docker-latency-2026-12-06-run6.txt` |
