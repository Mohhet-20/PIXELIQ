# PIXELIQ — Engineering Quality Standards

These rules apply to every phase. A change that breaks them is not done.

## 1. Integrity rules (non-negotiable)

1. No fabricated numbers: every metric in docs/README/UI comes from a committed script's output.
2. No fabricated confidence: `confidence` is only a calibrated model probability; everything else is `null`.
3. No placeholder endpoints or mock data in shipped code paths. Fixtures live under `tests/`.
4. No rules disguised as ML: rule-based output is labelled `source: "rule"` in code, API and UI.
5. No fake screenshots or sample outputs: screenshots are captured from the running application.
6. Limitations are documented next to the results they qualify.

## 2. Python (backend + ml)

- Python 3.11; type hints on all public functions; `mypy --strict` for `cv/`, `ml/`, `services/`, `core/`.
- `ruff check` and `ruff format` (line length 100).
- Pure functions in `cv/`; no global mutable state; no I/O outside `api/`, `db/`, `ml/registry.py`, scripts.
- Errors: domain exceptions in `core/errors.py`, mapped to HTTP only in `api/`.
- Logging: structured, one line per request with request id, timing, outcome; never log image bytes.
- Determinism: all randomness takes an explicit seed or `numpy.random.Generator`.

## 3. TypeScript (frontend)

- `strict: true`; no `any` except at validated API boundaries.
- ESLint (typescript-eslint) + Prettier; `tsc --noEmit` clean.
- API types mirror backend schemas (generated from OpenAPI where practical).
- Components: presentational vs. data-fetching separated; server state only through TanStack Query.
- Accessibility: semantic HTML, labelled controls, visible focus, colour never the only severity signal,
  WCAG AA contrast.

## 4. Testing

| Layer | Tool | Minimum expectation |
|---|---|---|
| CV features | pytest | directional tests per feature group; edge cases (uniform, tiny, grayscale, alpha, 16-bit) |
| Validation/decoding | pytest | every error code reachable; malformed inputs never 500 |
| Result assembly | pytest | presence/severity agreement rule, reliability rule and conditions, evidence binding (no scoring service exists: decision #19) |
| ML pipeline | pytest | leakage assertion; feature schema check; bundle round-trip |
| API + DB | pytest + httpx `TestClient` | every endpoint, every error code, persistence round trip |
| Frontend | Vitest + Testing Library | upload flow states, result rendering, error states |
| End-to-end | `frontend/scripts/browser-smoke.mjs` (headless Chrome/Edge) | upload → result → history → saved result, at desktop and phone widths |

Coverage target: ≥ 85 % lines for `cv/`, `services/`, `ml/` (excluding scripts); reported, not gamed.
Status (Phase 4 acceptance, 2026-12-06): measured with pytest-cov 7.1.0 / coverage 7.18.0 (pinned in
`backend/requirements.txt`) and the command in `docs/development.md` §7. No coverage configuration, no
`# pragma: no cover` and no exclusions are used. Test files are not counted in the figures below.

| Code | Statements | Line coverage | Line + branch |
|---|---|---|---|
| Backend `pixeliq` (all modules; `backend/tests`, 80 tests) | 1 026 | 96.5 % | 95 % |
| `ml/` without `ml/scripts` (full suite) | 3 947 | 89.0 % | 88.3 % |
| `ml/features` | 749 | 97.1 % | 96.0 % |
| `ml/training` | 1 533 | 90.0 % | 89.6 % |
| `ml/data_engineering` | 1 589 | 86.0 % | 85.3 % |
| `ml/scripts` (CLI wrappers, not part of the target) | 548 | 64.1 % | 65.7 % |

The ≥ 85 % line target is met for `ml/` (without scripts) and for the backend services; there is no `cv/`
package (the image measurements live in `ml/features`). Known gaps:

- Backend paths without a test: the generic 500 handler (`api/errors.py`); a failing database read on the
  history and detail endpoints (`db/repository.py`; a failing write is tested); a failing readiness ping;
  model inference raising or returning non-finite values (`services/analysis.py`); some malformed-reference
  branches (`ml/reliability.py`); invalid `Settings` values; a non-numeric `Content-Length`; and the
  in-handler size check that the upload middleware makes unreachable in practice (`api/analyze.py`).
- `ml/reference/build.py` (44 %): the selection functions are unit-tested; the dataset-reading `build()` is
  checked by rebuilding `feature_reference.json` byte for byte, which runs outside pytest.
- `ml/training/audit.py` (0 %), `ml/data_engineering/acquisition.py` (35 %): the training audit and the
  Wikimedia download are run as scripts and have no unit tests.

## 5. ML reproducibility

- Configs in `ml/configs/*.toml`; config SHA-256 stored in every artifact and report.
- Dataset manifest hashes; library versions recorded in `metadata.json`.
- Test split evaluated once per selected model; any re-run after changes is reported as such.
- `ml/artifacts/runs/` keeps every run; only `release/` is deployed.

## 6. Git

- Small, focused commits; imperative subject ≤ 72 chars; body explains *why*.
- Never commit: `.env`, data, generated datasets, uploads, databases, large artifacts, secrets.
- Line endings normalised to LF via `.gitattributes` (the Windows dev machine has `core.autocrlf=true`;
  CRLF in shell scripts breaks Linux containers).

## 7. Documentation

- Every phase updates the docs it touches in the same change.
- The decision log in `architecture.md` records deviations with reasons.
- README must allow a reviewer to run everything from a clean clone.

## 8. Definition of done (per feature)

Implemented · tested · lint/type clean · documented · verified by running it (not only by tests) ·
traceability row updated.
