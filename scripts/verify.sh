#!/usr/bin/env bash
# Local verification: every check CI runs, plus the integrity of the frozen artifacts. Run from the repository
# root after installing the Python requirements (.venv) and `npm ci` in frontend/.
#   bash scripts/verify.sh              all checks
#   bash scripts/verify.sh --quick      skip the slow parts (pytest coverage, frontend build)
# Exit code 0 = every step passed. Each step prints PASS or FAIL; failures are summarised at the end.
set -uo pipefail
cd "$(dirname "$0")/.."
QUICK=0; [ "${1:-}" = "--quick" ] && QUICK=1

if [ -x .venv/Scripts/python.exe ] || [ -x .venv/Scripts/python ]; then PY=.venv/Scripts/python
elif [ -x .venv/bin/python ]; then PY=.venv/bin/python
else PY=python3; fi

EXPECTED_SHA="275dd294ccaf23cea633be7f288ea33a22b64f4a2c62b213981de835942030bb"
EXPECTED_FINGERPRINT="4954989d7cd119f98bcc97225db1578d7b57703289958afe0629d945cbcf1119"
PHASE2_COMMIT=fc8e2ae   # feature engine
PHASE3_COMMIT=f213b14   # frozen model, test evaluations and their access records

failed=()
step() {  # step <name> <command...>
  local name="$1"; shift
  echo "=== $name"
  if "$@"; then echo "PASS  $name"; else echo "FAIL  $name"; failed+=("$name"); fi
}

node_run() { (cd frontend && node "$@"); }

step "ruff" "$PY" -m ruff check .
step "mypy" "$PY" -m mypy
if [ "$QUICK" = 1 ]; then
  step "pytest" "$PY" -m pytest -q -p no:cacheprovider
else
  step "pytest with coverage" "$PY" -m pytest -q -p no:cacheprovider \
    --cov=backend/src/pixeliq --cov=ml --cov-report=term:skip-covered
fi

model_sha() { test "$(sha256sum ml/artifacts/release/model.joblib | cut -d' ' -f1)" = "$EXPECTED_SHA"; }
step "model SHA-256" model_sha
step "feature fingerprint" sh -c "test \"\$('$PY' -c 'from ml.features.schema import schema_fingerprint; print(schema_fingerprint())')\" = $EXPECTED_FINGERPRINT"
if git rev-parse --verify -q "$PHASE3_COMMIT^{commit}" >/dev/null; then
  step "frozen release, test reports and access records unchanged since $PHASE3_COMMIT" \
    git diff --quiet "$PHASE3_COMMIT" HEAD -- ml/artifacts/release ml/training ml/reports/test_evaluation.md \
      ml/reports/test_evaluation.json ml/reports/test_evaluation_2.md ml/reports/test_evaluation_2.json \
      ml/reports/test_evaluations.jsonl ml/reports/model_selection.md ml/reports/model_selection.json
  step "feature engine and golden vectors unchanged since $PHASE2_COMMIT" \
    git diff --quiet "$PHASE2_COMMIT" HEAD -- ml/features ml/tests/golden_features.json
  step "working tree has no changes to frozen files" \
    git diff --quiet HEAD -- ml/artifacts/release ml/features ml/training ml/reports/test_evaluations.jsonl
else
  echo "SKIP  history checks (commit $PHASE3_COMMIT not available: shallow clone?)"
fi

step "prettier" node_run node_modules/prettier/bin/prettier.cjs --check .
step "eslint" node_run node_modules/eslint/bin/eslint.js .
step "tsc" node_run node_modules/typescript/bin/tsc -b --noEmit
step "vitest" node_run node_modules/vitest/vitest.mjs run
if [ "$QUICK" = 0 ]; then
  step "frontend build" sh -c "cd frontend && node node_modules/typescript/bin/tsc -b && node node_modules/vite/bin/vite.js build"
fi

echo
if [ "${#failed[@]}" = 0 ]; then echo "All checks passed."; exit 0; fi
echo "Failed: ${failed[*]}"; exit 1
