#!/usr/bin/env bash
# End-to-end check of the Docker Compose deployment. Run from the repository root after
#   docker compose up --build -d
# It uploads real sample images through the nginx front end, retrieves them, checks errors, the model card and
# history, restarts the containers and checks that the history survived. Exit code 0 = every check passed.
#   bash scripts/docker-smoke.sh [base-url]        (default http://127.0.0.1:8080)
set -uo pipefail
BASE="${1:-http://127.0.0.1:8080}"
EXPECTED_SHA="275dd294ccaf23cea633be7f288ea33a22b64f4a2c62b213981de835942030bb"
EXPECTED_FINGERPRINT="4954989d7cd119f98bcc97225db1578d7b57703289958afe0629d945cbcf1119"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
passed=0; failed=0
check() {  # check <description> <command...>
  local description="$1"; shift
  if "$@" >/dev/null 2>&1; then echo "PASS  $description"; passed=$((passed + 1))
  else echo "FAIL  $description"; failed=$((failed + 1)); fi
}
json() { python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(eval(sys.argv[2], {}, {'d': d}))" "$@"; }
wait_ready() {
  for _ in $(seq 1 90); do
    [ "$(curl -s -o /dev/null -w '%{http_code}' "$BASE/ready")" = "200" ] && return 0
    sleep 2
  done
  return 1
}

check "frontend and backend ready (GET /ready through nginx)" wait_ready
curl -s "$BASE/ready" -o "$WORK/ready.json"
check "readiness reports the frozen model and feature fingerprint" \
  test "$(json "$WORK/ready.json" "d['checks']['model'] + ' ' + d['feature_fingerprint']")" = "ok $EXPECTED_FINGERPRINT"
check "GET /health" test "$(curl -s -o /dev/null -w '%{http_code}' "$BASE/health")" = 200
check "UI served (GET /)" sh -c "curl -s '$BASE/' | grep -q '<div id=\"root\">'"
check "client-side route served (GET /history)" test "$(curl -s -o /dev/null -w '%{http_code}' "$BASE/history")" = 200
curl -s "$BASE/api/v1/model" -o "$WORK/model.json"
check "model card reports the frozen model SHA-256" test "$(json "$WORK/model.json" "d['model_sha256']")" = "$EXPECTED_SHA"

before=$(curl -s "$BASE/api/v1/analyses" | python3 -c "import json,sys; print(json.load(sys.stdin)['total'])")
code=$(curl -s -o "$WORK/post.json" -w '%{http_code}' -F "file=@samples/images/02_blur.png" "$BASE/api/v1/analyze")
check "upload sample image -> 201" test "$code" = 201
id=$(json "$WORK/post.json" "d['id']")
check "result has six defects, a quality score and a reliability status" \
  test "$(json "$WORK/post.json" "len(d['defects']) == 6 and 0 <= d['quality']['score'] <= 100 and bool(d['reliability']['status'])")" = True
curl -s "$BASE/api/v1/analyses/$id" -o "$WORK/get.json"
check "stored result retrieved unchanged" python3 -c "import json,sys; sys.exit(json.load(open('$WORK/get.json')) != json.load(open('$WORK/post.json')))"
after=$(curl -s "$BASE/api/v1/analyses" | python3 -c "import json,sys; print(json.load(sys.stdin)['total'])")
check "history grew by one" test "$after" = "$((before + 1))"

code=$(curl -s -o "$WORK/bad.json" -w '%{http_code}' -F "file=@samples/invalid/not_an_image.jpg" "$BASE/api/v1/analyze")
check "invalid file -> 415 UNSUPPORTED_MEDIA_TYPE" test "$code $(json "$WORK/bad.json" "d['error']['code']")" = "415 UNSUPPORTED_MEDIA_TYPE"
head -c 17000000 /dev/zero > "$WORK/huge.png"
code=$(curl -s -o "$WORK/huge.json" -w '%{http_code}' -F "file=@$WORK/huge.png" "$BASE/api/v1/analyze")
check "17 MB upload refused by nginx: 413 FILE_TOO_LARGE (not 502)"   test "$code $(json "$WORK/huge.json" "d['error']['code']")" = "413 FILE_TOO_LARGE"
code=$(curl -s -o /dev/null -w '%{http_code}' "$BASE/api/v1/analyses/00000000-0000-0000-0000-000000000000")
check "unknown analysis id -> 404" test "$code" = 404

before_batch=$(curl -s "$BASE/api/v1/analyses" | python3 -c "import json,sys; print(json.load(sys.stdin)['total'])")
code=$(curl -s -o "$WORK/batch.json" -w '%{http_code}' -F "files=@samples/images/01_clean.png" \
  -F "files=@samples/invalid/not_an_image.jpg" -F "files=@samples/images/05_noise.png" "$BASE/api/v1/analyze/batch")
check "batch of 2 valid + 1 invalid -> 200 with 2 completed, 1 failed (415 code on the invalid item)" \
  test "$code $(json "$WORK/batch.json" "(d['completed'], d['failed'], d['items'][1]['error']['code'])")" = "200 (2, 1, 'UNSUPPORTED_MEDIA_TYPE')"
check "batch results stored: history grew by two" \
  test "$(curl -s "$BASE/api/v1/analyses" | python3 -c "import json,sys; print(json.load(sys.stdin)['total'])")" = "$((before_batch + 2))"
head -c 54000000 /dev/zero > "$WORK/huge-batch.png"
code=$(curl -s -o "$WORK/huge-batch.json" -w '%{http_code}' -F "files=@$WORK/huge-batch.png" "$BASE/api/v1/analyze/batch")
check "54 MB batch refused by nginx: 413 FILE_TOO_LARGE" test "$code $(json "$WORK/huge-batch.json" "d['error']['code']")" = "413 FILE_TOO_LARGE"
after=$(curl -s "$BASE/api/v1/analyses" | python3 -c "import json,sys; print(json.load(sys.stdin)['total'])")

# /metrics is internal: nginx does not forward it (the UI's fallback page answers instead), so read it inside
# the backend container.
check "metrics are not exposed through nginx" sh -c "! curl -s '$BASE/metrics' | grep -q uptime_seconds"
docker compose exec -T backend python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/metrics').read().decode())" > "$WORK/metrics.json" 2>/dev/null
check "backend metrics counted the analyses and the batch"   test "$(json "$WORK/metrics.json" "d['analyses']['completed'] >= 3 and d['batches']['requests'] >= 1 and d['analyses']['failed_by_code'].get('UNSUPPORTED_MEDIA_TYPE', 0) >= 2")" = True
check "backend logs are JSON lines with request ids"   sh -c "docker compose logs --no-log-prefix backend 2>/dev/null | grep '\"logger\": \"pixeliq.access\"' | tail -1 | python3 -c 'import json,sys; r=json.loads(sys.stdin.read()); sys.exit(not (r[\"request_id\"] != \"-\" and r[\"status\"] > 0))'"

echo "--- restarting the containers"
docker compose restart >/dev/null 2>&1
check "ready again after restart" wait_ready
curl -s "$BASE/api/v1/analyses/$id" -o "$WORK/get2.json"
check "result still stored after restart" python3 -c "import json,sys; sys.exit(json.load(open('$WORK/get2.json')) != json.load(open('$WORK/post.json')))"
check "history total unchanged by restart" \
  test "$(curl -s "$BASE/api/v1/analyses" | python3 -c "import json,sys; print(json.load(sys.stdin)['total'])")" = "$after"

echo "$passed passed, $failed failed"
[ "$failed" = 0 ]
