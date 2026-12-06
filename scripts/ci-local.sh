#!/usr/bin/env bash
# Reproduce the CI "verify" job locally: a fresh clone of HEAD, checked in a clean python:3.11 container with
# Node 24, without the local venv, node_modules, datasets or git-ignored files. Needs Docker and network access.
#   bash scripts/ci-local.sh
# This is not a GitHub Actions run; the docker job of the workflow is covered by scripts/docker-smoke.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
NODE=v24.11.1
WORK="$(mktemp -d)"
trap 'docker run --rm -v "$WORK":/w alpine rm -rf /w/repo >/dev/null 2>&1 || true; rm -rf "$WORK"' EXIT
git clone -q . "$WORK/repo"
echo "Checking $(git -C "$WORK/repo" log --oneline -1)"
docker run --rm -v "$WORK/repo":/w -w /w python:3.11-bookworm bash -c "
set -e
git config --global --add safe.directory /w
curl -fsSL https://nodejs.org/dist/$NODE/node-$NODE-linux-x64.tar.xz | tar -xJ -C /opt
export PATH=/opt/node-$NODE-linux-x64/bin:\$PATH
python -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r ml/requirements.txt -r backend/requirements.txt
(cd frontend && npm ci --no-audit --no-fund >/dev/null)
bash scripts/verify.sh
"
