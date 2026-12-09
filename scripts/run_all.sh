#!/usr/bin/env bash
# Set up a venv, install backends, run tests, run the full benchmark, write the report.
# Usage: scripts/run_all.sh [--large]
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3.12}
if [ ! -d .venv ]; then
  if command -v uv >/dev/null; then uv venv --python "$PY" .venv; else "$PY" -m venv .venv; fi
fi
PIP=".venv/bin/python -m pip"
if command -v uv >/dev/null; then PIP="uv pip --python .venv/bin/python"; fi
$PIP install -e ".[all]"

# Optional third-party backends. Failures here are fine: the backend reports
# itself as unavailable with the reason.
#   Triton (mocusez/triton-metal port), Python 3.12 / macOS 15+ wheel:
#     gh release download 20261122 -R mocusez/triton-metal -p '*.whl' -D /tmp/triton-metal
#     $PIP install /tmp/triton-metal/triton-3.9.0+*.whl
#   TileLang (macOS arm64 wheel on PyPI):
#     $PIP install tilelang
#   numba-metal (not on PyPI; tested at commit 35d20ac):
#     $PIP install "git+https://github.com/eviking/numba-metal@35d20ac"
#   Mojo needs full Xcode + `xcodebuild -downloadComponent MetalToolchain` (offline Metal compiler).

.venv/bin/python -m arena hw
.venv/bin/python -m pytest -q
.venv/bin/python -m arena run "$@"
