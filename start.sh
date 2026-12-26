#!/bin/sh
set -eu
cd "$(dirname "$0")/backend"
export UV_PROJECT_ENVIRONMENT=.venv-api
command -v uv >/dev/null || { echo '请先安装 uv，详见 docs/quickstart.md。' >&2; exit 1; }
uv sync --locked --no-default-groups --python 3.11
exec .venv-api/bin/python -u launcher.py "$@"
