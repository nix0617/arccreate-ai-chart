#!/usr/bin/env bash
set -euo pipefail

export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

VENV_PY=""
if [[ -x "${SCRIPT_DIR}/.venv/bin/python" ]]; then
  VENV_PY="${SCRIPT_DIR}/.venv/bin/python"
elif [[ -x "${SCRIPT_DIR}/workspace/.venv/bin/python" ]]; then
  VENV_PY="${SCRIPT_DIR}/workspace/.venv/bin/python"
fi

if [[ -z "${VENV_PY}" ]]; then
  echo "Virtual environment not found. Please run ./scripts/setup_and_train_linux.sh --skip-train --cuda-index cu128 first."
  exit 1
fi

if ! "${VENV_PY}" -c "import gradio" >/dev/null 2>&1; then
  echo "Installing gradio..."
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "${VENV_PY}" "gradio>=4.40.0"
  else
    "${VENV_PY}" -m pip install "gradio>=4.40.0"
  fi
fi

echo "Starting ArcCreate AI Chart Studio at http://127.0.0.1:7860 ..."
exec "${VENV_PY}" "${SCRIPT_DIR}/workspace/scripts/local_webui.py" "$@"
