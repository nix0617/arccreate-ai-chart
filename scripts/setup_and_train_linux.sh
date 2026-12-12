#!/usr/bin/env bash
set -euo pipefail

SKIP_TRAIN=0
CUDA_INDEX="${CUDA_INDEX:-cu124}"
DATASET_DIR="${DATASET_DIR:-dataset}"
CONFIG_NAME="${CONFIG_NAME:-arcaea_lora_v32_local_gpu}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-train) SKIP_TRAIN=1; shift ;;
    --cuda-index) CUDA_INDEX="$2"; shift 2 ;;
    --dataset-dir) DATASET_DIR="$2"; shift 2 ;;
    --config-name) CONFIG_NAME="$2"; shift 2 ;;
    *)
      echo "Unknown option: $1"
      echo "Usage: $0 [--skip-train] [--cuda-index cu124|cu128] [--dataset-dir dataset] [--config-name arcaea_lora_v32_local_gpu]"
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${PROJECT_ROOT}/.venv"
VENV_PY="${VENV_DIR}/bin/python"
OSUT5_DIR="${PROJECT_ROOT}/Mapperatorinator-main/osuT5"
DATASET_PATH="${PROJECT_ROOT}/${DATASET_DIR}"
METADATA_PATH="${PROJECT_ROOT}/workspace/data/chart_metadata.parquet"

echo "=== ArcCreate AI Chart Local GPU Setup (${PROJECT_ROOT}) ==="

if command -v uv >/dev/null 2>&1; then
  if [[ ! -x "${VENV_PY}" ]]; then
    uv venv --python 3.11 "${VENV_DIR}"
  fi
  uv pip install --python "${VENV_PY}" torch torchaudio --index-url "https://download.pytorch.org/whl/${CUDA_INDEX}"
  uv pip install --python "${VENV_PY}" -r "${PROJECT_ROOT}/requirements.txt"
else
  if [[ ! -x "${VENV_PY}" ]]; then
    python3 -m venv "${VENV_DIR}"
  fi
  "${VENV_PY}" -m pip install --upgrade pip
  "${VENV_PY}" -m pip install torch torchaudio --index-url "https://download.pytorch.org/whl/${CUDA_INDEX}"
  "${VENV_PY}" -m pip install -r "${PROJECT_ROOT}/requirements.txt"
fi

echo "Verifying CUDA GPU..."
"${VENV_PY}" -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

if [[ "${SKIP_TRAIN}" -eq 0 ]]; then
  if [[ ! -f "${METADATA_PATH}" ]]; then
    if [[ ! -d "${DATASET_PATH}" ]]; then
      echo ""
      echo "No dataset found at ${DATASET_PATH} and no ${METADATA_PATH}."
      echo "Place your original or authorized .aff/.arcproj + audio folders inside '${DATASET_DIR}/' and re-run."
      exit 0
    fi
    echo "Preprocessing ${DATASET_PATH} -> ${METADATA_PATH}..."
    "${VENV_PY}" "${PROJECT_ROOT}/workspace/scripts/preprocess_dataset.py" \
      --dataset-root "${DATASET_PATH}" \
      --out-parquet "${METADATA_PATH}"
  fi

  echo "Starting LoRA training (${CONFIG_NAME})..."
  cd "${OSUT5_DIR}"
  "${VENV_PY}" train.py --config-name "${CONFIG_NAME}" \
    "data.train_dataset_path=${METADATA_PATH}" \
    "data.test_dataset_path=${METADATA_PATH}" \
    "data.arcaea_audio_root=${DATASET_PATH}"
fi
