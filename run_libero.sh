#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "$0")" && pwd)
python="$repo/.venv-libero/bin/python"
run="$repo/runs/libero"
if [[ ! -x "$python" || ! -f "$run/libero-config/config.yaml" ]]; then
  echo "Set up .venv-libero and run prepare_libero.py first." >&2
  exit 2
fi
cd "$run"
export LIBERO_CONFIG_PATH="$run/libero-config"
export MUJOCO_GL=egl HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1
export STAGE="${1:-smoke}"
export EXECUTE_STEPS="${EXECUTE_STEPS:-5}" ROLLOUT_STEPS="${ROLLOUT_STEPS:-280}"
exec "$python" -u "$repo/libero_run.py"
