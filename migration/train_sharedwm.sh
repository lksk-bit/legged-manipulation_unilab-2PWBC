#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

usage() {
  echo "Usage: $0 [--task go2|l1w] [--sim mujoco|mjwarp|motrix|mtxwarp] [--resume RUN_DIR] [NUM_ENVS] [ITERATIONS] [KEY=VALUE...]"
}

TASK=go2
SIM=mujoco
RUN=
while [[ ${1:-} == -* ]]; do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --task|--sim|--resume)
      if [[ $# -lt 2 || -z $2 || $2 == -* ]]; then
        echo "Missing value for $1" >&2; exit 2
      fi
      case "$1" in
        --task) TASK="$2" ;;
        --sim) SIM="$2" ;;
        --resume) RUN="$2" ;;
      esac
      shift 2 ;;
    *) usage >&2; exit 2 ;;
  esac
done

if [[ ${SIM} == motrixsim ]]; then SIM=motrix; fi

UV_ARGS=()
case "${SIM}" in
  mujoco) ;;
  mjwarp|motrix|mtxwarp)
    UV_ARGS+=(--extra "${SIM}")
    export TMPDIR="${TMPDIR:-${ROOT_DIR}/logs/.tmp}"
    mkdir -p -- "${TMPDIR}"
    ;;
  *) echo "Unknown simulator: ${SIM}" >&2; exit 2 ;;
esac

case "${TASK}" in
  go2|l1w|l1_w_arm_manip_loco) ;;
  *) echo "Unknown SharedWM task: ${TASK}" >&2; exit 2 ;;
esac

TRAIN_ARGS=()
if [[ ${1:-} =~ ^[1-9][0-9]*$ ]]; then TRAIN_ARGS+=("algo.num_envs=$1"); shift; fi
if [[ ${1:-} =~ ^[1-9][0-9]*$ ]]; then TRAIN_ARGS+=("algo.max_iterations=$1"); shift; fi
for override in "$@"; do
  if [[ ${override} != *=* && ${override} != '~'* ]]; then usage >&2; exit 2; fi
done

if [[ -n ${RUN} ]]; then
  if ! compgen -G "${RUN}/model_[0-9]*.pt" > /dev/null; then
    echo "Run directory contains no training checkpoint: ${RUN}" >&2; exit 2
  fi
  TRAIN_ARGS+=("algo.load_run=${RUN}" "training.log_dir=${RUN}")
fi
exec uv run "${UV_ARGS[@]}" legged-train --task "${TASK}" --sim "${SIM}" "${TRAIN_ARGS[@]}" "$@"
