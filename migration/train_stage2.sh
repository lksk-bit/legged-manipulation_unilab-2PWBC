#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

TASK="go2"
SIM="mujoco"
while [[ ${1:-} == --task || ${1:-} == --sim ]]; do
  if [[ $# -lt 2 || -z $2 || $2 == --* ]]; then
    echo "Missing value for $1" >&2
    exit 2
  fi
  case "$1" in
    --task) TASK="$2" ;;
    --sim) SIM="$2" ;;
  esac
  shift 2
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

if [[ $# -lt 1 || $1 == --task ]]; then
  echo "Usage: $0 [--task go2|l1w] [--sim mujoco|mjwarp|motrix|mtxwarp] STAGE1_OR_STAGE2_RUN [ADDITIONAL_ITERS] [NUM_ENVS] [CHECKPOINT] [OVERRIDES...]" >&2
  exit 2
fi

RUN="$1"
ITERS="${2:-3000}"
NUM_ENVS="${3:-1024}"
CHECKPOINT="${4:--1}"
shift "$(( $# < 4 ? $# : 4 ))"
exec uv run "${UV_ARGS[@]}" legged-train --task "${TASK}" --algo wbc2p --sim "${SIM}" \
  stage=stage2 "algo.load_run=${RUN}" "algo.checkpoint=${CHECKPOINT}" \
  "algo.num_envs=${NUM_ENVS}" "algo.max_iterations=${ITERS}" "$@"
