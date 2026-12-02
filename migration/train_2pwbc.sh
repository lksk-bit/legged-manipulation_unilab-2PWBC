#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

usage() {
  echo "Usage: $0 [--task go2|l1w] [--sim mujoco|mjwarp|motrix|mtxwarp] [NUM_ENVS] [STAGE1_ITERS] [STAGE2_ITERS] [OVERRIDES...]"
  echo "       $0 --joint [--task TASK] [--sim SIM] [NUM_ENVS] [JOINT_ITERS] [OVERRIDES...]"
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  usage
  exit 0
fi

TASK="go2"
SIM="mujoco"
JOINT=false
while [[ ${1:-} == --task || ${1:-} == --sim || ${1:-} == --joint ]]; do
  if [[ $1 == --joint ]]; then
    JOINT=true
    shift
    continue
  fi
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

case "${TASK}" in
  go2) TASK="go2"; TASK_NAME="Go2ArmManipLoco" ;;
  l1w|l1_w_arm_manip_loco) TASK="l1w"; TASK_NAME="L1WArmManipLoco" ;;
  *) echo "Unknown 2PWBC task: ${TASK}" >&2; usage >&2; exit 2 ;;
esac

NUM_ENVS="${1:-1024}"
if [[ ${JOINT} == true ]]; then
  JOINT_ITERS="${2:-3000}"
  shift "$(( $# < 2 ? $# : 2 ))"
  exec uv run "${UV_ARGS[@]}" legged-train --task "${TASK}" --sim "${SIM}" \
    stage=stage2 "algo.num_envs=${NUM_ENVS}" "algo.max_iterations=${JOINT_ITERS}" "$@"
fi
STAGE1_ITERS="${2:-1000}"
STAGE2_ITERS="${3:-3000}"
shift "$(( $# < 3 ? $# : 3 ))"
LOG_ROOT="${ROOT_DIR}/logs/2pwbc-${SIM}/${TASK_NAME}"
mkdir -p "${LOG_ROOT}"
STAMP="$(date +%F_%H-%M-%S)"
STAGE1_RUN="$(mktemp -d "${LOG_ROOT}/${STAMP}_stage1_XXXXXX")"

uv run "${UV_ARGS[@]}" legged-train --task "${TASK}" --algo wbc2p --sim "${SIM}" \
  stage=stage1 "algo.num_envs=${NUM_ENVS}" "algo.max_iterations=${STAGE1_ITERS}" \
  "training.log_dir=${STAGE1_RUN}" "$@"

echo "Stage-1 run: ${STAGE1_RUN}"
STAGE2_RUN="$(mktemp -d "${LOG_ROOT}/${STAMP}_stage2_XXXXXX")"
bash migration/train_stage2.sh --task "${TASK}" --sim "${SIM}" "${STAGE1_RUN}" "${STAGE2_ITERS}" "${NUM_ENVS}" -1 \
  "training.log_dir=${STAGE2_RUN}" "$@"
echo "Stage-2 run: ${STAGE2_RUN}"
