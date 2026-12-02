#!/usr/bin/env bash
set -euo pipefail

# See --help for two-stage and single-stage joint training.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/migration/train_2pwbc.sh" "$@"
