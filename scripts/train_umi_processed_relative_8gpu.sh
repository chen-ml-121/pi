#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec "$SCRIPT_DIR/train.sh" \
  CONFIG=pi05_franka_dual_umi_processed_relative_lora \
  EXP_NAME="${EXP_NAME:-pi05_franka_dual_umi_processed_relative_lora_8.24_processed_bs32_8gpu}" \
  BATCH_SIZE="${BATCH_SIZE:-32}" \
  NUM_STEPS="${NUM_STEPS:-60000}" \
  SAVE_INTERVAL="${SAVE_INTERVAL:-1000}" \
  "$@"
