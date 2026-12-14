#!/usr/bin/env bash
# Single-run live demo: completely random (unseeded) layout & perturbations, NO benchmark log files written.
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export FOUNDATIONPOSE_NUM_RUNS=1
export FOUNDATIONPOSE_NO_LOGS=1
export FOUNDATIONPOSE_RANDOM_SEED=1
exec "$SCRIPT_DIR/run_vision_pick_and_place.sh" "$@"
