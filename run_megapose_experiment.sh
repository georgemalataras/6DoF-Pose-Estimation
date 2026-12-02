#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export POSE_BACKEND="megapose"
export MEGAPOSE_MODEL="${MEGAPOSE_MODEL:-megapose-1.0-RGB-multi-hypothesis-icp}"
exec "$SCRIPT_DIR/run_vision_pick_and_place.sh" "$@"
