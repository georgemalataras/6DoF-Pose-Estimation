#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DISPLAY=${DISPLAY:-:0}
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
[ -f "/opt/ros/lyrical/setup.bash" ] && source /opt/ros/lyrical/setup.bash
[ -f "$SCRIPT_DIR/install/setup.bash" ] && source "$SCRIPT_DIR/install/setup.bash"

cleanup_procs() {
    pkill -9 -f "[g]z-sim" 2>/dev/null || true
    pkill -9 -f "[p]arameter_bridge" 2>/dev/null || true
    pkill -9 -f "[r]obot_state_publisher" 2>/dev/null || true
    pkill -9 -f "[r]viz2" 2>/dev/null || true
    pkill -9 -f "[v]lm_cadless_pick_and_place.py" 2>/dev/null || true
    pkill -9 -f "[c]adless_sam2_fp_server.py" 2>/dev/null || true
    pkill -9 -f "[q]wen_vl_server.py" 2>/dev/null || true
}
trap cleanup_procs EXIT INT TERM
cleanup_procs
sleep 0.5

python3 "$SCRIPT_DIR/ur10e_perception_workcell/scripts/vlm_cadless_pick_and_place.py" "$@"
