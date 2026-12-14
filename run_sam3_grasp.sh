#!/usr/bin/env bash
set -euo pipefail
cd /home/lms/ur10e_perception_workcell
set +u
source /opt/ros/lyrical/setup.bash
source install/setup.bash
set -u
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export DISPLAY="${DISPLAY:-:0}"
exec python3 -u /home/lms/ur10e_perception_workcell/ur10e_perception_workcell/scripts/sam3_grasp_workcell.py "$@"
