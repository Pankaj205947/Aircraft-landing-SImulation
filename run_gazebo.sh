#!/bin/bash
# ==============================================================================
# Autonomous Aircraft Runway Landing Simulation Launcher
# Resolves port conflicts automatically by binding to a dedicated Gazebo master
# ==============================================================================

SIM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 1. Clean up any previous orphaned gzserver/gzclient from this user
pkill -u "$(whoami)" -9 -f gzserver 2>/dev/null
pkill -u "$(whoami)" -9 -f gzclient 2>/dev/null
sleep 0.5

# 2. Use dedicated port to avoid conflict with root or default Gazebo (11345)
export GAZEBO_MASTER_URI="http://localhost:11351"

# 3. Export Model and Plugin search paths
export GAZEBO_MODEL_PATH="${SIM_DIR}/models:${GAZEBO_MODEL_PATH}"
export GAZEBO_PLUGIN_PATH="${SIM_DIR}/plugins/build:${GAZEBO_PLUGIN_PATH}"

# Automatically kill background gzserver when GUI is closed
trap 'pkill -u "$(whoami)" -9 -f gzserver 2>/dev/null; exit 0' SIGINT SIGTERM EXIT

echo "=========================================================="
echo "  Launching Autonomous Aircraft Runway Landing World      "
echo "  Gazebo Master: ${GAZEBO_MASTER_URI}                    "
echo "  World File: ${SIM_DIR}/worlds/runway_world.sdf          "
echo "=========================================================="

gazebo --verbose "${SIM_DIR}/worlds/runway_world.sdf"
