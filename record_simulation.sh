#!/bin/bash
# ==============================================================================
# Record Gazebo Aircraft Landing Simulation with Full Infrastructure to MP4
# ==============================================================================

SIM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 "${SIM_DIR}/scripts/record_gazebo_simulation.py"
