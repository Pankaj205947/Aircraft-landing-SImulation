#!/usr/bin/env bash
# Switch the repository's Python generator to the pulse-Doppler radar used for this dataset.
#   pulse_radar_generation/python_generator/apply_to_repo.sh          # copy the 2 files in
#   pulse_radar_generation/python_generator/apply_to_repo.sh --check  # only show what would change
#   git checkout -- scripts/landing_sim                               # undo
#
# Files: scripts/landing_sim/sensors/radar.py  (pulse width, duty cycle, peak power, blind zone,
#        eclipsing, export of every radar scatterer to ground truth: radar_*_scatterers)
#        scripts/landing_sim/dataset.py        (calibration conventions RadarTime, GroundZ_m,
#        RunwayAsphalt_m, clutter spreads, read by the MATLAB code)
# The same change as a patch: landing_sim_pulse_doppler.patch (git apply).
set -euo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)/landing_sim"
DST="$(cd "$(dirname "$0")/../.." && pwd)/scripts/landing_sim"
for f in sensors/radar.py dataset.py; do
    if cmp -s "$SRC/$f" "$DST/$f"; then echo "already applied: scripts/landing_sim/$f"; continue; fi
    if [ "${1:-}" = "--check" ]; then diff -u "$DST/$f" "$SRC/$f" | head -40 || true; continue; fi
    cp -p "$SRC/$f" "$DST/$f"
    echo "applied: scripts/landing_sim/$f   (undo: git checkout -- scripts/landing_sim/$f)"
done
