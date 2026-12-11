#!/usr/bin/env bash
# Package ./dataset for upload as GitHub Release assets (each file must be < 2 GiB).
#   pulse_radar_generation/scripts/package_dataset.sh [OUT_DIR]        (default ./dataset_release)
# One archive per group, split into 1900 MB parts, plus SHA256SUMS. Restore with:
#   cat dataset_<group>.tar.part_* | tar -x        (in the repository root)
# Left out: radar_near_iq/ (FMCW-era IQ cubes, not part of the pulse-Doppler dataset).
set -euo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"      # repository root
OUT=${1:-$HERE/dataset_release}
mkdir -p "$OUT"
cd "$HERE"
pack() {   # name, paths...
    local name=$1; shift
    echo "packing $name: $*"
    tar -c "$@" | split -b 1900M -d -a 2 - "$OUT/dataset_${name}.tar.part_"
}
pack core      dataset/calibration_metadata.mat dataset/dataset_summary.json dataset/ground_truth \
               dataset/radar_near dataset/radar_far dataset/lidar dataset/lidar_waveform
pack camera    dataset/camera
pack radar_near_rd dataset/radar_near_rd
pack radar_far_rd  dataset/radar_far_rd
cd "$OUT" && sha256sum dataset_*.tar.part_* > SHA256SUMS
ls -la "$OUT"
