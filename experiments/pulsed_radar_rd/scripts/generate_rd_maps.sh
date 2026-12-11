#!/usr/bin/env bash
# Signal-level range-Doppler maps for every dataset frame, N MATLAB sessions in parallel.
#   experiments/pulsed_radar_rd/scripts/generate_rd_maps.sh near 4      # Near mode, 4 workers (~4 GB RAM each)
#   experiments/pulsed_radar_rd/scripts/generate_rd_maps.sh far 4
# Restartable: frames whose map already exists are skipped. Progress: dataset/radar_<mode>_rd/logs/worker_*.txt
set -euo pipefail
MODE=${1:-near}
N=${2:-4}
EXP="$(cd "$(dirname "$0")/.." && pwd)"
HERE="$(cd "$EXP/../.." && pwd)"      # repository root
MATLAB=${MATLAB:-/home/anuradha/Desktop/matlab/bin/matlab}
LOGS="$HERE/dataset/radar_${MODE}_rd/logs"
mkdir -p "$LOGS"
cd "$EXP/matlab"
for k in $(seq 1 "$N"); do
    nohup "$MATLAB" -batch "rehash toolboxreset; generate_rd_maps('$MODE', $k, $N)" > "$LOGS/worker_$k.txt" 2>&1 &
    echo "worker $k: PID $!"
    sleep 20      # stagger start-up (licence check, memory peak)
done
wait
echo "all $MODE workers finished"
