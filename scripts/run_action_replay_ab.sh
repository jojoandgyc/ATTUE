#!/bin/bash
# Offline only. Run only after the source versions have been frozen and CPU slot released.
set -eu
work=/tmp/attue-segment-2z0jq822
recording=/home/topeet/Desktop/ATTUE/runs/run_20261122_212415_a0d26f23
mkdir -p "$work/action-replay-results"
for label in old installed candidate; do
    case "$label" in
        old) project=/tmp/attue2124-sequence-C6Khp4bd/old ;;
        installed) project=/tmp/attue-2124-async-release-tbt2d63h ;;
        candidate) project=$work ;;
    esac
    env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$project" /usr/bin/python3 -B \
        "$work/scripts/replay_action_lifecycle.py" "$recording" --input-mode sparse \
        --actuator-accel-rpm-s 900 --actuator-decel-rpm-s 900 \
        --output "$work/action-replay-results/$label-sparse.json" > "$work/action-replay-results/$label-sparse.log"
done
