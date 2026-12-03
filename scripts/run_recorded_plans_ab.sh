#!/bin/bash
set -eu
work=/tmp/attue-segment-2z0jq822
recording=/home/topeet/Desktop/ATTUE/runs/run_20261122_212415_a0d26f23
mkdir -p "$work/recorded-plan-results-final"
for label in old installed candidate; do
    case "$label" in
        old) project=/tmp/attue2124-sequence-C6Khp4bd/old ;;
        installed) project=/tmp/attue-2124-async-release-tbt2d63h ;;
        candidate) project=$work ;;
    esac
    env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$project" /usr/bin/python3 -B \
        "$work/scripts/replay_recorded_plans.py" "$recording" --pair-ms 28 \
        --actuator-accel-rpm-s 900 --actuator-decel-rpm-s 900 \
        --output "$work/recorded-plan-results-final/$label.json" > "$work/recorded-plan-results-final/$label.log"
done
