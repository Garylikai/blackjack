#!/bin/bash -l
#SBATCH --job-name=blackjack-followup
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --partition=short-96core-shared
#SBATCH --mem=6G
#SBATCH --time=02:00:00
set -euo pipefail
: "${BLACKJACK_PROJECT_DIR:?absolute checkout path required}"
: "${BLACKJACK_PYTHON:?absolute Python interpreter required}"
: "${BLACKJACK_PRIMARY_RUN:?original run directory required}"
: "${BLACKJACK_FOLLOWUP_RUN:?follow-up run directory required}"
if [[ -n "${BLACKJACK_MODULES:-}" ]]; then
  read -r -a mods <<< "$BLACKJACK_MODULES"
  module purge
  module load "${mods[@]}"
fi
cd "$BLACKJACK_PROJECT_DIR"
export PYTHONPATH="$BLACKJACK_PROJECT_DIR/src:$BLACKJACK_PROJECT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR
MPLCONFIGDIR=$(mktemp -d "${TMPDIR:-/tmp}/blackjack-mpl.XXXXXXXX")
trap 'rm -rf -- "$MPLCONFIGDIR"' EXIT
py="$BLACKJACK_PYTHON"
primary="$BLACKJACK_PRIMARY_RUN"
run="$BLACKJACK_FOLLOWUP_RUN"
case "${1:-}" in
  preflight)
    "$py" -m followup.preflight
    "$py" scripts/verify_results.py
    "$py" -W error -m pytest -q -p no:cacheprovider tests followup/test_followup.py
    ;;
  primary-prepare) "$py" -m blackjack_rl.experiments.study prepare --run-dir "$primary" ;;
  primary-task) "$py" -m blackjack_rl.experiments.study run-task --run-dir "$primary" --task-id "$((10#${BLACKJACK_TASK_OFFSET:?} + 10#${SLURM_ARRAY_TASK_ID:?}))" ;;
  primary-finalize)
    "$py" -m blackjack_rl.experiments.study verify --run-dir "$primary"
    "$py" -m blackjack_rl.experiments.study export --run-dir "$primary"
    "$py" -m blackjack_rl.analysis.study --run-dir "$primary"
    ;;
  prepare) "$py" -m followup prepare --primary "$primary" --run "$run" ;;
  pilot)
    pilots=$("$py" -m followup pilot-indices)
    read -r -a indices <<< "$pilots"
    index=$((10#${BLACKJACK_PILOT_OFFSET:?} + 10#${SLURM_ARRAY_TASK_ID:?}))
    [[ ${#indices[@]} == 6 && $index -lt 6 ]]
    "$py" -m followup run-task --run "$run" --index "${indices[$index]}"
    ;;
  task) "$py" -m followup run-task --run "$run" --index "$((10#${BLACKJACK_TASK_OFFSET:?} + 10#${SLURM_ARRAY_TASK_ID:?}))" ;;
  finalize) "$py" -m followup finalize --run "$run" ;;
  compare)
    : "${BLACKJACK_REPEAT_RUN:?second follow-up directory required}"
    : "${BLACKJACK_COMPARISON_REPORT:?new report path required}"
    "$py" -m followup compare --run "$run" --repeat "$BLACKJACK_REPEAT_RUN" --report "$BLACKJACK_COMPARISON_REPORT"
    ;;
  *) echo "Unknown job stage: ${1:-missing}" >&2; exit 2 ;;
esac
