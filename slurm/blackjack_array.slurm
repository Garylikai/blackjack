#!/bin/bash -l
#SBATCH --job-name=blackjack
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --partition=short-96core-shared
#SBATCH --mem=6G
#SBATCH --time=01:00:00

set -euo pipefail

# Fail before doing any work if a required variable is unset or empty.
: "${BLACKJACK_PROJECT_DIR:?Set BLACKJACK_PROJECT_DIR to the repository root}"
: "${BLACKJACK_RUN_DIR:?Set BLACKJACK_RUN_DIR to the prepared run directory}"
: "${SLURM_ARRAY_TASK_ID:?This script must be launched as a Slurm array}"

# Load the same explicit modules used to create the Python environment.
# A login shell initializes the site's module command. No shell code is evaluated.
if [[ -n "${BLACKJACK_MODULES:-}" ]]; then
  if ! type module >/dev/null 2>&1; then
    echo "BLACKJACK_MODULES is set, but the module command is unavailable" >&2
    exit 2
  fi
  read -r -a requested_modules <<< "$BLACKJACK_MODULES"
  if ((${#requested_modules[@]} == 0)); then
    echo "BLACKJACK_MODULES must contain at least one module name" >&2
    exit 2
  fi
  module purge
  module load "${requested_modules[@]}"
fi

BLACKJACK_PYTHON="${BLACKJACK_PYTHON:-python}"
task_offset="${BLACKJACK_TASK_OFFSET:-0}"
if [[ ! "$task_offset" =~ ^[0-9]+$ ]]; then
  echo "BLACKJACK_TASK_OFFSET must be a nonnegative integer" >&2
  exit 2
fi
task_id=$((10#$task_offset + SLURM_ARRAY_TASK_ID))
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "$BLACKJACK_PROJECT_DIR"
"$BLACKJACK_PYTHON" -m blackjack_rl.experiments.study run-task \
  --run-dir "$BLACKJACK_RUN_DIR" \
  --task-id "$task_id"
