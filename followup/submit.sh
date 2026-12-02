#!/usr/bin/env bash
# Submit from a persistent login-shell session. Only one group of tasks is queued at a time.
set -euo pipefail
if [[ $# != 3 || ( "$1" != "fresh" && "$1" != "reuse" ) || "$2" != /* || "$3" != /* ]]; then
  echo "Usage: bash followup/submit.sh fresh|reuse ABSOLUTE_PRIMARY_DIR ABSOLUTE_FOLLOWUP_DIR" >&2
  exit 2
fi
mode="$1"
export BLACKJACK_PROJECT_DIR
BLACKJACK_PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd -P)"
export BLACKJACK_PRIMARY_RUN BLACKJACK_FOLLOWUP_RUN
BLACKJACK_PRIMARY_RUN="$(realpath -m "$2")"
BLACKJACK_FOLLOWUP_RUN="$(realpath -m "$3")"
export BLACKJACK_PYTHON="${BLACKJACK_PYTHON:-$BLACKJACK_PROJECT_DIR/.venv/bin/python}"
: "${BLACKJACK_SLURM_ACCOUNT:?Set the authorized Slurm project account}"
export BLACKJACK_SLURM_ACCOUNT
if [[ "$BLACKJACK_PYTHON" != /* || ! -x "$BLACKJACK_PYTHON" ]]; then echo "Set BLACKJACK_PYTHON to the absolute working interpreter" >&2; exit 2; fi
primary="$BLACKJACK_PRIMARY_RUN"; run="$BLACKJACK_FOLLOWUP_RUN"
contains_path() { [[ "$1" == / || "$2/" == "$1/"* ]]; }
if contains_path "$primary" "$run" || contains_path "$run" "$primary" ||
   contains_path "$BLACKJACK_PROJECT_DIR" "$primary" || contains_path "$primary" "$BLACKJACK_PROJECT_DIR" ||
   contains_path "$BLACKJACK_PROJECT_DIR" "$run" || contains_path "$run" "$BLACKJACK_PROJECT_DIR"; then
  echo "Use separate run directories outside the source checkout" >&2; exit 2
fi
if [[ "$mode" == reuse && ( ! -f "$primary/exports/export_manifest.json" || ! -f "$primary/analysis/analysis_manifest.json" ) ]]; then
  echo "A completed primary run with its analysis is required for reuse" >&2; exit 2
fi
if [[ -d "$run" ]]; then
  if [[ -f "$run/.followup-input" ]]; then
    if [[ "$(cat "$run/.followup-input")" != "$primary" ]]; then
      echo "This secondary directory belongs to a different primary run" >&2; exit 2
    fi
  elif [[ -n "$(find "$run" -mindepth 1 -maxdepth 1 ! -name logs -print -quit)" ]]; then
    echo "Refusing to write into an unrelated secondary directory" >&2; exit 2
  fi
fi
partition="${BLACKJACK_ARRAY_PARTITION:-short-96core-shared}"
group="${ARRAY_TASKS_PER_JOB:-40}"; concurrency="${MAX_CONCURRENT:-40}"
for n in "$group" "$concurrency"; do
  [[ "$n" =~ ^[1-9][0-9]*$ && "$n" -le 40 ]] || { echo "Use an array size and concurrency between 1 and 40" >&2; exit 2; }
done
if [[ "$mode" == fresh && -e "$primary" ]]; then
  if [[ ! -f "$primary/.followup-owner" || "$(cat "$primary/.followup-owner")" != "$run" ]]; then
    echo "Refusing to write to an existing primary directory. Use reuse or a new path." >&2; exit 2
  fi
fi
mkdir -p "$run/logs"
exec 9>"$run/logs/submission.lock"
flock -n 9 || { echo "A submission controller is already active for this run" >&2; exit 2; }
if [[ ! -f "$run/.followup-input" ]]; then
  printf '%s\n' "$primary" > "$run/.followup-input"
fi
unset BLACKJACK_TASK_OFFSET BLACKJACK_PILOT_OFFSET
if [[ "$mode" == fresh && ! -e "$primary" ]]; then
  mkdir -p "$(dirname "$primary")"
  mkdir "$primary"
  printf '%s\n' "$run" > "$primary/.followup-owner"
fi
cd "$BLACKJACK_PROJECT_DIR"
export PYTHONPATH="$BLACKJACK_PROJECT_DIR/src:$BLACKJACK_PROJECT_DIR" PYTHONDONTWRITEBYTECODE=1
submit() {
  local stage="$1" time="$2" mem="$3"
  local log_id='%j'
  case "$stage" in primary-task|pilot|task) log_id='%A_%a' ;; esac
  shift 3
  echo "Submitting $stage: offset=${BLACKJACK_PILOT_OFFSET:-${BLACKJACK_TASK_OFFSET:-0}} $*"
  sbatch --wait --parsable --account="$BLACKJACK_SLURM_ACCOUNT" --partition="$partition" \
    --job-name="blackjack-$stage" --time="$time" --mem="$mem" --export=ALL \
    --output="$run/logs/$stage-$log_id.out" --error="$run/logs/$stage-$log_id.err" \
    "$@" followup/job.slurm "$stage" | tee -a "$run/logs/job-ids.txt"
}
arrays() {
  local stage="$1" count="$2" time="$3" offset length
  for ((offset=0; offset<count; offset+=group)); do
    length=$((count-offset)); if ((length>group)); then length=$group; fi
    export BLACKJACK_TASK_OFFSET="$offset"
    submit "$stage" "$time" 6G --array="0-$((length-1))%$concurrency"
  done
  unset BLACKJACK_TASK_OFFSET
}
submit preflight 01:00:00 8G
if [[ "$mode" == fresh && -f "$primary/analysis/analysis_manifest.json" && -f "$primary/exports/export_manifest.json" ]]; then
  echo "Primary analysis already exists. Preparation will verify its inputs and outputs."
elif [[ "$mode" == fresh ]]; then
  submit primary-prepare 01:00:00 8G
  count=$(wc -l < "$primary/protocol/tasks.jsonl")
  [[ "$count" -eq 1320 ]] || { echo "Unexpected primary task count" >&2; exit 1; }
  arrays primary-task "$count" "${BLACKJACK_PRIMARY_TIME:-01:00:00}"
  submit primary-finalize 02:00:00 16G
fi
submit prepare 01:00:00 8G
count=$("$BLACKJACK_PYTHON" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$run/tasks.json")
[[ "$count" -eq 1440 ]] || { echo "Unexpected follow-up task count" >&2; exit 1; }
for ((offset=0; offset<6; offset+=group)); do
  length=$((6-offset)); if ((length>group)); then length=$group; fi
  limit=$concurrency; if ((limit>length)); then limit=$length; fi
  export BLACKJACK_PILOT_OFFSET="$offset"
  submit pilot "${BLACKJACK_FOLLOWUP_TIME:-02:00:00}" 6G --array="0-$((length-1))%$limit"
done
unset BLACKJACK_PILOT_OFFSET
arrays task "$count" "${BLACKJACK_FOLLOWUP_TIME:-02:00:00}"
submit finalize 04:00:00 16G
test -s "$run/analysis/complete.json"
echo "Verified follow-up results: $run/analysis/complete.json"
