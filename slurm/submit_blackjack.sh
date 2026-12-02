#!/bin/bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 ABSOLUTE_PROJECT_DIR ABSOLUTE_RUN_DIR" >&2
  exit 2
fi

project_dir="$1"
run_dir="$2"
python_executable="${BLACKJACK_PYTHON:-$project_dir/.venv/bin/python}"
max_concurrent="${MAX_CONCURRENT:-40}"
array_tasks="${ARRAY_TASKS_PER_JOB:-40}"
array_partition="${BLACKJACK_ARRAY_PARTITION:-short-96core-shared}"
array_time="${BLACKJACK_ARRAY_TIME:-01:00:00}"
array_mem="${BLACKJACK_ARRAY_MEM:-6G}"
final_partition="${BLACKJACK_FINAL_PARTITION:-short-96core-shared}"
final_time="${BLACKJACK_FINAL_TIME:-02:00:00}"
final_mem="${BLACKJACK_FINAL_MEM:-16G}"

if [[ "$project_dir" != /* || "$run_dir" != /* || "$python_executable" != /* ]]; then
  echo "project, run, and Python executable paths must be absolute" >&2
  exit 2
fi
if [[ ! -d "$project_dir" || ! -x "$python_executable" ]]; then
  echo "project directory or runnable Python executable is missing" >&2
  exit 2
fi
for value in "$max_concurrent" "$array_tasks"; do
  if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
    echo "MAX_CONCURRENT and ARRAY_TASKS_PER_JOB must be positive integers" >&2
    exit 2
  fi
done

export BLACKJACK_PROJECT_DIR="$project_dir"
export BLACKJACK_RUN_DIR="$run_dir"
export BLACKJACK_PYTHON="$python_executable"
account_args=()
if [[ -n "${BLACKJACK_SLURM_ACCOUNT:-}" ]]; then
  account_args+=(--account="$BLACKJACK_SLURM_ACCOUNT")
fi

cd "$project_dir"
# Preparation calculates exact opening values and belongs on a compute node.
# Only the lightweight frozen-setup check runs in this submission process.
"$python_executable" -m blackjack_rl.experiments.study check-setup --run-dir "$run_dir"
mkdir -p "$run_dir/logs"
task_count=$(wc -l < "$run_dir/protocol/tasks.jsonl")
if ((task_count < 1)); then
  echo "prepared task manifest is empty" >&2
  exit 2
fi

# Independent tasks are submitted in small arrays. Waiting avoids exceeding
# SeaWulf's documented queued-job limit.
# Run this lightweight submitter in a persistent terminal session.
previous_job=""
for ((offset = 0; offset < task_count; offset += array_tasks)); do
  remaining=$((task_count - offset))
  chunk_size="$array_tasks"
  if ((remaining < chunk_size)); then
    chunk_size="$remaining"
  fi
  export BLACKJACK_TASK_OFFSET="$offset"
  submission_file="$run_dir/logs/submission-offset-$offset.txt"
  echo "submitting manifest tasks $offset-$((offset + chunk_size - 1)); waiting for completion"
  submission_status=0
  sbatch --wait --parsable "${account_args[@]}" \
    --partition="$array_partition" --time="$array_time" --mem="$array_mem" \
    --array="0-$((chunk_size - 1))%$max_concurrent" \
    --output="$run_dir/logs/array-%A_%a.out" \
    --error="$run_dir/logs/array-%A_%a.err" --export=ALL \
    slurm/blackjack_array.slurm | tee "$submission_file" || submission_status=$?
  read -r submission < "$submission_file"
  previous_job="${submission%%;*}"
  if [[ ! "$previous_job" =~ ^[0-9]+$ ]]; then
    echo "sbatch returned an unexpected job identifier: $submission" >&2
    exit 1
  fi
  printf 'array_job=%s offset=%s tasks=%s concurrency=%s partition=%s time=%s mem=%s\n' \
    "$previous_job" "$offset" "$chunk_size" \
    "$max_concurrent" "$array_partition" "$array_time" "$array_mem" \
    >> "$run_dir/logs/submissions.txt"
  echo "array job: $previous_job (manifest tasks $offset-$((offset + chunk_size - 1)))"
  if ((submission_status != 0)); then
    echo "array failed; inspect its logs and rerun this helper after resolving the cause" >&2
    exit "$submission_status"
  fi
done

final_submission=$(sbatch --parsable "${account_args[@]}" \
  --dependency="afterok:$previous_job" \
  --partition="$final_partition" --time="$final_time" --mem="$final_mem" \
  --output="$run_dir/logs/finalize-%j.out" \
  --error="$run_dir/logs/finalize-%j.err" --export=ALL \
  slurm/blackjack_finalize.slurm)
final_job="${final_submission%%;*}"
if [[ ! "$final_job" =~ ^[0-9]+$ ]]; then
  echo "sbatch returned an unexpected job identifier: $final_submission" >&2
  exit 1
fi
printf 'final_job=%s dependency=%s partition=%s time=%s mem=%s\n' \
  "$final_job" "$previous_job" "$final_partition" \
  "$final_time" "$final_mem" >> "$run_dir/logs/submissions.txt"
echo "finalization job: $final_job"
