# SeaWulf execution

For a fresh run of both the primary and secondary experiments, or to reuse an existing primary run for the secondary experiments, use the [secondary SeaWulf instructions](../followup/README.md#run-on-seawulf).

Use shared CPU queues for this study. The neural networks have two 64-unit hidden layers, and every algorithm also spends time simulating blackjack. The formal runner uses CPU execution for DQN and PPO. This is a practical default, not a measured CPU versus GPU comparison.

The default queue is `short-96core-shared` for both tasks and finalization. Each task requests one CPU core, 6 GiB, and one hour. Finalization requests one CPU core, 16 GiB, and two hours. This queue uses the Milan CPU family. Confirm that the selected Python installation and its libraries support the target compute nodes. The 40-core shared queues remain alternatives when the same environment has been tested there. Queue waiting times vary, so no partition is guaranteed to start first.

Official guides:

- [SeaWulf](https://rci.stonybrook.edu/hpc/clusters/seawulf)
- [Queue selection](https://rci.stonybrook.edu/docs/queue-selection-guide)
- [Storage policies](https://rci.stonybrook.edu/docs/storage-layout-policies)
- [Modules](https://rci.stonybrook.edu/docs/using-modules)
- [Login-node etiquette](https://rci.stonybrook.edu/docs/login-node-etiquette)
- [Slurm arrays](https://slurm.schedmd.com/job_array.html) and [submission options](https://slurm.schedmd.com/sbatch.html)

## 1. Connect and choose storage

Connect to `milan.seawulf.stonybrook.edu` with the account assigned by SeaWulf. Use Home for source, job scripts, and the Python environment. Use Scratch for fitted models, checkpoints, diagnostic files, and analysis outputs. SeaWulf documents a 20 GB Home quota and a 20 TB Scratch quota. Home is backed up. Scratch is not backed up, and files older than 45 days are purged. The storage guide advises against installing software in Scratch.

Set two absolute directories, with the source in Home and the run in Scratch:

```bash
export BLACKJACK_PROJECT_DIR=/gpfs/home/YOUR_NETID/blackjack
export BLACKJACK_RUN_DIR=/gpfs/scratch/YOUR_NETID/blackjack_runs/formal
export BLACKJACK_PYTHON="$BLACKJACK_PROJECT_DIR/.venv/bin/python"
mkdir -p "$BLACKJACK_RUN_DIR/logs"
myquota
```

Replace `YOUR_NETID` with the actual account name. Storage paths do not establish a Slurm allocation. If no explicit account is supplied, Slurm uses the user's default association. If that association is absent or unsuitable, request an approved account association from Research Computing.

## 2. Install the pinned environment

Use Python 3.12.9 or later within the 3.12 series. The commands below fix Python at 3.12.14. The older `python/3.12.0` module falls outside the supported range. If a compatible site module is available, it may be used instead, provided the same exact Python patch and dependency versions are used throughout the study.

The following example installs a separate Python in Home using [Miniforge](https://github.com/conda-forge/miniforge). Run the installer and environment-creation commands once, with new destination directories. All paths remain outside the source package except the project virtual environment.

```bash
module purge
module load slurm
export BLACKJACK_MODULES="slurm"
mkdir -p /gpfs/home/YOUR_NETID/blackjack_installers
cd /gpfs/home/YOUR_NETID/blackjack_installers
curl -fL -o Miniforge3-Linux-x86_64.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p /gpfs/home/YOUR_NETID/blackjack_miniforge
/gpfs/home/YOUR_NETID/blackjack_miniforge/bin/conda create --yes --override-channels --channel conda-forge --prefix /gpfs/home/YOUR_NETID/blackjack_python312 python=3.12.14 pip
cd "$BLACKJACK_PROJECT_DIR"
/gpfs/home/YOUR_NETID/blackjack_python312/bin/python -m venv .venv
"$BLACKJACK_PYTHON" --version
"$BLACKJACK_PYTHON" -m pip install --upgrade pip
"$BLACKJACK_PYTHON" -m pip install --no-cache-dir "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
"$BLACKJACK_PYTHON" -m pip install --no-cache-dir -e ".[dev]"
"$BLACKJACK_PYTHON" -m pip check
module list
```

Use a fresh virtual environment. A virtual environment created by Python 3.12.0 does not change interpreter merely because another Python is loaded. Keep the installed Python directories in place because the virtual environment depends on them. These commands use absolute executable paths and do not need shell activation or `conda init`. If installation cannot access the software servers, resolve that installation issue before submitting simulation tasks.

Both workers load the modules named in `BLACKJACK_MODULES` and invoke `BLACKJACK_PYTHON`. For this Home installation, only Slurm is loaded. If using a compatible site Python module instead, include that module and any required compiler modules in the explicit list. Install the CPU PyTorch wheel first to avoid unused CUDA dependencies.

To support the isolated package-build check without compute-node internet, download its two pinned build packages to a Home directory during installation:

```bash
export BLACKJACK_BUILD_WHEELS=/gpfs/home/YOUR_NETID/blackjack_build_wheels
mkdir -p "$BLACKJACK_BUILD_WHEELS"
"$BLACKJACK_PYTHON" -m pip download --no-deps --dest "$BLACKJACK_BUILD_WHEELS" \
  "setuptools==80.9.0" "wheel==0.45.1"
```

Set `PIP_NO_INDEX=1` and `PIP_FIND_LINKS` to this absolute directory in the setup job. The build remains isolated and resolves its requirements from the downloaded wheels.

## 3. Check software and prepare on a compute node

The full software check includes training and numerical calculations. Preparation calculates exact opening values. Run both on an allocated compute node, rather than on the shared login node. Create the following setup job outside the source directory:

```bash
cat > "$BLACKJACK_RUN_DIR/logs/check-and-prepare.slurm" <<'SLURM'
#!/bin/bash -l
#SBATCH --job-name=blackjack-check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --partition=short-96core-shared
#SBATCH --mem=16G
#SBATCH --time=02:00:00
set -euo pipefail
: "${BLACKJACK_PROJECT_DIR:?Set the source directory}"
: "${BLACKJACK_RUN_DIR:?Set the run directory}"
: "${BLACKJACK_PYTHON:?Set the absolute Python executable}"
: "${BLACKJACK_MODULES:?Set the installation modules}"
read -r -a requested_modules <<< "$BLACKJACK_MODULES"
module purge
module load "${requested_modules[@]}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
if [[ -n "${BLACKJACK_BUILD_WHEELS:-}" ]]; then
  export PIP_NO_INDEX=1
  export PIP_FIND_LINKS="$BLACKJACK_BUILD_WHEELS"
fi
cd "$BLACKJACK_PROJECT_DIR"
"$BLACKJACK_PYTHON" scripts/verify_code.py
"$BLACKJACK_PYTHON" -m blackjack_rl.experiments.study prepare \
  --run-dir "$BLACKJACK_RUN_DIR"
"$BLACKJACK_PYTHON" -m blackjack_rl.experiments.study check-setup \
  --run-dir "$BLACKJACK_RUN_DIR"
SLURM
account_args=()
if [[ -n "${BLACKJACK_SLURM_ACCOUNT:-}" ]]; then
  account_args+=(--account="$BLACKJACK_SLURM_ACCOUNT")
fi
sbatch --test-only "${account_args[@]}" --export=ALL \
  --output="$BLACKJACK_RUN_DIR/logs/check-%j.out" \
  --error="$BLACKJACK_RUN_DIR/logs/check-%j.err" \
  "$BLACKJACK_RUN_DIR/logs/check-and-prepare.slurm"
```

The `--test-only` invocation validates the request without submitting a job. If it succeeds, submit the same request without `--test-only`. Inspect its log and `sacct` exit state before continuing. These setup resources are provisional. The package-build check requires access to the two pinned build packages, either through the downloaded-wheel directory above or permitted network access.

The lightweight `check-setup` command can subsequently run on the login node. It checks source and software identity, protocol settings, exact-table file checksums, and all 1,320 manifest records. It does not calculate the exact values or read completed models and diagnostics. The submission helper requires this already prepared setup.

## 4. Measure representative formal tasks

Check live partition and account limits:

```bash
sinfo -p long-96core-shared,short-96core-shared -o "%P %c %m %l"
scontrol show config
squeue -u "$USER"
```

Inspect `$BLACKJACK_RUN_DIR/protocol/tasks.csv`. Select full-budget C3 tasks covering all algorithms, both dealing models, and the count extension, plus reference evaluations. These are ordinary formal tasks, so successful artifacts are reused in the full study. To submit a selected manifest task:

```bash
export BLACKJACK_TASK_OFFSET=SELECTED_TASK_ID
sbatch "${account_args[@]}" --array=0 --export=ALL \
  --output="$BLACKJACK_RUN_DIR/logs/pilot-%A_%a.out" \
  --error="$BLACKJACK_RUN_DIR/logs/pilot-%A_%a.err" \
  "$BLACKJACK_PROJECT_DIR/slurm/blackjack_array.slurm"
```

Replace `SELECTED_TASK_ID` with the actual integer in the manifest. The initial request is one shared CPU core, 6 GiB, and one hour on `short-96core-shared`. The documented maximum for this shared queue is four hours. Save accounting, including batch-step rows:

```bash
sacct -j ACTUAL_JOB_ID \
  --format=JobID,Partition,NodeList,AllocCPUS,ReqMem,Elapsed,MaxRSS,State,ExitCode \
  > "$BLACKJACK_RUN_DIR/logs/pilot-ACTUAL_JOB_ID-accounting.txt"
```

Use measured peak memory and the slowest representative task time with a margin. Increase the request if measurements require it. For longer jobs, select an appropriate queue and confirm its current limits. Finalization's one core, 16 GiB, and two hours are also provisional. Requested time is a limit, not a runtime estimate or a completion promise. A timed-out training task starts again from the beginning because interrupted optimizer state is not resumed. Use `sacct -j ACTUAL_JOB_ID` to inspect a completed job, replacing `ACTUAL_JOB_ID` with its numeric Slurm ID. The optional `sacct --array` switch in newer Slurm documentation is unavailable in some SeaWulf installations and is not needed for this workflow.

Before the full launch, repeat selected DQN and PPO tasks in a separate run directory prepared on a compute node. Compare fitted parameters and numerical evaluation records. Do not compare wall-clock times or compressed-file timestamps. Host and module records support investigation of differences. Bitwise identity across hardware or software changes is not guaranteed.

## 5. Submit the full study

Run the lightweight submission helper in a persistent terminal session permitted by the cluster. Keep that session alive until finalization has been submitted. With the defaults, the helper waits for each of 33 arrays of 40 tasks before submitting the next. The site documents a limit of 100 queued jobs per user. Array elements can count against that limit, so allow for other jobs too.

```bash
export MAX_CONCURRENT=40
export ARRAY_TASKS_PER_JOB=40
bash "$BLACKJACK_PROJECT_DIR/slurm/submit_blackjack.sh" \
  "$BLACKJACK_PROJECT_DIR" "$BLACKJACK_RUN_DIR"
```

Each task uses one CPU core and one numerical-library thread. Forty simultaneous tasks therefore request at most 40 CPU cores and 240 GiB in aggregate. Slurm distributes them over shared nodes. They do not request 40 dedicated nodes.

| Variable | Default | Purpose |
|:---|:---|:---|
| `BLACKJACK_PYTHON` | `PROJECT_DIR/.venv/bin/python` | Absolute executable in the installed environment |
| `BLACKJACK_MODULES` | unset | Space-separated, explicitly versioned installation modules |
| `MAX_CONCURRENT` | `40` | Maximum running elements in the current array |
| `ARRAY_TASKS_PER_JOB` | `40` | Manifest tasks submitted before waiting |
| `BLACKJACK_ARRAY_PARTITION` | `short-96core-shared` | Training and evaluation queue |
| `BLACKJACK_ARRAY_TIME` | `01:00:00` | Per-task walltime limit |
| `BLACKJACK_ARRAY_MEM` | `6G` | Per-task memory request |
| `BLACKJACK_FINAL_PARTITION` | `short-96core-shared` | Finalization queue |
| `BLACKJACK_FINAL_TIME` | `02:00:00` | Finalization walltime limit |
| `BLACKJACK_FINAL_MEM` | `16G` | Finalization memory request |
| `BLACKJACK_SLURM_ACCOUNT` | unset | Assigned account, if the default is unsuitable |

Resource changes use these variables and do not require editing the frozen source. The helper records submission IDs and requests in `logs/submissions.txt` and retains each array's raw ID in an offset file.

## 6. Verify, recover, and archive

The finalization worker verifies every task, exports six analysis inputs, and generates tables and figures. It has an `afterok` dependency on the last array, and the helper has already waited for every preceding array to succeed. Any failed array stops further submissions.

If the terminal disconnects, the Slurm jobs already accepted may still run. Check recorded job IDs and `squeue` before restarting the helper. Do not launch overlapping jobs for the same run directory. After the previous jobs have stopped and the failure cause is resolved, rerun the helper. It validates and reuses completed tasks. Corrupt artifacts cause an error rather than an automatic overwrite.

If only resources need adjustment, retain the run directory and accounting logs. If tracked code or dependencies change after any task has produced artifacts, prepare a new run directory. On an allocated compute node, you can replace an unused preparation with `"$BLACKJACK_PYTHON" -m blackjack_rl.experiments.study prepare --run-dir "$BLACKJACK_RUN_DIR" --replace`. Never replace frozen source beneath active jobs.

For manual finalization after all tasks complete, submit `slurm/blackjack_finalize.slurm` as a compute job with the same environment and log options. Full verification and analysis should not be run on the login node.

Archive the entire run to durable storage before Scratch's purge deadline. Keep a separate copy of the source and small final tables, figures, and manifests. Scratch and project storage are not backups.

## Scheduler files

`blackjack_array.slurm` runs one manifest task. It adds `BLACKJACK_TASK_OFFSET` to Slurm's `SLURM_ARRAY_TASK_ID` to identify that task. `blackjack_finalize.slurm` verifies, exports, and analyzes completed outputs. `submit_blackjack.sh` checks the prepared setup, submits small arrays, waits for success, and schedules finalization. Run the helper with `bash`. Submit workers through `sbatch`.

The worker statements `: "${VARIABLE:?message}"` stop execution when a required variable is unset or empty. `:` is Bash's no-operation command. The expansion performs the validation. `set -euo pipefail` makes failures and unset variables stop the worker. Module-load failures also stop it before Python starts.
