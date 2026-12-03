# Blackjack

Official code and data for the manuscript *Learning to Double and Split in Blackjack: A Comparison of Six Reinforcement Learning Algorithms*.

This project examines whether six reinforcement learning algorithms gain as much from adding Double and Split as blackjack basic strategy does. It contains the simulator, both experiment workflows, seed-level data, analysis, figures, and the records of two complete repeat comparisons.

**Python 3.12.9 or later in the 3.12 series** · [MIT license](LICENSE) · [Citation](CITATION.cff)

## Results and data

At the 200,000-decision budget, all six methods gained less than basic strategy on average over the 20 seeds under both dealing models. The twelve estimated differences ranged from 0.0125 to 0.0354 initial wagers per dealt round. Increasing the budget to one million decisions improved first-visit Monte Carlo’s gain in both dealing models, but it still gained less than basic strategy. For independent-draw C3 with the base observation, the 20 instrumented DQN training replays recorded 88,693 Double selections. The corresponding final evaluations recorded zero Double selections in 383,997 legal opportunities. The results describe the tested implementations and budgets.

![Change in the learner's gain when training increases from 200,000 to one million decisions. Positive values favor the longer budget.](publication/figures/budget_effect.png)

| Start here | Contents |
| --- | --- |
| [Publication data and instructions](publication/README.md) | Six primary exports, 16 primary and 27 secondary analysis CSVs, ten display datasets, and both repeat reports |
| [Every manuscript table and figure](publication/DISPLAY_SOURCES.md) | Numbers in the article and supplement mapped to the underlying files |
| [Figures](publication/figures/) | Eight main and eight supplementary figures in both PDF and PNG |
| [Primary protocol](docs/PROTOCOL.md) and [secondary experiments](followup/README.md) | Training budgets, action and observation controls, verification, and Slurm usage |
| [Reference data dictionary](results/README.md) | The frozen primary reference checked by the secondary experiment workflow |

To verify the publication files without installing the learning packages, run this command from the repository root:

```bash
python -m publication.verify
```

The comparison unit is a seed, not a second execution. The primary and secondary scientific checks passed for all 1,320 and 1,440 tasks, respectively. The repeated runs do not add independent seeds. The runtime statistics in the article come exclusively from the first execution of the revised primary and secondary experiments. The publication renderer uses the archived experiment outputs to regenerate ten derived CSVs and all 16 figures in PDF and PNG. [Reproduction instructions](publication/README.md)

## Study design

The learners are first-visit on-policy Monte Carlo control, weighted off-policy Monte Carlo control, SARSA, Q-learning, masked DQN, and MaskablePPO. In the primary experiment, each learner has a budget of 200,000 player decisions. Tabular learners finish the round in progress. All 20 public seeds, numbered `1001` through `1020`, enter each primary estimate.

| Experiment | Purpose | Design |
|:---|:---|:---|
| Expanded actions | Compare a learner's improvement with basic strategy's improvement | C1: hit/stand; C2: add double; C3: add split; independent draws and a finite six-deck shoe |
| Public running count | Measure how extra public information changes the C1 to C3 improvement | Five-level Hi-Lo count; all six learners; finite shoe; C1 and C3 |
| Paired decisions | Locate visited decisions where the alternative action changes the payoff | Both copied rounds follow basic strategy after the first action; 5,000 diagnostic rounds |
| Exact opening benchmark | Compare the learned first action with an exact optimal choice | Independent draws; optimal continuation; rational expected values |

The reference policies are random legal play, stand at 17, and basic strategy. The primary manifest contains **1,320 tasks**:

| Task type | Calculation | Tasks |
|:---|:---|---:|
| Base-observation training | 6 learners × 3 action settings × 2 dealing models × 20 seeds | 720 |
| Reference evaluations | 3 policies × 3 action settings × 2 dealing models × 20 seeds | 360 |
| Running-count training | 6 learners × 2 action settings (C1/C3) × 1 finite-shoe model × 20 seeds | 240 |
| Total | 720 + 360 + 240 | 1,320 |

The 960 learned runs each have 20 learning-curve evaluations, giving 19,200 checkpoint records. All 720 base-observation learned runs also receive the paired diagnostic. The 360 learned runs with independent draws receive the exact opening benchmark. These assessments reuse fitted policies and do not add training tasks. See [the protocol](docs/PROTOCOL.md) for their scope.

The population comparison is $\varGamma=\varDelta_B-\varDelta_L$. The code calculates its finite-simulation estimate $\widehat{\varGamma}=\widehat{\varDelta}_B-\widehat{\varDelta}_L$:

```text
delta_learner = learner_C3 - learner_C1
delta_basic   = basic_C3 - basic_C1
capital_gamma = delta_basic - delta_learner
```

Positive `capital_gamma` means the estimated improvement was larger for basic strategy than for the learner when the action set expanded from C1 to C3. All three estimates are exported. CSV names use descriptive ASCII labels. Hats distinguish their manuscript notation. Internal calculation variables use the `estimated_` prefix. [The notation guide](docs/NOTATION.md) connects manuscript symbols to code.

## 1. Install the software

The study used Python 3.12.14. The package accepts Python 3.12.9 or later within the 3.12 series. The following commands set up the CPU environment on Linux from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

The study environment records the Linux CPU build of PyTorch with the `+cpu` suffix. Use the same Python and dependency versions for preparation, execution, and analysis. The software checks use Bash. The submission scripts also require a configured Slurm cluster and the tools named in the [SeaWulf guide](docs/SEAWULF.md).

## 2. Check the software

Run the training software checks before preparing the formal study:

```bash
python scripts/verify_code.py
```

This first checks DQN/PPO model saving and reloading without training. It then runs the regression tests, Python syntax checks, linting, type checking, independent basic-strategy calculation, randomized simulator checks, short training and saved-policy replay, Bash syntax checks, and a package build. On a cluster, run this complete check on an allocated compute node. The short training runs use temporary files and small budgets. They check that the software works together and produce no manuscript estimates.

To run the regression tests alone, use `python -m pytest` from the repository root. It includes the primary tests, secondary tests, and checks on publication files. To verify the distributed results without training or installing the learning libraries, use `python -m publication.verify`.

For only the quick model save/reload check:

```bash
python scripts/smoke_workflow.py --serialization-only
```

For just the short training and replay check:

```bash
python scripts/smoke_workflow.py
```

The distinction is deliberate: these commands check the software. The commands below perform the actual study with the prescribed training and evaluation budgets. [The check guide](docs/CODE_CHECKS.md) explains each check.

## 3. Prepare and run the study

To run both experiments, follow the [complete SeaWulf workflow](followup/README.md#run-on-seawulf). Its `fresh` mode prepares and runs the primary experiment before starting the secondary tasks. Its `reuse` mode starts from a complete, verified primary run. To compare two complete executions, follow the [repeat instructions](followup/README.md#independent-repeat-and-return-package).

The commands below run the **primary experiment only**. From the repository root, set an absolute path for the primary results and use that same path throughout preparation, execution, and analysis.

```bash
export BLACKJACK_RUN_DIR=/absolute/path/to/runs/blackjack
blackjack-study plan
blackjack-study prepare --run-dir "$BLACKJACK_RUN_DIR"
blackjack-study check-setup --run-dir "$BLACKJACK_RUN_DIR"
```

Preparation creates the 1,320-task manifest and freezes the source hashes, software environment, settings, and exact opening tables. It does not train any policy. The lightweight `check-setup` command verifies the frozen setup without recalculating exact values or reading completed-task outputs. On SeaWulf, perform preparation on a compute node as shown in the cluster guide.

For SeaWulf, first run representative formal tasks to measure memory and runtime. Then use the submission helper with absolute paths:

```bash
export BLACKJACK_PYTHON="$PWD/.venv/bin/python"
export BLACKJACK_MODULES="slurm"
bash slurm/submit_blackjack.sh \
  "$PWD" \
  "$BLACKJACK_RUN_DIR"
```

The helper checks the prepared directory and submits independent tasks in arrays of 40, waits for each array to succeed, and then submits a job that verifies all results, exports the data, and creates CSV summaries and figures. Each task requests one CPU core, 6 GiB, and one hour on `short-96core-shared`. The two `.slurm` files are worker scripts used by this helper. See [the SeaWulf guide](docs/SEAWULF.md) for setup, pilots, resource requests, logs, and recovery from failures.

Alternatively, run selected formal tasks locally:

```bash
blackjack-study run-local --run-dir "$BLACKJACK_RUN_DIR" --workers 2 --tasks 0:2
```

This example runs tasks 0 and 1 in two processes. It uses the full formal budgets and is not a quick software check.

## 4. Verify and analyze completed runs

The primary SeaWulf finalization job runs these commands automatically. They can also be run manually after all formal tasks have succeeded:

```bash
blackjack-study verify --run-dir "$BLACKJACK_RUN_DIR"
blackjack-study export --run-dir "$BLACKJACK_RUN_DIR"
blackjack-analyze --run-dir "$BLACKJACK_RUN_DIR"
```

Verification checks the required artifacts, numerical records, and identities. Export creates six checked CSV input files. Analysis creates 16 CSV tables and ten figures, each as an embedded-font vector PDF and a 600-dpi PNG. It requires complete, verified input files. [The figure guide](docs/FIGURES.md) identifies the plotted quantities. [The output map](docs/OUTPUTS.md) explains the artifacts.

## Repository layout

The archive unpacks into one `blackjack/` project directory. Its top level contains the README, license, citation metadata, and dependency specifications. Folders separate shared responsibilities so all six learners use the same game, observations, evaluation, and analysis.

| Path | Purpose |
|:---|:---|
| `src/blackjack_rl/engine/` | Cards, finite shoe, action rules, settlement |
| `src/blackjack_rl/env.py` | Observations, legal masks, Gymnasium interface |
| `src/blackjack_rl/agents/` | Four tabular learners, masked DQN, PPO wrappers |
| `src/blackjack_rl/experiments/` | Conditions, seeds, references, evaluation, manifest, runner, export |
| `src/blackjack_rl/diagnostics/` | Paired decision evaluation and learned opening choices |
| `src/blackjack_rl/validation/` | Independent expected-value calculations |
| `src/blackjack_rl/analysis/` | Statistics across seeds, tables, figures |
| `followup/` | Secondary task grid, observations, training controls, analysis, tests, and Slurm controller for both experiments |
| `publication/` | Study data, scripts for the numerical CSVs and figures, source verification, and repeat records |
| `tests/`, `pytest.ini` | Primary regression tests and configuration for discovering all test suites |
| `scripts/` | Four software checks, public-result verification, and complete-run comparison |
| `slurm/` | Array worker, finalization worker, submission helper |
| `docs/` | Protocol, notation, statistics, checks, figures, outputs, cluster guide, file inventory |
| `results/` | Primary tables, figures, compressed CSV exports, and reproducibility evidence |
| `pyproject.toml`, `requirements*.txt` | Package metadata and pinned dependencies |
| `LICENSE`, `CITATION.cff` | MIT license and software citation metadata |

`src/` separates importable source from tests and documentation. Within it, `blackjack_rl/` names the Python package used by imports and the study commands. Keeping this namespace avoids exposing generic top-level modules such as `env`, `analysis`, and `experiments`.

The `__init__.py` files identify the package and its subpackages for imports and installation. A file containing only a short description is intentional. All main and appendix tables are written in the manuscript package’s `main.tex`. All supplementary tables are written in the supplement package’s `supplement.tex`. Fitted models, checkpoints, and complete raw run directories are maintained separately. The [display source map](publication/DISPLAY_SOURCES.md) identifies the data used for each table and figure.

## Reproducibility

The [primary repeat](publication/records/primary_repeat.json) matched the 1,320 task checkpoints, all 640 tabular and 320 neural fitted models, six exports, and 15 scientific tables. The [secondary repeat](publication/records/secondary_repeat.json) matched 1,440 scientific task records and all 480 newly fitted models. Elapsed time is not a scientific comparison field. Use the [published data](publication/README.md) for the timings reported in the article.

- Named streams separate cards, exploration, evaluation, and diagnostics while preserving the public seed identifiers. Each component seed is derived from the fixed study label `blackjack_random_streams`, a parent seed, the stream name, and an optional checkpoint index using SHA-256. The [random-stream protocol](docs/PROTOCOL.md#random-streams) specifies which streams use the public seed directly and which use a derived seed.
- DQN and PPO used deterministic PyTorch operations and one CPU thread on SeaWulf AMD EPYC 7643 processors. As the [PyTorch reproducibility notes](https://docs.pytorch.org/docs/2.14/notes/randomness.html) explain, deterministic settings do not guarantee identical results across platforms or software releases. Secondary preparation checks the primary scientific exports against the frozen reference and stops if they differ. To inspect the published results or redraw figures on another platform, start with [the data and rendering instructions](publication/README.md).
- Preparation freezes source hashes, dependency specifications, the software environment, the complete task grid, and exact opening tables. Matching source and software are required for execution and analysis.
- Host names and executable aliases may differ. Each task records its actual CPU model, host, software versions, scheduler identifiers, and component times. Retain scheduler logs for memory measurements and allocation details.
- Checkpoints are strict JSON written atomically. Verification rejects nonfinite values, malformed counters, inconsistent rates and diagnostics, changed model files, missing curve points, and incompatible neural settings.
- A completed task is verified before it is reused. Interrupted training restarts from the beginning. Completed tasks are preserved.
- Inference uses seeds as the independent units. Action-use measures include both chosen counts and legal-opportunity denominators. Exact opening values are never supplied to learners during training.
- Analysis records its actual environment, source hashes, input checksums, and output checksums. The finite shoe fails if exhausted during a round instead of silently reshuffling. Independent calculations check reference decisions.

## Documentation

- [Data for the article and supplement](publication/README.md) and [primary reference data](results/README.md)
- [Experimental protocol](docs/PROTOCOL.md)
- [Notation and code fields](docs/NOTATION.md)
- [Statistical analysis and assumptions](docs/STATISTICAL_ANALYSIS.md)
- [Code checks](docs/CODE_CHECKS.md)
- [Figures](docs/FIGURES.md) and [generated outputs](docs/OUTPUTS.md)
- [SeaWulf execution](docs/SEAWULF.md)
- [Complete file inventory](docs/FILE_INVENTORY.md)

## License and citation

The software uses the [MIT license](LICENSE). Portions of the [masked DQN implementation](src/blackjack_rl/agents/masked_dqn.py) are adapted from Stable-Baselines3 DQN, which uses the same license. The license file includes both the study authors' copyright notice and the upstream notice for Antonin Raffin (2019). Citation metadata are provided in [CITATION.cff](CITATION.cff).

## Contact

For questions about reproducing the results, contact [Kai Li](mailto:kai.li@stonybrook.edu).
