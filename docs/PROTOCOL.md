# Prespecified protocol

For the secondary training budgets, observation and exploration controls, see the [secondary design and workflow](../followup/README.md). These experiments use the same public seeds and are not additional primary tests.


## Primary experiment

The primary analysis uses all 20 seeds, numbered 1001 through 1020. Each learned run has a budget of 200,000 player decisions. The protocol schedules a 2,000-round evaluation every 10,000 decisions. DQN evaluates at the scheduled count, tabular methods finish the current round, and PPO evaluates at the first completed 1,600-decision rollout at or after that count. The records give both the scheduled and actual counts. Training and evaluation use separate card streams. Methods with the same public seed and scheduled checkpoint share the checkpoint evaluation seed. Final evaluations use 20,000 rounds and match the evaluation seed across learners and reference policies. DQN decreases epsilon from 1.00 to 0.05 over the first 20,000 decisions.

The crossed main design contains:

- 20 seeds.
- 2 dealing models.
- 3 action settings.
- 6 learned methods and 3 reference policies.

The learned main tasks number 6 learners × 3 action settings × 2 dealing models × 20 seeds = 720. The reference tasks number 3 policies × 3 action settings × 2 dealing models × 20 seeds = 360. Together these give 1,080 main tasks. The 720 learned main tasks also receive a 5,000-round decision diagnostic. Diagnostic decisions and state cells are not treated as independent replicates. They are summarized within seed first.

Each of the 360 learned infinite-deck runs also receives an exact first-action benchmark. The benchmark covers 260 distinct observable opening states in C1, 260 in C2, and 330 in C3. It evaluates the learned first action and then uses exact optimal continuation. It is therefore an initial-decision benchmark, not a measure of whole-policy regret.

## Running-count extension

The primary run includes a prespecified running-count extension. It compares C1 with C3 in the finite six-deck shoe. Its 6 learners × 2 action settings × 1 finite-shoe dealing model × 20 seeds give 240 training tasks. The feature is the public Hi-Lo running count, not the true count. The dealer hole card is excluded until it is revealed. The simulator reveals it at every round settlement, including when all player hands bust. The count is mapped to five levels:

| Level | Running count |
|---:|:---|
| 0 | at most -6 |
| 1 | -5 through -2 |
| 2 | -1 through 1 |
| 3 | 2 through 5 |
| 4 | at least 6 |

Tabular methods append the level as an integer. DQN and PPO append the same ordered level scaled to `-1, -0.5, 0, 0.5, 1`. Thus the algorithms receive the same information. The representation differs only in the routine scaling needed by the function-approximation input.

## Rules and reward

The dealer stands on soft 17. An unsplit two-card natural blackjack pays 3:2. Double after split is allowed. At most three splits are allowed. Resplitting aces and hitting split aces are disabled. Surrender and insurance are disabled in C1, C2, and C3.

The training budget counts player decisions. The run records also count all completed training rounds in `actual_training_episodes`, those with at least one player decision in `decision_training_episodes`, and those settled automatically in `auto_resolved_training_rounds`. In a round with player decisions, intermediate rewards are zero and the terminal reward is the total net payout across the player’s hands. Final evaluations, checkpoint evaluations and paired diagnostics include every dealt round, including those that settle before the player acts. All six algorithms use a discount factor of 1.

The base observation contains the player total, dealer upcard, soft-hand indicator, legal-action indicators, split-ace indicator, two-card indicator, and raised-bet indicator. The count extension appends only the five-level public count described above.

The simulator also implements surrender and insurance so that the engine can support later rule studies and corresponding unit tests. The default rule object disables insurance, surrender, and late surrender. Late surrender requires both `allow_surrender=True` and `late_surrender=True`; insurance requires `allow_insurance=True`. When insurance is enabled and the dealer shows an ace, the player chooses whether to take insurance before either natural blackjack is settled. This also applies when the dealer does not peek. Late surrender returns half the original wager only when the dealer does not have blackjack. If a dealer natural is revealed without a prior peek, the player loses the full original wager. Insurance is settled separately. The extension tests enable these explicitly. These actions add no formal study conditions or reported outcomes.

## Random streams

The public seed identifies one matched replicate. The field `random_streams.description` in the [archived primary protocol](../publication/records/primary_protocol.json) names this seed as the root of the derivation. The immediate parent depends on the stream. The function `derive_seed` uses SHA-256 to map the fixed study label `blackjack_random_streams` (stored in `RANDOM_STREAM_NAMESPACE`), a parent seed, a stream name, and an optional checkpoint index to an integer seed. Training cards, algorithm randomness, final evaluation, and decision diagnostics use the public seed as their parent. Each learning-curve evaluation also uses the public seed and includes the scheduled decision count as its checkpoint index.

Within a final or checkpoint evaluation, the policy and reference streams use that evaluation’s seed as their parent. Within a decision diagnostic, the policy, reference, and branch streams use the diagnostic seed as their parent. For example, public seed `1001` and the stream name `terminal_evaluation` yield `601151442`. Using `601151442` with the stream name `evaluation_policy` then yields `4130083338`. The prepared protocol checks the derived seeds for unintended collisions.

The same terminal-evaluation seed is used for methods that share a run seed. This creates a matched design. Different actions can make finite-shoe paths diverge, so matching does not imply identical realized cards after divergence.

## Reference-policy validation

`scripts/audit_reference_policy.py` computes expected payoffs for independent draws with floating-point arithmetic and cached continuation values. This calculation is separate from the simulation engine. It conditions on a failed dealer peek when the upcard is an ace or a ten-valued card. It checks all 880 non-pair initial-hand decisions covered by C1 and the hit/stand/double portion of C2 and C3, with a numerical comparison tolerance of 1e-12 return units. Split decisions are tested against the explicit reference table and simulator scenarios but are not labeled as part of this non-pair oracle calculation.

The separate opening-action calculation uses dynamic programming and exact rational arithmetic. Known independent-draw card probabilities and cached continuation values make this restricted calculation feasible. It includes pair splitting in C3 and preserves the shared three-split limit, double after split, and the restriction on split aces. The primary benchmark compares each fitted policy’s first action with an exact maximizing action. The secondary opening audit also checks the reference policy against the maximizing actions in all 850 independent-draw openings.

## Action opportunities

Every final and checkpoint evaluation records how many decisions made double and split legal. For each action, the code exports the number chosen, the number of legal opportunities, the raw fraction of all decisions, and the fraction of legal opportunities at which the action was chosen. The main action-use summary includes C2 Double, C3 Double, and C3 Split. Seed-level ratios are summarized across the 20 seeds. Counts are not pooled across seeds for uncertainty calculations.

## Formal task count

| Component | Tasks |
|:---|---:|
| Base-observation main experiment | 1,080 |
| Running-count extension | 240 |
| Total | 1,320 |
| Learned runs | 960 |
| Reference-policy runs | 360 |

Every primary estimate uses all 20 seeds directly. Scheduler job IDs, software versions, source hashes, hardware records, and logs support investigation of execution problems. Seed-level outputs are retained for inspection of individual runs.

## Scientific role of each simulation

| Simulation | Role in the study | Status |
|:---|:---|:---|
| 20,000-round final evaluations | Estimate policy performance and primary contrasts | Required |
| Checkpoint evaluations scheduled every 10,000 decisions | Show learning behavior and whether performance stabilizes within the budget | Required |
| 5,000-round decision diagnostics for the 720 base-observation learned runs | Describe agreement, error types, and payoff differences relative to basic strategy | Required |
| Exact infinite-deck opening benchmark | Isolate the quality of the learned first action | Required for all 360 learned independent-draw fits. Reported in the supplement |
| Finite-shoe running-count experiment | Test whether one public card-count variable changes the C1-to-C3 response | Secondary analysis |

## Interpretation of the policy diagnostics

The paired diagnostic copies the full current engine twice, including its random-generator state and remaining ordered shoe. It fixes basic strategy as the continuation in both copied rounds. Its signed difference is the payoff after the basic strategy action minus the payoff after the learned action. The per-round denominator includes all dealt diagnostic rounds. Under independent draws, summing the signed differences within each round and averaging over all 5,000 dealt diagnostic rounds estimates the basic-strategy return minus the learned-policy return per round. For the finite shoe, it describes only the current round at states reached by the learner. It does not decompose the complete-policy return gap across successive rounds and does not evaluate the count-observation runs. Rare cells must be accompanied by their visit and disagreement counts.

The exact opening calculation fixes optimal continuation instead. Its values are computed once and reused for all fitted infinite-deck policies. Optimal continuation can use all publicly known player hands and the remaining split allowance, whereas the fitted learner sees its compressed observation. The learned policy supplies only the first action. Training never uses the reference tables. The weighted gap is exact conditional on a fitted policy and the stated rules; variation across the 20 training seeds still remains.

The primary comparison measures performance at 200,000 decisions. The [secondary experiment](../followup/README.md) trained first-visit Monte Carlo, DQN, and PPO for one million decisions with the base observation. It covered C1 and C3 under both dealing models for all 20 seeds, giving 240 longer fits. Its budget comparisons apply to these three methods and two budgets. Convergence remains an open question.

## Evaluation and execution details

Tabular final evaluation compares only legal entries with at least one learning update. If none exists, it uses the recorded threshold-17 fallback. Estimates within `1e-8 + 1e-5 * abs(Q_max)` of the maximum are ties. Evaluation chooses the smallest tied action index. Training includes all legal entries. On-policy MC and the TD methods break ties randomly; off-policy MC uses the smallest tied index for its deterministic greedy target. DQN and PPO use deterministic action selection for evaluation and run on CPU in the formal runner. Training sets one PyTorch CPU thread and enables strict `torch.use_deterministic_algorithms(True, warn_only=False)`. Both wrappers record the actual training device, thread count, and deterministic settings. Formal verification rejects neural records that do not match these settings. Seeds and deterministic operations support repeatability within a fixed software and hardware environment. Identical results across environments are not guaranteed. The execution guide describes cluster repetition checks.

The stable identifiers `action_observability`, `seed_level_analysis`, and `paired_decision_payoffs` describe the experiment, analysis, and diagnostic. They are descriptive labels. Source and artifact hashes identify the actual implementation and files. The descriptive `record_format` field identifies a training checkpoint, study protocol, or exact opening-value table. Readers reject records with an incompatible format identifier. For a new execution, prepare a run directory before running any tasks.

All 1,320 primary tasks record execution hardware, software versions and Slurm environment fields. Only the 960 learned tasks train a model and record its digest in `model_artifact_sha256`. Verification checks training budgets, evaluation seeds and sizes, checkpoint schedules, legality, and model hashes. Analysis rechecks the exported input hashes and the frozen source, direct dependencies, Python version, and exact opening tables. Repeating preparation on a compatible host preserves the original preparation record. Platform details, executable aliases, and unrelated installed tools may differ, while each task records its actual execution environment. See [the SeaWulf guide](SEAWULF.md) for current queue choices and the resource pilot. Scheduling chunks never enter the analysis.
