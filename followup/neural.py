"""Masked neural training and probes of fixed opening hands."""

import numpy as np

from blackjack_rl.agents.deep import (
    SB3BlackjackAgent,
    _callback,
    _configure_neural_runtime,
)
from blackjack_rl.agents.masked_dqn import MaskedDQN
from blackjack_rl.env import (
    ID_TO_ACTION,
    BlackjackGymEnv,
    action_mask_from_snapshot,
    encode_snapshot,
)
from blackjack_rl.experiments.conditions import deck_config, get_condition
from blackjack_rl.validation.opening_oracle import opening_snapshot

from .design import CONDITIONS, PROBES
from .observations import Exposure


class MonitoredDQN(MaskedDQN):
    """Identify the branch that selected an action without making an extra random draw."""

    last_selection: str

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        if self.num_timesteps < learning_starts:
            self.last_selection = "uniform_warmup"
            return super()._sample_action(learning_starts, action_noise, n_envs)

        # Only the greedy branch evaluates the Q-network during action selection.
        self.last_selection = "epsilon_random"

        def record_greedy(module, inputs):
            self.last_selection = "greedy"

        hook = self.q_net.register_forward_pre_hook(record_greedy)
        try:
            return super()._sample_action(learning_starts, action_noise, n_envs)
        finally:
            hook.remove()


class RecordingEnv(BlackjackGymEnv):
    def __init__(self, *, exposure, feature, **kwargs):
        self.exposure, self.feature = exposure, feature
        self.dqn: MonitoredDQN | None = None
        super().__init__(**kwargs)

    def step(self, action):
        # Record the choice before settlement or an automatic reset changes the observation.
        source = self.dqn.last_selection if self.dqn is not None else "ppo_sample"
        self.exposure.add(self._snapshot, int(action), self.feature, source=source)
        return super().step(action)


def fit_neural(
    task, budget, *, rollout=1600, checkpoint_interval=10_000, curve_rounds=0
):
    from sb3_contrib import MaskablePPO

    _configure_neural_runtime()
    rules = get_condition(CONDITIONS[task.condition]).rules
    cls, kwargs = deck_config(task.deck)
    count = task.feature == "count"
    trace = Exposure()
    env = RecordingEnv(
        rules=rules,
        engine_cls=cls,
        engine_kwargs=kwargs,
        seed=task.streams["cards"],
        observe_count=count,
        exposure=trace,
        feature=task.feature,
    )
    cb = _callback(
        agent_name=task.agent,
        rules=rules,
        engine_cls=cls,
        engine_kwargs=kwargs,
        training_env=env,
        seed=task.seed,
        checkpoint_interval=checkpoint_interval,
        checkpoint_dir=None,
        curve_eval_episodes=curve_rounds,
    )
    options = dict(gamma=1.0, seed=task.streams["algorithm"], device="cpu", verbose=0)
    model: MonitoredDQN | MaskablePPO
    if task.agent == "dqn":
        decay = min(budget, 100_000 if task.arm == "slower_dqn_exploration" else 20_000)
        model = MonitoredDQN(
            "MlpPolicy",
            env,
            hit_split_aces=rules.hit_split_aces,
            exploration_fraction=decay / budget,
            **options,
        )
        env.dqn = model
    else:
        if budget % rollout:
            raise ValueError("PPO budget must end on a complete rollout")
        model = MaskablePPO(
            "MlpPolicy",
            env,
            n_steps=rollout,
            ent_coef=0.01 if task.arm == "ppo_entropy" else 0.0,
            **options,
        )
    optimizer_steps = 0

    def record_step(optimizer, args, kwargs):
        nonlocal optimizer_steps
        optimizer_steps += 1

    hook = model.policy.optimizer.register_step_post_hook(record_step)
    envs = model.get_env()
    if envs is None:
        raise RuntimeError("neural training requires the seeded environment")
    envs.seed(task.streams["cards"])
    try:
        model.learn(total_timesteps=budget, callback=cb)
    finally:
        hook.remove()
        env.dqn = None
    if (
        model.num_timesteps != budget
        or trace.total != budget
        or env.illegal_action_count
    ):
        raise RuntimeError(
            "neural training decision count or action legality check failed"
        )
    fitted = SB3BlackjackAgent(
        name=task.agent,
        model=model,
        rules=rules,
        observe_count=count,
        metadata={"optimizer_steps": optimizer_steps},
    )
    trace.history = [
        dict(
            checkpoint_decisions=r["checkpoint_decisions"],
            actual_training_decisions=r["actual_training_decisions"],
            **{k: v for k, v in r.items() if k.startswith("independent_")},
        )
        for r in cb.history
        if "independent_eval_seed" in r
    ]
    return (
        fitted,
        trace,
        dict(
            actual_transitions=trace.total,
            actual_training_episodes=env.completed_rounds,
            decision_training_episodes=env.completed_rounds - env.auto_resolved_rounds,
            auto_resolved_training_rounds=env.auto_resolved_rounds,
        ),
    )


def check_original_model(task, model, path):
    from sb3_contrib import MaskablePPO

    saved = (MaskedDQN if task.agent == "dqn" else MaskablePPO).load(
        str(path), device="cpu"
    )
    from scripts.compare_blackjack_runs import exact_torch_equal

    exact_torch_equal(
        saved.policy.state_dict(), model.policy.state_dict(), "instrumented policy"
    )
    exact_torch_equal(
        saved.policy.optimizer.state_dict(),
        model.policy.optimizer.state_dict(),
        "instrumented optimizer",
    )


def probe(task, fitted):
    import torch

    rows = []
    for label, (first, second, dealer) in PROBES.items():
        snap = opening_snapshot(first, second, dealer, CONDITIONS[task.condition])
        mask = action_mask_from_snapshot(snap)
        for bucket in range(5) if fitted.observe_count else (None,):
            if bucket is not None:
                snap["count_bucket"] = bucket
            obs = encode_snapshot(snap, observe_count=fitted.observe_count)
            policy = fitted.model.policy
            tensor, _ = policy.obs_to_tensor(obs)
            with torch.no_grad():
                if task.agent == "dqn":
                    scores = fitted.model.q_net(tensor).detach().cpu().numpy()[0]
                    kind = "q_value"
                else:
                    dist = policy.get_distribution(
                        tensor, action_masks=mask.reshape(1, -1)
                    )
                    scores = dist.distribution.probs.detach().cpu().numpy()[0]
                    kind = "masked_probability"
                    if not np.isclose(scores[mask].sum(), 1.0) or np.any(
                        scores[~mask] > 1e-7
                    ):
                        raise RuntimeError("invalid masked policy distribution")
            chosen = fitted.act(snap)
            if not np.isfinite(scores[mask]).all() or chosen != int(
                np.argmax(np.where(mask, scores, -np.inf))
            ):
                raise RuntimeError(
                    "probe predictions disagree with deterministic policy"
                )
            for a in np.flatnonzero(mask):
                rows.append(
                    dict(
                        probe=label,
                        player_first=first,
                        player_second=second,
                        dealer=dealer,
                        count_bin=bucket,
                        action=ID_TO_ACTION[int(a)],
                        quantity=kind,
                        value=float(scores[a]),
                        chosen=int(a) == chosen,
                    )
                )
    return rows
