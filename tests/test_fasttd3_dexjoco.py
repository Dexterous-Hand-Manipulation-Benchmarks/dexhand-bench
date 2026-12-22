"""FastTD3 on DexJoCo: the critic targets of the real training loop, the wrapper and the run settings.

The pool runs dexjoco_env's fake simulation in real worker processes, so no MuJoCo is needed.
"""

import json
import os
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

from fasttd3_flat import flat_imports, load_script

fake_sim = pytest.importorskip("dexjoco_env.fake_sim", reason="needs the dexjoco_env package")
pytest.importorskip("fast_td3.fast_td3_utils", reason="needs the fasttd3 extra")

ENV_NAME = "dexjoco|fake|fake"
AGENTS = ("fasttd3", "fasttd3_simbav2")
NUM_ENVS = 2
GAMMA = fake_sim.FAKE_GAMMA
HORIZON = fake_sim.FAKE_HORIZON
SUCCESS_STEP = 2
NAN_STEP = 3
# Two episodes to the horizon, so every step of an episode is in the buffer when the last update samples it.
ITERATIONS = 2 * HORIZON + 1
SUPPORT = (-5.0, 5.0)
# The stubbed critic values a state at this much per episode step it shows: on an atom, and far inside the support.
VALUE_PER_STEP = 0.5


@pytest.fixture
def flat(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    # train.py sets env vars at import; undo them afterwards.
    environ_before = dict(os.environ)
    with flat_imports(monkeypatch):
        yield
    os.environ.clear()
    os.environ.update(environ_before)


@pytest.fixture
def adapter(flat: None) -> ModuleType:
    from environments import dexjoco_env

    return dexjoco_env


@pytest.fixture
def make_args(flat: None) -> Callable[..., Any]:
    from hyperparams import DexJoCoArgs

    return lambda **overrides: DexJoCoArgs(
        **{"env_name": ENV_NAME, "num_envs": NUM_ENVS, "worker_python": sys.executable, **overrides}
    )


def use_fake_simulation(monkeypatch: pytest.MonkeyPatch, adapter: ModuleType, **ends: Any) -> None:
    monkeypatch.setattr(
        adapter, "UpstreamFactory", lambda task, hand: fake_sim.FakeFactory(fake_sim.fake_spec(), **ends)
    )
    # The checkout state needs the simulator submodule, which CI does not check out.
    monkeypatch.setattr(adapter, "shared_checkout_state", lambda worker_python: a_checkout_state())


def a_checkout_state(head: str = "a" * 40, uncommitted: tuple[str, ...] = ()) -> Any:
    from dexjoco_env.version import CheckoutState

    return CheckoutState(head, "b" * 40, "b" * 40, uncommitted, True)


@pytest.fixture
def train_run(adapter: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[..., Path]:
    """Runs train.main() on the fake simulation; returns the run's checkpoint directory."""

    def run(*extra_args: str, buffer_class: Any = None, wandb: Any = None, **ends: Any) -> Path:
        train = load_script("train")
        use_fake_simulation(monkeypatch, adapter, **ends)
        monkeypatch.setattr(train, "UniversalLogger", None)
        if buffer_class is not None:
            monkeypatch.setattr(train, "SimpleReplayBuffer", buffer_class)
        if wandb is not None:
            monkeypatch.setattr(train, "wandb", wandb)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", [
            "train.py", "--env_name", ENV_NAME, "--worker_python", sys.executable, "--num_envs", str(NUM_ENVS),
            "--save_interval", "0", "--no_cuda", "--no_compile", *(() if wandb else ("--no_use_wandb",)), *extra_args,
        ])  # fmt: skip
        train.main()
        (run_dir,) = tmp_path.glob("models/FastTD3/*/*")
        return run_dir

    return run


@dataclass(frozen=True)
class Targets:
    """Per row of the last update's batch: the episode step it starts at, and the mean of its critic target."""

    start_step: torch.Tensor
    value: torch.Tensor

    def of_rows_starting_at(self, step: int) -> list[float]:
        rows = self.value[self.start_step == step]
        assert len(rows) > 0, f"no row starting at episode step {step} was sampled"
        return rows.tolist()


@pytest.fixture(params=AGENTS)
def critic_targets(
    train_run: Callable[..., Path], monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Callable[..., Targets]:
    """The critic targets of the last update of a training run, with a critic whose values the test knows."""

    def run(**ends: Any) -> Targets:
        from agent_builders import AGENT_MODULES
        from fast_td3_utils import SimpleReplayBuffer

        start_steps: list[torch.Tensor] = []
        targets: list[torch.Tensor] = []

        class RecordingBuffer(SimpleReplayBuffer):
            def sample(self, batch_size: int) -> Any:
                batch = super().sample(batch_size)
                start_steps.append(batch["observations"][:, fake_sim.STEP_ENTRY].clone())
                return batch

        agent_module = AGENT_MODULES[request.param]
        real_forward = agent_module.DistributionalQNetwork.forward
        real_projection = agent_module.Critic.projection

        def value_of_the_step_shown(self: Any, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
            support = torch.linspace(self.v_min, self.v_max, self.num_atoms)
            atom = (support - VALUE_PER_STEP * obs[:, fake_sim.STEP_ENTRY, None]).abs().argmin(dim=1)
            point_mass = 1e4 * torch.nn.functional.one_hot(atom, self.num_atoms)
            return 0.0 * real_forward(self, obs, actions) + point_mass

        def recording_projection(self: Any, *args: Any) -> Any:
            projected = real_projection(self, *args)
            targets.append(self.get_value(projected[0]))
            return projected

        monkeypatch.setattr(agent_module.DistributionalQNetwork, "forward", value_of_the_step_shown)
        monkeypatch.setattr(agent_module.Critic, "projection", recording_projection)
        train_run(
            "--agent", request.param, "--batch_size", "256",
            "--total_timesteps", str(ITERATIONS), "--learning_starts", str(ITERATIONS - 2),
            "--v_min", str(SUPPORT[0]), "--v_max", str(SUPPORT[1]), "--eval_interval", "0", "--no_obs_normalization",
            buffer_class=RecordingBuffer, **ends,
        )  # fmt: skip
        return Targets(start_steps[-1], targets[-1])

    return run


def bootstrapped(next_step: int) -> Any:
    return pytest.approx(GAMMA * VALUE_PER_STEP * next_step, abs=1e-4)


def assert_steps_bootstrap(targets: Targets, steps: range) -> None:
    for step in steps:
        assert all(value == bootstrapped(step + 1) for value in targets.of_rows_starting_at(step)), f"step {step}"


def test_a_horizon_end_bootstraps_from_the_last_observation_of_its_episode(critic_targets: Any) -> None:
    targets = critic_targets()
    # The last step (HORIZON - 1) is the end: not 0 (terminal), and not the value of the next episode's first state.
    assert_steps_bootstrap(targets, range(HORIZON))


def test_a_success_end_is_terminal(critic_targets: Any) -> None:
    targets = critic_targets(success_step=SUCCESS_STEP)
    assert_steps_bootstrap(targets, range(SUCCESS_STEP - 1))
    assert all(value == pytest.approx(1.0, abs=1e-4) for value in targets.of_rows_starting_at(SUCCESS_STEP - 1))


def test_a_diverged_end_is_a_terminal_row_with_reward_zero(critic_targets: Any) -> None:
    targets = critic_targets(nan_step=NAN_STEP)
    assert_steps_bootstrap(targets, range(NAN_STEP - 1))
    assert all(value == pytest.approx(0.0, abs=1e-4) for value in targets.of_rows_starting_at(NAN_STEP - 1))


@pytest.mark.parametrize(
    ("reward", "support"), [("success", (0.0, 1.0)), ("staged", (-10.0, 10.0))]
)
def test_gamma_and_support_follow_from_the_task_and_its_reward(
    adapter: ModuleType, make_args: Any, reward: str, support: tuple[float, float]
) -> None:
    args = make_args(reward=reward)
    adapter.apply_task_settings(args, fake_sim.fake_spec())
    assert (args.gamma, args.v_min, args.v_max) == (GAMMA, *support)


def test_the_staged_support_reaches_twice_the_highest_potential_both_ways(adapter: ModuleType) -> None:
    from dexjoco_env.staged_reward import bucket_potential

    distance, rise, contact = torch.meshgrid(
        torch.linspace(0.0, 2.0, 21), torch.linspace(-0.5, 1.0, 16), torch.tensor([0.0, 1.0]), indexing="ij"
    )
    potential = bucket_potential(
        {"min_wrist_food_distance": distance, "max_food_rise_in_hand": rise, "hand_food_contact": contact}
    )
    highest = potential.max().item()
    assert potential.min() == 0.0
    assert adapter.CRITIC_SUPPORTS["staged"] == (-2 * highest, 2 * highest)


@pytest.mark.parametrize("agent", AGENTS)
def test_the_staged_support_does_not_bias_values_near_the_top_of_the_lift_stage(
    adapter: ModuleType, make_args: Any, monkeypatch: pytest.MonkeyPatch, agent: str
) -> None:
    from agent_builders import critic_class_and_kwargs
    from dexjoco_env.upstream_tasks import BUCKET_GAMMA

    # Food held at the full height, with the contact lost in every sixth step. Without a success, the shaped return
    # from a state is exactly minus its potential.
    potential = torch.tensor([5.0, 5.0, 5.0, 5.0, 5.0, 0.9])
    rewards = BUCKET_GAMMA * potential.roll(-1) - potential
    states = len(potential)
    args = make_args(reward="staged", agent=agent)
    adapter.apply_task_settings(args, fake_sim.fake_spec())
    critic_class, kwargs = critic_class_and_kwargs(args, 1, 1, "cpu")
    critic: Any = critic_class(**kwargs)
    support = critic.q_support
    distribution = torch.full((states, args.num_atoms), 1 / args.num_atoms)
    # A tabular critic: each state's distribution becomes the projected target from the state after it.
    monkeypatch.setattr(critic.qnet1, "forward", lambda obs, actions: distribution.roll(-1, 0).log())
    for _ in range(3000):  # the start is forgotten: BUCKET_GAMMA ** 3000 is about 1e-4
        distribution = critic.qnet1.projection(
            torch.empty(states, 1), torch.empty(states, 1), rewards, torch.ones(states),
            torch.full((states,), BUCKET_GAMMA), support, torch.device("cpu"),
        )  # fmt: skip
    values = distribution @ support
    assert values.tolist() == pytest.approx((-potential).tolist(), abs=0.02), "the support's edge biases the values"


def test_run_length_and_buffer_follow_from_num_envs(make_args: Any) -> None:
    args = make_args(num_envs=48)
    assert (args.total_timesteps - 1) * 48 < 10_000_000 <= args.total_timesteps * 48
    assert args.buffer_size == args.total_timesteps
    assert make_args(total_timesteps=7).buffer_size == 7


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"worker_python": ""}, "--worker_python is not set"),
        ({"disable_bootstrap": True}, "--disable_bootstrap"),
        ({"num_steps": 3}, "--num_steps is 3"),
        ({"reward_normalization": True}, "--reward_normalization"),
        ({"checkpoint_path": "final.pt"}, "resuming"),
        ({"render_interval": 10}, "--render_interval is 10"),
        ({"env_name": "dexjoco|inspire"}, "is not 'dexjoco|<hand>|<task>'"),
        ({"gamma": 0.5}, "--gamma is 0.5"),
        ({"v_max": 0.5}, "does not cover"),
        ({"reward": "staged"}, "no staged potential for the task 'fake'"),
    ],
)
def test_settings_that_would_train_on_wrong_targets_are_refused(
    adapter: ModuleType, make_args: Any, monkeypatch: pytest.MonkeyPatch, override: dict[str, Any], message: str
) -> None:
    use_fake_simulation(monkeypatch, adapter)
    with pytest.raises(ValueError, match=message.replace("|", r"\|")):
        adapter.build_training_env(make_args(**override), "cpu")


def test_the_staged_reward_is_the_potential_on_top_of_the_scaled_success(
    adapter: ModuleType, make_args: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(adapter, "STAGED_POTENTIALS", {"fake": lambda progress: progress[fake_sim.FOOD_RISE]})
    use_fake_simulation(monkeypatch, adapter, success_step=SUCCESS_STEP)
    env, _ = adapter.build_training_env(make_args(reward="staged"), "cpu")
    try:
        env.reset()
        rewards = [env.step(torch.zeros(NUM_ENVS, env.num_actions))[1][0].item() for _ in range(SUCCESS_STEP)]
    finally:
        env.close()
    rise = fake_sim.FAKE_RISE_PER_STEP
    assert rewards == pytest.approx([GAMMA * rise, adapter.SUCCESS_SCALE - rise])


def test_episode_metrics_weight_every_ended_episode_equally_and_start_over(
    adapter: ModuleType, make_args: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Successes at step 3 to 6: a part of the episodes is cut by the horizon first, and they end in different steps.
    use_fake_simulation(monkeypatch, adapter, success_step=3, success_step_spread=3)
    env, _ = adapter.build_training_env(make_args(num_envs=3), "cpu")
    lengths: list[float] = []
    successes = 0
    try:
        obs = env.reset()
        for _ in range(30):
            obs, rewards, dones, infos = env.step(torch.zeros(3, env.num_actions))
            lengths += infos["observations"]["raw"]["obs"][dones, fake_sim.STEP_ENTRY].tolist()
            successes += int(rewards.sum())
        metrics = env.pop_episode_metrics()
        after = env.pop_episode_metrics()
    finally:
        env.close()
    assert 0 < successes < len(lengths)
    assert metrics["train/episodes"] == len(lengths)
    assert metrics["train/success"] == pytest.approx(successes / len(lengths))
    assert metrics["train/ep_length"] == pytest.approx(sum(lengths) / len(lengths))
    assert metrics["train/nan_rate"] == 0.0
    assert f"env/{fake_sim.BUCKET_LIFT}" in metrics
    assert after == {"train/episodes": 0}


def test_diverged_episodes_are_counted_and_their_last_observation_is_reported(
    adapter: ModuleType, make_args: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_fake_simulation(monkeypatch, adapter, nan_step=NAN_STEP)
    env, _ = adapter.build_training_env(make_args(), "cpu")
    try:
        env.reset()
        for _ in range(NAN_STEP - 1):
            env.step(torch.zeros(NUM_ENVS, env.num_actions))
        _, _, dones, infos = env.step(torch.zeros(NUM_ENVS, env.num_actions))
        metrics = env.pop_episode_metrics()
    finally:
        env.close()
    assert dones.all()
    assert not infos["time_outs"].any()
    assert metrics["train/nan_rate"] == 1.0
    # The largest entry of the fake observation is its scene seed.
    assert metrics["fast_td3/nan_end_max_abs_obs"] == infos["observations"]["raw"]["obs"].max()


def test_a_non_finite_observation_stops_the_run(
    adapter: ModuleType, make_args: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_fake_simulation(monkeypatch, adapter)
    env, _ = adapter.build_training_env(make_args(), "cpu")
    try:
        env.reset()
        step = env._vec_env.step

        def broken_step(actions: torch.Tensor) -> Any:
            obs, *rest = step(actions)
            return (obs * float("inf"), *rest)

        monkeypatch.setattr(env._vec_env, "step", broken_step)
        with pytest.raises(ValueError, match="non-finite"):
            env.step(torch.zeros(NUM_ENVS, env.num_actions))
    finally:
        env.close()


def test_a_dirty_dexjoco_checkout_is_refused_unless_allowed(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    dirty = a_checkout_state(uncommitted=(" M src/dexjoco_env/pool.py",))
    monkeypatch.setattr(adapter, "shared_checkout_state", lambda worker_python: dirty)
    with pytest.raises(RuntimeError, match="uncommitted change:  M src/dexjoco_env/pool.py"):
        adapter.checked_checkout_state(sys.executable, allow_dirty=False)
    assert adapter.checked_checkout_state(sys.executable, allow_dirty=True) == dirty


# The agent the script trains by default, with networks small enough for a CPU. Enough iterations for one log (every
# 100) and two evaluations; the scenes are told apart by their seeds.
SHORT_RUN = (
    "--agent", "fasttd3_simbav2", "--actor_hidden_dim", "16", "--critic_hidden_dim", "16",
    "--total_timesteps", "102", "--learning_starts", "5", "--batch_size", "8", "--eval_interval", "60",
)  # fmt: skip
VALIDATION_SEEDS = (30, 31, 32)
TEST_SEEDS = (10, 11, 12, 13, 14, 15)


class WandbStandIn:
    """What train.py uses of the wandb module."""

    def __init__(self) -> None:
        self.run = SimpleNamespace(id="run-id", project="a-project", entity=None, offline=False, disabled=False)
        self.settings: dict[str, Any] = {}
        self.config = SimpleNamespace(update=lambda values, allow_val_change: self.settings.update(values))
        self.logged: list[dict[str, Any]] = []

    def init(self, **_: Any) -> None: ...

    def log(self, data: dict[str, Any], step: int) -> None:
        self.logged.append(data)


@pytest.fixture
def scenes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand-ins for the protocol's scenes, which dexjoco_env reads from the simulator submodule."""
    from dexjoco_env import eval_protocol

    def of(seeds: tuple[int, ...]) -> tuple[Any, ...]:
        return tuple(eval_protocol.EvalScene(seed, seed) for seed in seeds)

    monkeypatch.setattr(eval_protocol, "validation_scenes", lambda task, count: of(VALIDATION_SEEDS))
    monkeypatch.setattr(eval_protocol, "eval_scenes", lambda task: of(TEST_SEEDS))


def test_training_logs_its_episodes_and_its_validation_evaluation(train_run: Any, scenes: None) -> None:
    wandb_logger = pytest.importorskip("dexhand_bench.wandb_logger")
    wandb = WandbStandIn()
    # Success at step 3 + seed % 4: the scenes 30 (step 5) and 32 (step 3) succeed within the horizon, 31 (step 6) not.
    train_run(*SHORT_RUN, wandb=wandb, success_step=3, success_step_spread=3)
    assert wandb.settings["gamma"] == GAMMA
    assert (wandb.settings["v_min"], wandb.settings["v_max"]) == (0.0, 1.0)
    assert wandb.settings["samples_per_env_transition"] == 8 / NUM_ENVS
    assert wandb.settings["benchmark/gamma"] == GAMMA
    evaluations = [data for data in wandb.logged if "eval/dexjoco_success" in data]
    # Every 60 iterations, and after the last one: the end of the budget is on the curve.
    assert [data["global/env_step"] for data in evaluations] == [60 * NUM_ENVS, 102 * NUM_ENVS]
    logged = {name: value for data in wandb.logged for name, value in data.items()}
    # What the shared logger, which intercepts wandb.log in real runs, keeps of the logged keys.
    kept = wandb_logger.UniversalLogger.build_sanitized_payload(logged, explicit_step=None)
    assert kept["eval/dexjoco_success"] == pytest.approx(2 / 3)
    assert kept["eval/ep_length"] == pytest.approx((5 + HORIZON + 3) / 3)
    assert 0 < kept["train/success"] < 1
    assert kept["train/episodes"] > 0
    assert kept["fast_td3/obs_std_max"] >= kept["fast_td3/obs_std_min"]
    assert f"env/{fake_sim.BUCKET_LIFT}" in kept


@dataclass(frozen=True)
class ScoredRun:
    module: ModuleType
    bind: Callable[..., Callable[..., dict[str, Any]]]

    def __call__(self, **changes: Any) -> Callable[..., dict[str, Any]]:
        return self.bind(**changes)


@pytest.fixture
def score(train_run: Any, scenes: None, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Trains a short run; calling it returns eval_dexjoco.evaluate bound to its final.pt, changed as asked."""
    run_dir = train_run(*SHORT_RUN, "--eval_interval", "0", success_step=3, success_step_spread=3)
    eval_dexjoco = load_script("eval_dexjoco")
    monkeypatch.setattr(eval_dexjoco, "DEXJOCO_ENV_STEPS", 102 * NUM_ENVS)

    def evaluate(name: str = "final.pt", **changed_in_checkpoint: Any) -> Callable[..., dict[str, Any]]:
        checkpoint = torch.load(run_dir / "final.pt", weights_only=False)
        args = changed_in_checkpoint.pop("args", {})
        checkpoint.update(changed_in_checkpoint)
        checkpoint["args"].update(args)
        torch.save(checkpoint, run_dir / name)
        return lambda **options: json.loads(eval_dexjoco.evaluate(run_dir / name, "cpu", **options).file.read_text())

    return ScoredRun(eval_dexjoco, evaluate)


def test_the_final_checkpoint_is_scored_once_on_the_test_scenes(score: Any) -> None:
    evaluate = score()
    result = evaluate()
    assert result["reportable"]
    assert [episode["scene"]["scene_seed"] for episode in result["episodes"]] == list(TEST_SEEDS)
    expected = [3 + seed % 4 <= HORIZON for seed in TEST_SEEDS]
    assert [episode["success"] for episode in result["episodes"]] == expected
    assert result["metrics"]["eval/dexjoco_success_final"] == pytest.approx(sum(expected) / len(expected))
    assert result["metrics"]["eval/env_step_final"] == 102 * NUM_ENVS
    with pytest.raises(FileExistsError, match="was evaluated at this dexjoco_env commit"):
        evaluate()


@pytest.mark.parametrize(
    ("changes", "now", "reason"),
    [
        ({"name": "step50.pt"}, {}, "the checkpoint is step50.pt"),
        ({"global_step": 50}, {}, "after 50 of the run's 102 iterations"),
        ({"args": {"cuda": True}}, {}, "trained with cuda=True"),
        ({}, {"head": "c" * 40}, "head is cccccccccccc now but was aaaaaaaaaaaa"),
        ({}, {"uncommitted": (" M x.py",)}, "dexjoco_env now: uncommitted change"),
    ],
)
def test_a_score_that_is_not_the_protocols_is_refused_or_marked(
    score: Any, monkeypatch: pytest.MonkeyPatch, changes: Any, now: Any, reason: str
) -> None:
    evaluate = score(**changes)
    monkeypatch.setattr(score.module, "shared_checkout_state", lambda worker_python: a_checkout_state(**now))
    with pytest.raises(RuntimeError, match=reason):
        evaluate()
    result = evaluate(diagnostic=True)
    assert not result["reportable"]
    assert reason in " ".join(result["not_reportable_because"])


def test_a_run_shorter_than_the_budget_is_not_reportable(score: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(score.module, "DEXJOCO_ENV_STEPS", 102 * NUM_ENVS + 1)
    with pytest.raises(RuntimeError, match="204 env steps, short of the budget of 205"):
        score()()


def test_a_checkpoint_of_another_run_is_refused(score: Any) -> None:
    with pytest.raises(ValueError, match="does not belong to this run directory"):
        score(args={"seed": 77})()


@pytest.mark.parametrize(("num_envs", "learning_starts"), [(2, 50_000), (100_000, HORIZON)])
def test_learning_waits_for_100k_env_steps_and_at_least_one_horizon(
    adapter: ModuleType, make_args: Any, num_envs: int, learning_starts: int
) -> None:
    args = make_args(num_envs=num_envs)
    adapter.apply_task_settings(args, fake_sim.fake_spec())
    assert args.learning_starts == learning_starts


def test_a_worker_python_that_cannot_be_started_is_named(adapter: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(adapter, "checkout_state", a_checkout_state)
    with pytest.raises(RuntimeError, match="'/no/such/python' cannot be started.*--worker_python must be"):
        adapter.shared_checkout_state("/no/such/python")


def test_only_pick_bucket_has_a_staged_potential(adapter: ModuleType) -> None:
    # CRITIC_SUPPORTS holds pick bucket's support; a second staged task needs its own before it can be trained on.
    assert set(adapter.STAGED_POTENTIALS) == {"pick_bucket"}
