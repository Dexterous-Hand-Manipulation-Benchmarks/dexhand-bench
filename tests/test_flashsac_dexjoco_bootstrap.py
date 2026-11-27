"""DexJoCo ends through FlashSAC's real training loop: what the replay buffer stores and what the TD target does.

A horizon end is a time limit: stored as truncated, not terminated, with next_observation the episode's last one,
so the target bootstraps (r + gamma * V). A success or a NaN end is terminal (target r).
"""

import argparse
import sys
from collections.abc import Callable, Generator
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from test_flashsac_train_loop import NUM_ENVS, TINY_RUN_OVERRIDES, train_run  # noqa: F401  (a fixture)

flash_dexjoco = pytest.importorskip("flash_rl.envs.dexjoco", reason="needs the flashsac extra")
flash_envs = pytest.importorskip("flash_rl.envs")
fake_sim = pytest.importorskip("dexjoco_bench.fake_sim", reason="needs the dexjoco_bench package")
update = pytest.importorskip("flash_rl.agents.flashSAC.update")
logger_module = pytest.importorskip("flash_rl.common.logger")
GlobalHydra = pytest.importorskip("hydra.core.global_hydra").GlobalHydra

GAMMA = fake_sim.FAKE_GAMMA
HORIZON = fake_sim.FAKE_HORIZON
NUM_INTERACTION_STEPS = 14
SUCCESS_STEP = 2
NAN_STEP = 3
DELTA_VALUE = 2.0
VALUE_RANGE = (-5.0, 5.0)
NUM_BINS = 101
OVERRIDDEN_BY_THE_DEXJOCO_RUN = ("env=", "logging_per_interaction_step=", "num_env_steps=")
ENV_OVERRIDES = [
    override for override in TINY_RUN_OVERRIDES if not override.startswith(OVERRIDDEN_BY_THE_DEXJOCO_RUN)
] + [
    "env=dexjoco",
    f"env.worker_python={sys.executable}",
    f"gamma={GAMMA}",
    "logging_per_interaction_step=null",  # the averages stay in the logger until the test reads them
]
# Mixed ends: success at step 3 to 6, so a part of the episodes is cut by the horizon first.
MIXED_ENDS = {"success_step": 3, "success_step_spread": 3}


class MeterLogger(logger_module.TensorboardTrainerLogger):
    """The real averaging of the TensorBoard logger without a writer; keeps what each log call saw."""

    def __init__(self) -> None:
        self.writer = SimpleNamespace(add_scalar=lambda *args, **kwargs: None, flush=lambda: None)
        self.media_dict: dict[str, Any] = {}
        self.logged: list[dict[str, tuple[float, int]]] = []
        self.reset()

    def log_metric(self, step: int) -> None:
        meters = self.average_meter_dict.meters
        self.logged.append({name: (meter.avg, meter.count) for name, meter in meters.items()})
        super().log_metric(step)


@dataclass(frozen=True)
class Rows:
    """The replay buffer's rows after a run."""

    observation: torch.Tensor
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    effective_gamma: torch.Tensor
    next_observation: torch.Tensor

    @property
    def start_step(self) -> torch.Tensor:
        return self.observation[:, fake_sim.STEP_ENTRY]

    @property
    def next_step(self) -> torch.Tensor:
        return self.next_observation[:, fake_sim.STEP_ENTRY]

    @property
    def window(self) -> torch.Tensor:
        """The number of env steps each row covers: 1 for n_step 1, up to n_step when the episode ends inside."""
        return self.next_step - self.start_step


@dataclass(frozen=True)
class TargetInputs:
    """What `agent.update()` passed to the categorical TD target for the whole buffer."""

    done: torch.Tensor
    gamma: torch.Tensor


@dataclass
class Run:
    rows: Rows
    target_inputs: TargetInputs
    logger: MeterLogger
    ended: int
    succeeded: int


def td_target_value(rows: Rows, inputs: TargetInputs, value: float) -> torch.Tensor:
    """The expectation of FlashSAC's categorical TD target when the target critic is a point mass at `value`."""
    min_v, max_v = VALUE_RANGE
    bins = torch.linspace(min_v, max_v, NUM_BINS)
    point_mass = torch.log(torch.isclose(bins, torch.tensor(value)).float())
    target_probs = update._compute_categorical_td_target(
        target_log_probs=point_mass.expand(len(rows.reward), NUM_BINS),
        reward=rows.reward,
        done=inputs.done,
        actor_entropy=torch.zeros(len(rows.reward)),
        gamma=inputs.gamma,
        num_bins=NUM_BINS,
        min_v=min_v,
        max_v=max_v,
    )
    return (target_probs * bins).sum(dim=-1)


@pytest.fixture
def run_dexjoco(train_run: Any, monkeypatch: pytest.MonkeyPatch) -> Generator[Callable[..., Run], None, None]:  # noqa: F811
    envs: list[Any] = []

    def run(n_step: int, num_interaction_steps: int = NUM_INTERACTION_STEPS, **factory_kwargs: Any) -> Run:
        module = train_run.module
        agents: list[Any] = []
        counts = {"ended": 0, "succeeded": 0}

        monkeypatch.setattr("flash_rl.envs.mp.set_start_method", lambda *args, **kwargs: None)
        monkeypatch.setattr(
            "dexjoco_bench.simulation.UpstreamFactory",
            lambda task, hand: fake_sim.FakeFactory(fake_sim.fake_spec(), **factory_kwargs),
        )
        make_dexjoco_env = flash_dexjoco.make_dexjoco_env

        def counting_env(config: Any, device: str) -> Any:
            env = make_dexjoco_env(config, device)
            envs.append(env)
            pool_step = env.pool.step

            def step(actions: torch.Tensor) -> tuple[Any, ...]:
                result = pool_step(actions)
                counts["ended"] += int(result[4]["_final_obs"].sum())
                counts["succeeded"] += int(result[4]["end_cause"].success.sum())
                return result

            env.pool.step = step
            return env

        create_agent = module.create_agent

        def keep_agent(**kwargs: Any) -> Any:
            agents.append(create_agent(**kwargs))
            return agents[-1]

        logger = MeterLogger()
        monkeypatch.setattr(flash_dexjoco, "make_dexjoco_env", counting_env)
        monkeypatch.setattr(module, "create_envs", flash_envs.create_envs)
        monkeypatch.setattr(module, "create_agent", keep_agent)
        monkeypatch.setattr(module, "create_logger", lambda cfg: logger)
        monkeypatch.setattr(module, "evaluate", lambda *args: {})
        # These need an editable install of dexjoco_bench; the evaluation test runs them for real.
        monkeypatch.setattr(module, "save_dexjoco_run_files", lambda *args: None)
        monkeypatch.setattr(module, "refuse_dirty_dexjoco", lambda *args: None)
        monkeypatch.setattr(module, "evaluate_dexjoco_final", lambda *args: {})
        overrides = [
            *ENV_OVERRIDES,
            f"n_step={n_step}",
            f"num_env_steps={NUM_ENVS * num_interaction_steps}",
        ]
        GlobalHydra.instance().clear()
        module.run(
            argparse.Namespace(
                config_path="./configs",
                config_name="flashSAC_base",
                overrides=overrides,
                allow_dirty_dexmachina=False,
                allow_dirty_dexjoco=False,
            )
        )
        agent = agents[0]
        buffer = agent._replay_buffer
        everything = torch.arange(buffer._num_in_buffer).numpy()
        batch = buffer.sample(everything)
        rows = Rows(*(batch[key] for key in (
            "observation", "reward", "terminated", "truncated", "effective_gamma", "next_observation"
        )))  # fmt: skip
        return Run(rows, _target_inputs_of_an_update(agent, buffer, everything, monkeypatch), logger, **counts)

    yield run
    for env in envs:
        env.close()
    GlobalHydra.instance().clear()


def _target_inputs_of_an_update(
    agent: Any, buffer: Any, everything: Any, monkeypatch: pytest.MonkeyPatch
) -> TargetInputs:
    """One real `agent.update()` on the whole buffer, recording the done flags and discounts it hands to the target."""
    seen: list[TargetInputs] = []
    target = update._compute_categorical_td_target

    def spy(**kwargs: Any) -> torch.Tensor:
        seen.append(TargetInputs(kwargs["done"].detach().cpu(), torch.as_tensor(kwargs["gamma"]).detach().cpu()))
        return target(**kwargs)

    sample = buffer.sample
    monkeypatch.setattr(buffer, "sample", lambda idxs=None: sample(everything))
    monkeypatch.setattr(update, "_compute_categorical_td_target", spy)
    agent.update()
    assert len(seen) == 1
    return seen[0]


def assert_rows_follow_their_windows(rows: Rows, nan_ends: bool = False) -> None:
    """Row by row: the discount is gamma^(steps covered), the reward is 1 discounted to the window's start or 0.

    A NaN end stores the last finite observation as next_observation, so its window is one step longer than the
    observations show.
    """
    window = rows.window + rows.terminated.long() if nan_ends else rows.window
    assert (window >= 1).all()
    assert rows.effective_gamma.tolist() == pytest.approx((GAMMA**window).tolist(), rel=1e-5)
    success = rows.terminated.bool() & (rows.reward > 0)
    expected_reward = torch.where(success, GAMMA ** (window - 1), torch.zeros_like(rows.reward))
    assert rows.reward.tolist() == pytest.approx(expected_reward.tolist(), rel=1e-5)


@pytest.mark.parametrize("n_step", [1, 3])
def test_horizon_end_is_truncated_and_bootstraps(run_dexjoco: Callable[..., Run], n_step: int) -> None:
    run = run_dexjoco(n_step)
    rows = run.rows
    ended = rows.truncated.bool()
    assert ended.any()
    assert not rows.terminated.any()
    # next_observation is the ended episode's last observation, not the first of the next one.
    assert (rows.next_step[ended] == HORIZON).all()
    assert (rows.next_step[~ended] < HORIZON).all()
    assert_rows_follow_their_windows(rows)
    # What the update passes: horizon rows are not done and carry gamma^k, so the target is gamma^k * V.
    assert run.target_inputs.done.tolist() == rows.terminated.tolist()
    assert run.target_inputs.gamma.tolist() == pytest.approx(rows.effective_gamma.tolist())
    target = td_target_value(rows, run.target_inputs, DELTA_VALUE)
    assert target.tolist() == pytest.approx((GAMMA**rows.window * DELTA_VALUE).tolist(), abs=1e-5)
    assert (target[ended] > 0).all()


@pytest.mark.parametrize("n_step", [1, 3])
def test_success_end_is_terminal_and_does_not_bootstrap(run_dexjoco: Callable[..., Run], n_step: int) -> None:
    run = run_dexjoco(n_step, success_step=SUCCESS_STEP)
    rows = run.rows
    ended = rows.terminated.bool()
    assert ended.any()
    assert not rows.truncated.any()
    assert (rows.next_step[ended] == SUCCESS_STEP).all()
    assert_rows_follow_their_windows(rows)
    assert (rows.reward[ended] > 0).all()
    # The update marks exactly these rows done: a point-mass critic of any value gives the reward alone.
    assert run.target_inputs.done.tolist() == rows.terminated.tolist()
    for value in (DELTA_VALUE, -DELTA_VALUE):
        target = td_target_value(rows, run.target_inputs, value)
        assert target[ended].tolist() == pytest.approx(rows.reward[ended].tolist(), abs=1e-5)


@pytest.mark.parametrize("n_step", [1, 3])
def test_nan_end_is_a_finite_terminal_row_with_reward_zero(run_dexjoco: Callable[..., Run], n_step: int) -> None:
    run = run_dexjoco(n_step, nan_step=NAN_STEP)
    rows = run.rows
    ended = rows.terminated.bool()
    assert ended.any()
    assert not rows.truncated.any()
    assert (rows.reward == 0).all()
    assert torch.isfinite(rows.next_observation).all()
    assert (rows.next_step[ended] < NAN_STEP).all()  # the last finite observation, before the diverged step
    assert_rows_follow_their_windows(rows, nan_ends=True)
    assert run.target_inputs.done.tolist() == rows.terminated.tolist()
    target = td_target_value(rows, run.target_inputs, DELTA_VALUE)
    assert target[ended].tolist() == pytest.approx([0.0] * int(ended.sum()), abs=1e-5)


def test_train_success_is_weighted_by_the_episodes_that_ended(run_dexjoco: Callable[..., Run]) -> None:
    run = run_dexjoco(1, num_interaction_steps=30, **MIXED_ENDS)
    assert 0 < run.succeeded < run.ended  # the ends are mixed, and spread over several steps
    success, episodes = run.logger.logged[-1]["train/success"]  # the one log at the end of the run
    assert episodes == run.ended
    assert success == pytest.approx(run.succeeded / run.ended)
