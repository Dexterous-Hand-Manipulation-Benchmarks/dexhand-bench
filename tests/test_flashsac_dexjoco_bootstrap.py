"""DexJoCo ends through FlashSAC's real training loop: what the replay buffer stores and what the TD target does.

A horizon end is a time limit: stored as truncated, not terminated, with next_observation the episode's last one,
so the target bootstraps (r + gamma * V). A success or a NaN end is terminal (target r).
"""

import argparse
import sys
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from test_flashsac_train_loop import NUM_ENVS, TINY_RUN_OVERRIDES, train_run  # noqa: F401  (a fixture)

flash_dexjoco = pytest.importorskip("flash_rl.envs.dexjoco", reason="needs the flashsac extra")
fake_sim = pytest.importorskip("dexjoco_bench.fake_sim", reason="needs the dexjoco_bench package")
update = pytest.importorskip("flash_rl.agents.flashSAC.update")
GlobalHydra = pytest.importorskip("hydra.core.global_hydra").GlobalHydra

GAMMA = fake_sim.FAKE_GAMMA
HORIZON = fake_sim.FAKE_HORIZON
NUM_INTERACTION_STEPS = 14
SUCCESS_STEP = 2
NAN_STEP = 3
DELTA_VALUE = 2.0
VALUE_RANGE = (-5.0, 5.0)
NUM_BINS = 101
ENV_OVERRIDES = [override for override in TINY_RUN_OVERRIDES if override != "env=dexmachina"] + [
    "env=dexjoco",
    f"env.worker_python={sys.executable}",
    f"gamma={GAMMA}",
]


@dataclass(frozen=True)
class Rows:
    """The replay buffer's rows after a run, plus the env's step count of each row's next observation."""

    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    effective_gamma: torch.Tensor
    next_observation: torch.Tensor

    @property
    def next_step(self) -> torch.Tensor:
        return self.next_observation[:, fake_sim.STEP_ENTRY]


def td_target_value(rows: Rows, value: float) -> torch.Tensor:
    """The expectation of FlashSAC's categorical TD target when the target critic is a point mass at `value`."""
    min_v, max_v = VALUE_RANGE
    bins = torch.linspace(min_v, max_v, NUM_BINS)
    point_mass = torch.log(torch.isclose(bins, torch.tensor(value)).float())
    target_probs = update._compute_categorical_td_target(
        target_log_probs=point_mass.expand(len(rows.reward), NUM_BINS),
        reward=rows.reward,
        done=rows.terminated,
        actor_entropy=torch.zeros(len(rows.reward)),
        gamma=rows.effective_gamma,
        num_bins=NUM_BINS,
        min_v=min_v,
        max_v=max_v,
    )
    return (target_probs * bins).sum(dim=-1)


@pytest.fixture
def run_dexjoco(train_run: Any, monkeypatch: pytest.MonkeyPatch) -> Generator[Any, None, None]:  # noqa: F811
    pools: list[Any] = []

    def run(n_step: int, **factory_kwargs: Any) -> Rows:
        from dexjoco_bench.pool import DexJocoVecEnv  # noqa: PLC0415

        buffers: list[Any] = []
        module = train_run.module

        def create_dexjoco_envs(**kwargs: Any) -> tuple[Any, Any, Any]:
            config = flash_dexjoco.DexJocoEnvConfig.from_hydra({**kwargs, "seed": 0, "num_train_envs": NUM_ENVS})
            factory = fake_sim.FakeFactory(fake_sim.fake_spec(), **factory_kwargs)
            pool = DexJocoVecEnv(factory, config.worker_python, NUM_ENVS, config.seed)
            pools.append(pool)
            env = flash_dexjoco.DexJocoFlashSACWrapper(pool, config)
            return env, env, env

        create_agent = module.create_agent

        def keep_buffer(**kwargs: Any) -> Any:
            agent = create_agent(**kwargs)
            buffers.append(agent._replay_buffer)
            return agent

        monkeypatch.setattr(module, "create_envs", create_dexjoco_envs)
        monkeypatch.setattr(module, "create_agent", keep_buffer)
        overrides = [*ENV_OVERRIDES, f"n_step={n_step}", f"num_env_steps={NUM_ENVS * NUM_INTERACTION_STEPS}"]
        GlobalHydra.instance().clear()
        module.run(
            argparse.Namespace(
                config_path="./configs", config_name="flashSAC_base", overrides=overrides, allow_dirty_dexmachina=False
            )
        )
        buffer = buffers[0]
        batch = buffer.sample(torch.arange(buffer._num_in_buffer).numpy())
        return Rows(
            reward=batch["reward"],
            terminated=batch["terminated"],
            truncated=batch["truncated"],
            effective_gamma=batch["effective_gamma"],
            next_observation=batch["next_observation"],
        )

    yield run
    for pool in pools:
        pool.close()
    GlobalHydra.instance().clear()


@pytest.mark.parametrize("n_step", [1, 3])
def test_horizon_end_is_truncated_and_bootstraps(run_dexjoco: Any, n_step: int) -> None:
    rows = run_dexjoco(n_step)
    ended = rows.truncated.bool()
    assert ended.any()
    assert not rows.terminated.any()
    # next_observation is the ended episode's last observation, not the first of the next one.
    assert (rows.next_step[ended] == HORIZON).all()
    assert (rows.next_step[~ended] < HORIZON).all()
    # No reward before success, so the target is exactly gamma^k * V: the bootstrap term is there.
    expected = rows.effective_gamma * DELTA_VALUE
    assert td_target_value(rows, DELTA_VALUE) == pytest.approx(expected.tolist(), abs=1e-5)
    assert (expected[ended] > 0).all()


@pytest.mark.parametrize("n_step", [1, 3])
def test_success_end_is_terminal_and_does_not_bootstrap(run_dexjoco: Any, n_step: int) -> None:
    rows = run_dexjoco(n_step, success_step=SUCCESS_STEP)
    ended = rows.terminated.bool()
    assert ended.any()
    assert not rows.truncated.any()
    assert (rows.next_step[ended] == SUCCESS_STEP).all()
    assert (rows.reward[ended] > 0).all()
    # A point-mass critic of any value gives the same target on a terminal row: the reward alone.
    assert td_target_value(rows, DELTA_VALUE)[ended] == pytest.approx(rows.reward[ended].tolist(), abs=1e-5)
    assert td_target_value(rows, -DELTA_VALUE)[ended] == pytest.approx(rows.reward[ended].tolist(), abs=1e-5)


@pytest.mark.parametrize("n_step", [1, 3])
def test_nan_end_is_a_finite_terminal_row_with_reward_zero(run_dexjoco: Any, n_step: int) -> None:
    rows = run_dexjoco(n_step, nan_step=NAN_STEP)
    ended = rows.terminated.bool()
    assert ended.any()
    assert not rows.truncated.any()
    assert (rows.reward == 0).all()
    assert torch.isfinite(rows.next_observation).all()
    assert (rows.next_step[ended] < NAN_STEP).all()  # the last finite observation, before the diverged step
    assert td_target_value(rows, DELTA_VALUE)[ended] == pytest.approx([0.0] * int(ended.sum()), abs=1e-5)
