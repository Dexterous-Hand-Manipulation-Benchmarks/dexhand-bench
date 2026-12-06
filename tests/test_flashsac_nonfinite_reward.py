"""The non-finite reward policy: what each mode does to a step, and what it counts and logs."""

from pathlib import Path
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf

from fakes import FakeDexEnv, FakeDexVecEnv

flash_dex = pytest.importorskip("flash_rl.envs.dexmachina", reason="needs the flashsac extra")
nonfinite = pytest.importorskip("flash_rl.envs.nonfinite_reward")
metric_names = pytest.importorskip("flash_rl.envs.metric_names")
hydra = pytest.importorskip("hydra")

FLASHSAC_ENV_CONFIGS = Path(__file__).parents[1] / "algorithms/FlashSAC/configs/env"
NUM_ENVS = 3
MIXED_REWARDS = [1.0, float("nan"), float("inf")]


def make(policy: Any, rewards: list[float] | None = None) -> tuple[FakeDexEnv, FakeDexVecEnv, Any]:
    raw = FakeDexEnv(num_envs=NUM_ENVS)
    if rewards is not None:
        raw.reward = torch.tensor(rewards)
    vec = FakeDexVecEnv(raw)
    return raw, vec, flash_dex.GenesisFlashSACWrapper(vec, policy, rl_device="cpu")


def step(env: Any) -> tuple[Any, ...]:
    return env.step(torch.zeros(NUM_ENVS, 2))


def test_zero_mode_zeroes_nan_and_inf_and_changes_nothing_else() -> None:
    _, _, env = make(nonfinite.NonfiniteReward.ZERO, MIXED_REWARDS)
    _, clean_vec, clean_env = make(nonfinite.NonfiniteReward.ZERO)
    env.reset()
    clean_env.reset()
    obs, reward, terminated, truncated, infos = step(env)
    clean_obs, _, clean_terminated, clean_truncated, clean_infos = step(clean_env)
    assert reward.tolist() == [1.0, 0.0, 0.0]
    assert torch.equal(obs, clean_obs) and torch.equal(infos["final_obs"], clean_infos["final_obs"])
    assert torch.equal(terminated, clean_terminated) and torch.equal(truncated, clean_truncated)
    assert env.take_nonfinite_metrics()[metric_names.NONFINITE_REWARD_COUNT_METRIC] == 2


def test_zero_mode_needs_no_device_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    counters = nonfinite.NonfiniteCounters("cpu", NUM_ENVS)
    reward, obs = torch.tensor(MIXED_REWARDS), torch.zeros(NUM_ENVS, 2)

    def refuse(self: torch.Tensor) -> bool:
        raise AssertionError("a tensor was read back to the host")

    monkeypatch.setattr(torch.Tensor, "__bool__", refuse)
    monkeypatch.setattr(torch.Tensor, "item", refuse)
    zeroed = nonfinite.sanitize_reward(reward, obs, obs, nonfinite.NonfiniteReward.ZERO, counters)
    monkeypatch.undo()
    assert zeroed.tolist() == [1.0, 0.0, 0.0]


def test_raise_mode_names_the_envs_the_term_and_the_flag() -> None:
    _, _, env = make(nonfinite.NonfiniteReward.RAISE, MIXED_REWARDS)
    env.reset()
    with pytest.raises(ValueError, match=r"reward: envs 1, 2\).*env.nonfinite_reward=zero"):
        step(env)


@pytest.mark.parametrize("term", ["obs", "final_obs"])
def test_raise_mode_checks_the_observations(term: str) -> None:
    raw, vec, env = make(nonfinite.NonfiniteReward.RAISE)
    env.reset()
    if term == "obs":
        raw.t[2] = float("nan")
    else:
        real_step = vec.step

        def poisoned(actions: torch.Tensor) -> tuple[Any, ...]:
            result = real_step(actions)
            result[4]["final_obs"][2, 0] = float("inf")
            return result

        vec.step = poisoned
    with pytest.raises(ValueError, match=rf"{term}: envs 2"):
        step(env)


def test_raise_mode_passes_finite_steps() -> None:
    _, _, env = make(nonfinite.NonfiniteReward.RAISE)
    env.reset()
    _, reward, *_ = step(env)
    assert reward.tolist() == [1.0] * NUM_ENVS


def test_the_total_after_two_intervals_is_the_sum_of_the_interval_counts() -> None:
    raw, _, env = make(nonfinite.NonfiniteReward.ZERO, MIXED_REWARDS)
    env.reset()
    step(env)
    step(env)
    first = env.take_nonfinite_metrics()
    raw.reward = torch.tensor([float("-inf"), 1.0, 1.0])
    step(env)
    second = env.take_nonfinite_metrics()
    count, frac, total = (
        metric_names.NONFINITE_REWARD_COUNT_METRIC,
        metric_names.NONFINITE_REWARD_FRAC_METRIC,
        metric_names.NONFINITE_REWARD_COUNT_TOTAL_METRIC,
    )
    assert (first[count], second[count]) == (4, 1)
    assert (first[frac], second[frac]) == (4 / (2 * NUM_ENVS), 1 / NUM_ENVS)
    assert second[total] == first[count] + second[count]
    assert env.nonfinite_reward_total() == 5


def test_nan_end_frac_is_the_share_of_envs_whose_episode_ended_as_a_nan_state() -> None:
    _, vec, env = make(nonfinite.NonfiniteReward.ZERO)
    vec.nan_ends[1] = True
    env.reset()
    step(env)
    assert env.take_nonfinite_metrics()[metric_names.NAN_END_FRAC_METRIC] == 1 / NUM_ENVS


def test_the_counters_refuse_to_report_before_any_step() -> None:
    _, _, env = make(nonfinite.NonfiniteReward.ZERO)
    with pytest.raises(ValueError, match="no env step was counted"):
        env.take_nonfinite_metrics()


def test_the_policy_must_be_set_and_valid() -> None:
    with pytest.raises(ValueError, match=r"env.nonfinite_reward is not set.*\['zero', 'raise'\]"):
        nonfinite.NonfiniteReward.from_hydra({})
    with pytest.raises(ValueError, match="is 'drop', expected one of"):
        nonfinite.NonfiniteReward.from_hydra({"nonfinite_reward": "drop"})
    assert nonfinite.NonfiniteReward.from_hydra({"nonfinite_reward": "raise"}) is nonfinite.NonfiniteReward.RAISE


@pytest.mark.parametrize(("env_config", "policy"), [("dexmachina", "zero"), ("dexjoco", "raise")])
def test_each_env_config_sets_the_policy(env_config: str, policy: str) -> None:
    config = OmegaConf.load(FLASHSAC_ENV_CONFIGS / f"{env_config}.yaml")
    assert config.env.nonfinite_reward == policy


def test_the_policy_is_not_a_benchmark_task_override() -> None:
    kwargs = {"hand": "allegro_hand", "clip": "box-30-230", "max_epochs": 10_000, "nonfinite_reward": "raise"}
    spec, reward_overrides = flash_dex.dexmachina_spec(8, kwargs, 7, "dexmachina/allegro_hand")
    assert reward_overrides == {} and spec.hand == "allegro_hand"
