"""Potential-based shaping telescopes over each episode, across same-step autoresets and diverged ends."""

import math
from dataclasses import dataclass
from typing import Any

import pytest
import torch
from vecenv_contract import AUTORESET_SAME_STEP, BoxSpace, EndCauses
from vecenv_contract.shaping import OBS_PROGRESS, STEP_PROGRESS, PotentialShaping

GAMMA = 0.9
SUCCESS_SCALE = 10.0
LEVEL = "level"
RESET_LEVEL = 0.5


@dataclass(frozen=True)
class Causes(EndCauses):
    done: torch.Tensor
    cut: torch.Tensor

    @property
    def terminated(self) -> torch.Tensor:
        return self.done

    @property
    def truncated(self) -> torch.Tensor:
        return self.cut


class ScriptedEnv:
    """One env; step t of an episode reaches progress level t + RESET_LEVEL. The script names how each step ends;
    "missing" is a step that goes on although its sample is NaN, which no env should produce."""

    device = "cpu"
    num_envs = 1

    def __init__(self, ends: list[str]) -> None:
        self.metadata: dict[str, Any] = {"autoreset_mode": AUTORESET_SAME_STEP}
        self.total_env_steps = 0
        self.single_observation_space = BoxSpace.uniform(1, -1.0, 1.0)
        self.single_action_space = BoxSpace.uniform(1, -1.0, 1.0)
        self._ends = list(ends)
        self._age = 0

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        return torch.zeros(1, 1), {OBS_PROGRESS: {LEVEL: torch.tensor([RESET_LEVEL])}}

    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        end = self._ends.pop(0)
        self._age += 1
        sample = torch.tensor([float("nan") if end in ("nan", "missing") else self._age + RESET_LEVEL])
        ended = end not in ("none", "missing")
        if ended:
            self._age = 0
        shown = torch.tensor([RESET_LEVEL]) if ended else sample
        causes = Causes(torch.tensor([end in ("success", "nan")]), torch.tensor([end == "horizon"]))
        reward = torch.tensor([1.0 if end == "success" else 0.0])
        info: dict[str, Any] = {
            "final_obs": torch.zeros(1, 1),
            "_final_obs": torch.tensor([ended]),
            "end_cause": causes,
            "log": {},
            STEP_PROGRESS: {LEVEL: sample},
            OBS_PROGRESS: {LEVEL: shown},
        }
        return torch.zeros(1, 1), reward, causes.terminated, causes.truncated, info

    def close(self) -> None:
        pass


def level(progress: Any) -> torch.Tensor:
    return progress[LEVEL]


def shaped_rewards(ends: list[str]) -> tuple[list[float], list[bool], list[bool]]:
    env = PotentialShaping(ScriptedEnv(ends), level, GAMMA, SUCCESS_SCALE)
    env.reset()
    rewards, terminated, truncated = [], [], []
    for _ in ends:
        _, reward, term, trunc, _ = env.step(torch.zeros(1, 1))
        rewards.append(float(reward[0]))
        terminated.append(bool(term[0]))
        truncated.append(bool(trunc[0]))
    return rewards, terminated, truncated


def discounted(rewards: list[float]) -> float:
    return sum(GAMMA**t * r for t, r in enumerate(rewards))


def test_a_success_returns_no_potential_and_a_time_out_keeps_its_last_one() -> None:
    rewards, _, _ = shaped_rewards(["none", "success", "none", "none", "horizon"])
    first, second = rewards[:2], rewards[2:]
    assert discounted(first) == pytest.approx(SUCCESS_SCALE * GAMMA - RESET_LEVEL)
    assert discounted(second) == pytest.approx(GAMMA**3 * (3 + RESET_LEVEL) - RESET_LEVEL)


def test_a_diverged_end_takes_the_previous_potential_back() -> None:
    rewards, _, _ = shaped_rewards(["none", "nan", "none"])
    assert rewards[1] == pytest.approx(-(1 + RESET_LEVEL))
    assert rewards[2] == pytest.approx(GAMMA * (1 + RESET_LEVEL) - RESET_LEVEL)  # the next episode starts at its reset


def test_a_missing_sample_of_a_running_episode_is_not_hidden() -> None:
    rewards, terminated, _ = shaped_rewards(["none", "missing"])
    assert not terminated[1] and math.isnan(rewards[1])


def test_terminated_and_truncated_pass_through_unchanged() -> None:
    _, terminated, truncated = shaped_rewards(["none", "success", "horizon", "nan"])
    assert terminated == [False, True, False, True] and truncated == [False, False, True, False]


class EnvWithoutProgress(ScriptedEnv):
    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        return torch.zeros(1, 1), {}


def test_an_env_without_progress_samples_is_refused_at_reset() -> None:
    env = PotentialShaping(EnvWithoutProgress(["none"]), level, GAMMA, SUCCESS_SCALE)
    with pytest.raises(KeyError, match=OBS_PROGRESS):
        env.reset()


def test_step_before_reset_is_refused() -> None:
    env = PotentialShaping(ScriptedEnv(["none"]), level, GAMMA, SUCCESS_SCALE)
    with pytest.raises(RuntimeError, match="reset"):
        env.step(torch.zeros(1, 1))
