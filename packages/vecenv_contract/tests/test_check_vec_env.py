"""`check_vec_env` accepts a conforming fake env and names the violation for each broken variant."""

from dataclasses import dataclass
from typing import Any

import pytest
import torch
from vecenv_contract import AUTORESET_SAME_STEP, BoxSpace, EndCauses, VecEnvContractError, check_vec_env

NUM_ENVS = 3
OBS_DIM = 2
ACTION_DIM = 2
EPISODE_LENGTH = 2


@dataclass(frozen=True)
class FakeCauses(EndCauses):
    done: torch.Tensor
    cut: torch.Tensor

    @property
    def terminated(self) -> torch.Tensor:
        return self.done

    @property
    def truncated(self) -> torch.Tensor:
        return self.cut


class FakeVecEnv:
    """Episodes of EPISODE_LENGTH steps; env 0 ends as truncated, the others as terminated."""

    device = "cpu"
    num_envs = NUM_ENVS

    def __init__(self) -> None:
        self.metadata: dict[str, Any] = {"autoreset_mode": AUTORESET_SAME_STEP}
        self.total_env_steps = 0
        self.single_observation_space = BoxSpace.uniform(OBS_DIM, -10.0, 10.0)
        self.single_action_space = BoxSpace.uniform(ACTION_DIM, -1.0, 1.0)
        self._age = 0

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        return torch.zeros(NUM_ENVS, OBS_DIM), {}

    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        self._age += 1
        ended = torch.full((NUM_ENVS,), self._age % EPISODE_LENGTH == 0)
        cut = ended & (torch.arange(NUM_ENVS) == 0)
        causes = FakeCauses(ended & ~cut, cut)
        obs = torch.full((NUM_ENVS, OBS_DIM), float(self._age % EPISODE_LENGTH))
        final_obs = torch.where(ended[:, None], torch.full_like(obs, float(self._age)), obs)
        self.total_env_steps += NUM_ENVS
        info: dict[str, Any] = {"final_obs": final_obs, "_final_obs": ended, "end_cause": causes, "log": {}}
        return obs, torch.ones(NUM_ENVS), causes.terminated, causes.truncated, info

    def close(self) -> None:
        pass


class WrongMode(FakeVecEnv):
    def __init__(self) -> None:
        super().__init__()
        self.metadata = {"autoreset_mode": "NextStep"}


class WrongCounter(FakeVecEnv):
    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        result = super().step(actions)
        self.total_env_steps -= 1
        return result


class NoCauses(FakeVecEnv):
    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        obs, reward, terminated, truncated, info = super().step(actions)
        info["end_cause"] = (terminated, truncated)
        return obs, reward, terminated, truncated, info


class FlagsDisagree(FakeVecEnv):
    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        obs, reward, terminated, truncated, info = super().step(actions)
        info["end_cause"] = FakeCauses(torch.zeros_like(terminated), truncated)
        return obs, reward, terminated, truncated, info


class AliasedObs(FakeVecEnv):
    """Returns the same obs tensor every step, overwritten in place."""

    def __init__(self) -> None:
        super().__init__()
        self._buffer = torch.zeros(NUM_ENVS, OBS_DIM)

    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        obs, reward, terminated, truncated, info = super().step(actions)
        self._buffer.copy_(obs)
        return self._buffer, reward, terminated, truncated, info


class FinalObsDiffers(FakeVecEnv):
    """info["final_obs"] differs from obs on envs that did not end."""

    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        obs, reward, terminated, truncated, info = super().step(actions)
        info["final_obs"] = info["final_obs"] + 1.0
        return obs, reward, terminated, truncated, info


class WrongObsShape(FakeVecEnv):
    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        obs, reward, terminated, truncated, info = super().step(actions)
        return obs[:, :1], reward, terminated, truncated, info


def test_a_conforming_env_passes() -> None:
    check_vec_env(FakeVecEnv(), steps=5)


@pytest.mark.parametrize(
    ("env", "message"),
    [
        (WrongMode(), "metadata\\['autoreset_mode'\\] is 'NextStep'"),
        (WrongCounter(), "total_env_steps is"),
        (NoCauses(), "info\\['end_cause'\\] is a tuple, not an EndCauses"),
        (AliasedObs(), "obs returned at step 0 changed when stepping again"),
        (FinalObsDiffers(), "info\\['final_obs'\\] differs from obs on envs that did not end"),
        (WrongObsShape(), "obs has shape \\(3, 1\\), expected \\(3, 2\\)"),
        (FlagsDisagree(), "terminated and truncated differ from info\\['end_cause'\\]"),
    ],
)
def test_a_violation_is_named(env: FakeVecEnv, message: str) -> None:
    with pytest.raises(VecEnvContractError, match=message):
        check_vec_env(env, steps=5)


def test_end_causes_cannot_be_instantiated_without_terminated_and_truncated() -> None:
    with pytest.raises(TypeError):
        EndCauses()  # pyright: ignore[reportAbstractUsage]
