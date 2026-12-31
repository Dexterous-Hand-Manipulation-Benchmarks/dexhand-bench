"""A reward layer between env and method: potential-based shaping (Ng, Harada and Russell 1999) from progress measures
that the env reports every step, so the simulation stays reward-free and every method trains on the same reward.

The env must put two dicts of per-env float tensors, one entry per progress measure, into its info: `step_progress`,
the sample after the step (on an ending step, the ended episode's last sample; NaN where the simulation diverged and
no sample exists), and `obs_progress`, the sample of the state the returned observation shows (after an end, the new
episode's reset state). `reset()` returns `obs_progress` in its info.
"""

from collections.abc import Callable, Mapping
from typing import Any

import torch

from vecenv_contract.contract import BoxLike, TorchVecEnv

STEP_PROGRESS = "step_progress"
OBS_PROGRESS = "obs_progress"

# Per-env progress tensors to one potential per env.
Potential = Callable[[Mapping[str, torch.Tensor]], torch.Tensor]


class PotentialShaping:
    """A `TorchVecEnv` whose reward is `success_scale * r + gamma * Phi(s') - Phi(s)`, where `r` is the wrapped env's
    reward (its task reward, e.g. 1 on success).

    `Phi(s')` of a terminated step (a success, a diverged simulation) is 0: nothing is bootstrapped after it, so a
    potential kept there would be paid out and could change which policy is best. A time-out keeps the potential of the
    episode's last sample; the learner must bootstrap from that state (`final_obs`). So `terminated` must mean a true
    end: DexMachina also reports the end of the demo as terminated and must not be wrapped as it is. `Phi(s)` of an
    episode's first step is the potential of its reset state. `gamma` must be the discount every method trains with:
    with any other discount, holding a high potential pays a reward of its own. Resetting single envs of the wrapped env
    directly (bypassing this layer) would leave their previous potential stale.
    """

    def __init__(self, env: TorchVecEnv, potential: Potential, gamma: float, success_scale: float) -> None:
        self.env = env
        self.metadata = env.metadata
        self.num_envs = env.num_envs
        self.device = env.device
        self._potential = potential
        self._gamma = gamma
        self._success_scale = success_scale
        self._previous: torch.Tensor | None = None

    @property
    def total_env_steps(self) -> int:
        return self.env.total_env_steps

    @property
    def single_observation_space(self) -> BoxLike:
        return self.env.single_observation_space

    @property
    def single_action_space(self) -> BoxLike:
        return self.env.single_action_space

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        obs, info = self.env.reset(seed, options)
        self._previous = self._potential(_progress(info, OBS_PROGRESS))
        return obs, info

    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        if self._previous is None:
            raise RuntimeError("step() before reset(): the shaping needs the reset state's potential; call reset().")
        obs, reward, terminated, truncated, info = self.env.step(actions)
        after = self._potential(_progress(info, STEP_PROGRESS))
        after = torch.where(terminated, torch.zeros_like(after), after)
        shaped = self._success_scale * reward + self._gamma * after - self._previous
        self._previous = self._potential(_progress(info, OBS_PROGRESS))
        return obs, shaped, terminated, truncated, info

    def close(self) -> None:
        self.env.close()


def _progress(info: Mapping[str, Any], key: str) -> Mapping[str, torch.Tensor]:
    if key not in info:
        raise KeyError(
            f"The env's info has no {key!r}: potential-based shaping needs the env's per-step progress measures "
            f"({STEP_PROGRESS!r} and {OBS_PROGRESS!r}, see this module's docstring). Use an env that reports them, or "
            "train on the env's own reward."
        )
    return info[key]
