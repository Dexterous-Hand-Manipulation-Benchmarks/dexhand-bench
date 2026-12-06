"""The vector-env contract: what an env returns, and the end causes behind `terminated` and `truncated`."""

from abc import ABC, abstractmethod
from typing import Any, Protocol

import torch

# gymnasium.vector.AutoresetMode.SAME_STEP.value; the enum does not exist in gymnasium 0.29 (the fasttd3 extra).
AUTORESET_SAME_STEP = "SameStep"


class EndCauses(ABC):
    """Why each env's episode ended in one step; subclasses hold one bool tensor of shape (num_envs,) per cause."""

    __slots__ = ()

    @property
    @abstractmethod
    def terminated(self) -> torch.Tensor:
        """Envs whose episode ended by the task."""

    @property
    @abstractmethod
    def truncated(self) -> torch.Tensor:
        """Envs whose episode was cut off (time limit), not ended by the task."""


class TorchVecEnv(Protocol):
    """A vector env with torch tensors on `device` and autoreset mode `AUTORESET_SAME_STEP`.

    `step` returns `(obs, reward, terminated, truncated, info)`. For envs that ended in the step, `obs` is already the
    first observation of the new episode. `info` has `final_obs` (the ended episode's last observation; the same as
    `obs` for envs that did not end), `_final_obs` (bool mask of the ended envs), `end_cause` (an `EndCauses`) and
    `log` (dict of per-env statistics). Tensors it returns must not be overwritten by later steps.
    """

    metadata: dict[str, Any]
    num_envs: int
    device: str
    total_env_steps: int

    # Box-like: `shape`, `low` and `high` per dimension, indexable (a gymnasium Box, or a tuple of tensors). Typed Any
    # because `cached_property` spaces do not match a Protocol attribute and gymnasium is an optional dependency.
    single_observation_space: Any
    single_action_space: Any

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[torch.Tensor, dict[str, Any]]: ...

    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]: ...

    def close(self) -> None: ...
