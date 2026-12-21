import types
from typing import Any

import torch
from dexmachina.envs.vec_env import EndCauses


class FakeDexEnv:
    """Minimal stand-in for dexmachina's BaseEnv (``use_rl_games=True`` API).

    Mirrors the parts of BaseEnv.step that the wrappers rely on: on a time-out
    both ``terminated`` and ``truncated`` are True, and ``reset_idx`` runs
    inside ``step`` before the (post-reset) observation is returned.

    The observation of env ``i`` after ``t`` steps is ``t + 100 * i`` in every
    dimension, so pre- and post-reset observations are easy to tell apart.
    """

    def __init__(self, num_envs=2, obs_dim=3, action_dim=2, episode_length=3):
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.action_clip = 1.0
        self.max_episode_length = episode_length
        self.t = torch.zeros(num_envs)
        self.rew_dict = {}
        self.received_actions = None
        self._floating_camera: Any = None  # BaseEnv has none unless record_video is on
        self.dist = {"pos_dist": 0.01, "rot_dist": 0.1, "arti_dist": 0.05}
        self.reward = torch.ones(num_envs)
        self.curriculum: Any = None  # BaseEnv has one only when a curriculum is configured
        self.success = {key: torch.ones(num_envs, dtype=torch.bool) for key in ("success_2cm", "success_5cm")}

    def get_observations(self):
        offsets = 100.0 * torch.arange(self.num_envs, dtype=torch.float32)
        return {"policy": (self.t + offsets)[:, None].repeat(1, self.obs_dim)}

    def reset(self):
        self.t.zero_()
        return self.get_observations(), {}

    def reset_idx(self, env_idxs):
        self.t[env_idxs] = 0

    def step(self, actions):
        self.received_actions = actions.clone()
        self.t += 1
        timeout = self.t >= self.max_episode_length
        self.rew_dict = {k: torch.full((self.num_envs,), v) for k, v in self.dist.items()}
        self.rew_dict.update({k: v.clone() for k, v in self.success.items()})
        reset_ids = timeout.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_ids) > 0:
            self.reset_idx(reset_ids)
        return self.get_observations(), self.reward.clone(), timeout.clone(), timeout.clone(), {}


class FakeDexVecEnv:
    """Stand-in for DexMachinaVecEnv over a FakeDexEnv: a time-out is terminated, never truncated."""

    # Like DexMachinaVecEnv: the EnvSpec and reward overrides it was built from, None for an env wrapped directly.
    spec: Any = None
    reward_overrides: Any = None

    def __init__(self, env: FakeDexEnv) -> None:
        self.env = env
        self.num_envs = env.num_envs
        self._final_obs = torch.zeros(env.num_envs, env.obs_dim)
        self.nan_ends = torch.zeros(env.num_envs, dtype=torch.bool)  # the envs that end as a NaN state in a step
        original_reset_idx = env.reset_idx

        def reset_idx(env_idxs):
            self._final_obs[env_idxs] = env.get_observations()["policy"][env_idxs]
            original_reset_idx(env_idxs)

        env.reset_idx = reset_idx

    def reset(self):
        observations, _ = self.env.reset()
        return observations["policy"].clone(), {}

    def step(self, actions):
        observations, reward, terminated, _, _ = self.env.step(actions)
        final_obs = torch.where(terminated[:, None], self._final_obs, observations["policy"])
        no_ends = torch.zeros_like(self.nan_ends)
        end_cause = EndCauses(
            demo_end=no_ends, dropped=no_ends, early_reset=no_ends, maniptrans=no_ends,
            nan=self.nan_ends.clone(), chunk_timeout=no_ends,
        )  # fmt: skip
        info = {"final_obs": final_obs, "log": {}, "end_cause": end_cause}
        return observations["policy"].clone(), reward.clone(), terminated, torch.zeros_like(terminated), info

    def close(self):
        pass


class FakeWandbRun:
    """What ``wandb.init`` returns: records what is logged, the summary and ``finish`` calls."""

    def __init__(self) -> None:
        self.logged: list[dict] = []
        self.summary: dict = {}
        self.finish_calls = 0

    def log(self, data, *args, **kwargs):
        self.logged.append(dict(data))

    def finish(self, *args, **kwargs):
        self.finish_calls += 1


class FakeWandb(types.ModuleType):
    """A ``wandb`` module for ``sys.modules`` (no test reaches W&B): ``init`` is recorded, appends "wandb.init" to the
    caller's ``events`` (so its order against other steps shows) and returns one ``FakeWandbRun``."""

    def __init__(self, events: list[str]) -> None:
        super().__init__("wandb")
        self.events = events
        self.init_calls: list[dict] = []
        self.run = FakeWandbRun()
        self.summary = self.run.summary

    def init(self, *args, **kwargs):
        self.events.append("wandb.init")
        self.init_calls.append(kwargs)
        return self.run

    def define_metric(self, *args, **kwargs):
        pass

    def log(self, data, *args, **kwargs):
        self.run.log(data)

    def finish(self, *args, **kwargs):
        self.run.finish()
