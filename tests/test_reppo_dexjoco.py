"""REPPO on DexJoCo: the wrapper around the worker pool, the env builder, the settings a run is refused for, and the
trainer's targets at the two kinds of episode end.

The wrapper and the targets are tested on a scripted pool without workers; the builder and the training run use real
worker processes on dexjoco_env's fake simulation. No MuJoCo.
"""

import json
import math
import re
import sys
from collections.abc import Callable, Iterator
from dataclasses import asdict, replace
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch

# Skip only where the reppo extra is not installed; any other import error (e.g. a broken jaxlib) must fail loudly.
reppo = pytest.importorskip("src.jaxrl.reppo", reason="needs the reppo extra", exc_type=ModuleNotFoundError)
fake_sim = pytest.importorskip("dexjoco_env.fake_sim", reason="needs the dexjoco_env package")
import jax  # noqa: E402  (after the skip: needs the reppo extra)
import src.env_utils.dexjoco_env as reppo_dexjoco  # noqa: E402  # pyright: ignore[reportMissingImports]
from dexjoco_env import staged_reward  # noqa: E402
from dexjoco_env.pool import DexJocoVecEnv, EndCauses  # noqa: E402
from dexjoco_env.version import CheckoutState  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from hydra.core.global_hydra import GlobalHydra  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from vecenv_contract import AUTORESET_SAME_STEP, BoxSpace  # noqa: E402
from vecenv_contract.shaping import PotentialShaping  # noqa: E402

from dexhand_bench.wandb_logger import UniversalLogger  # noqa: E402  (needs the real wandb)
from fakes import FakeWandb  # noqa: E402  (imports dexmachina)

REPPO_CONFIG_DIR = Path(reppo.__file__).resolve().parents[2] / "config"

# Neither REPPO's default 0.99 nor the fake simulation's, so a run that ignores the task's discount shows.
TASK_GAMMA = 0.95
SPEC = replace(fake_sim.fake_spec(), gamma=TASK_GAMMA)
OBS_DIM, ACTION_DIM, HORIZON_STEPS = SPEC.observation.dim, SPEC.action.dim, SPEC.horizon
MEASURES = [measure.name for measure in SPEC.progress]
LOG_KEYS = sorted(["nan", "success", *MEASURES])
SUCCESS_STEP = 3
WORKER_MUJOCO = "9.8.7"  # not this environment's
HEAD, OTHER_HEAD, SIMULATOR_HEAD = "a1" * 20, "b2" * 20, "c3" * 20
CHECKOUT: dict[str, Any] = {
    "head": HEAD, "simulator_head": SIMULATOR_HEAD, "simulator_pinned": SIMULATOR_HEAD, "uncommitted": [],
    "simulator_has_exactly_our_patches": True, "problems": [],
}  # fmt: skip

RUN, SUCCESS, HORIZON, NAN = "run", "success", "horizon", "nan"

RUN_SEED = 7
NUM_ENVS, NUM_STEPS, ITERATIONS = 2, 8, 3
RUN_STEPS = NUM_ENVS * NUM_STEPS * ITERATIONS
NUM_EVAL_ENVS, NUM_CURVE_SCENES = 3, 2
WANDB_RUN = {"id": "abc123", "project": "test", "entity": "team"}
FAKE_TASK = ("env.task=fake", "env.hand=fake", "env.device=cpu", f"env.worker_python={sys.executable}")


# --- a pool that follows a script ---------------------------------------------------------------------------------


class ScriptedPool:
    """The outputs of `DexJocoVecEnv` without workers: step t ends env i as `ends[t][i]` says, with `rewards[t][i]`.

    The observation is [env, episode, step in the episode, 0.5], so the ended episode's last one, which only
    `final_obs` has, differs from the new episode's first. With `constant_obs` every returned observation is the same.
    """

    metadata: dict[str, Any] = {"autoreset_mode": AUTORESET_SAME_STEP}

    def __init__(self, ends, rewards=None, constant_obs: bool = False) -> None:
        self.spec = SPEC
        self.device = "cpu"
        self.obs_dim, self.action_dim = OBS_DIM, ACTION_DIM
        self.single_observation_space = BoxSpace.uniform(OBS_DIM, -math.inf, math.inf)
        self.single_action_space = BoxSpace.uniform(ACTION_DIM, -1.0, 1.0)
        self.total_env_steps = 0
        self.actions: list[torch.Tensor] = []
        self.poison: tuple[str, float] | None = None
        self.load(ends, rewards, constant_obs)

    def load(self, ends, rewards=None, constant_obs: bool = False) -> None:
        self.ends = ends
        self.num_envs = len(ends[0])
        self.rewards = rewards if rewards is not None else [[0.0] * self.num_envs for _ in ends]
        self.constant_obs = constant_obs

    def _observation(self) -> torch.Tensor:
        rows = [[env, self.episode[env], self.length[env], 0.5] for env in range(self.num_envs)]
        obs = torch.tensor(rows, dtype=torch.float32)
        return torch.full_like(obs, 0.5) if self.constant_obs else obs

    @staticmethod
    def _progress(lengths: list[int]) -> dict[str, torch.Tensor]:
        """Every measure grows with the episode's length, each at its own rate."""
        lengths_tensor = torch.tensor(lengths, dtype=torch.float32)
        return {name: (rate + 1) * lengths_tensor for rate, name in enumerate(MEASURES)}

    def _poisoned(self, name: str, values: torch.Tensor) -> torch.Tensor:
        if self.poison is not None and self.poison[0] == name:
            values = values.clone()
            values.view(-1)[-1] = self.poison[1]
        return values

    def reset(self, seed=None, options=None):
        assert seed is None and options is None, "DexJocoVecEnv.reset takes no seed or options"
        self.t = 0
        self.episode, self.length = [0] * self.num_envs, [0] * self.num_envs
        return self._poisoned("obs", self._observation()), {"obs_progress": self._progress(self.length)}

    def step(self, actions):
        assert actions.shape == (self.num_envs, ACTION_DIM)
        self.actions.append(actions.clone())
        ends = self.ends[self.t]
        reward = torch.tensor(self.rewards[self.t], dtype=torch.float32)
        self.t += 1
        self.total_env_steps += self.num_envs
        self.length = [length + 1 for length in self.length]
        final_obs, lengths = self._observation(), list(self.length)
        for env, end in enumerate(ends):
            if end != RUN:
                self.episode[env] += 1
                self.length[env] = 0
        ended = torch.tensor([end != RUN for end in ends])
        success, horizon, nan = (torch.tensor([end == cause for end in ends]) for cause in (SUCCESS, HORIZON, NAN))
        causes = EndCauses(success=success, horizon=horizon, nan=nan)
        at_end = {"nan": nan.float(), "success": success.float(),
                  "episode_length": torch.tensor(lengths, dtype=torch.float32), **self._progress(lengths)}  # fmt: skip
        info = {
            "final_obs": final_obs, "_final_obs": ended, "end_cause": causes,
            "log": {name: torch.where(ended, values, torch.nan) for name, values in at_end.items()},
            "step_progress": self._progress(lengths), "obs_progress": self._progress(self.length),
        }  # fmt: skip
        obs = self._poisoned("obs", self._observation())
        return obs, self._poisoned("reward", reward), causes.terminated, causes.truncated, info

    def close(self) -> None:
        pass


def _wrap(vec_env):
    return reppo_dexjoco.DexJocoWrapper(vec_env, SPEC, TASK_GAMMA, {})


def _key():
    return jax.random.PRNGKey(0)


def _call(fn, call):
    return jax.jit(fn) if call == "jit" else fn


def _action(num_envs: int) -> np.ndarray:
    return np.linspace(-0.9, 0.9, num_envs * ACTION_DIM, dtype=np.float32).reshape(num_envs, ACTION_DIM)


direct_and_jit = pytest.mark.parametrize("call", ["direct", "jit"])


# --- the wrapper ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("shaped", [False, True], ids=["pool", "shaped"])
def test_the_wrapper_exposes_the_tasks_sizes_horizon_and_discount(shaped):
    # catches: sizes read from attributes that only the bare pool has, the discount or horizon from REPPO's config, the
    # pool's episode_length reported a second time next to the trainer's own
    vec_env: Any = ScriptedPool([[RUN] * 3])
    if shaped:
        vec_env = PotentialShaping(vec_env, lambda progress: progress[MEASURES[0]], TASK_GAMMA, 10.0)
    wrapper = _wrap(vec_env)
    assert wrapper.env is vec_env and wrapper.spec == SPEC
    assert (wrapper.num_envs, wrapper.obs_dim, wrapper.action_dim) == (3, OBS_DIM, ACTION_DIM)
    assert (wrapper.max_episode_steps, wrapper.gamma) == (HORIZON_STEPS, TASK_GAMMA)
    assert [space.shape for space in wrapper.observation_space(None)] == [(OBS_DIM,)] * 2, "critic obs = actor obs"
    assert wrapper.action_space(None).shape == (ACTION_DIM,)
    assert sorted(wrapper.extra_log_keys) == LOG_KEYS, "the pool's log names without episode_length"


@direct_and_jit
def test_only_the_horizon_is_truncated_and_the_next_observation_is_the_new_episodes(call):
    # catches: the horizon reported as terminal (or a success or NaN end as truncated), final_obs returned as the next
    # observation, an action changed on its way
    pool = ScriptedPool([[RUN] * 4, [SUCCESS, HORIZON, NAN, RUN]], [[0.0] * 4, [1.0, 0.25, 0.0, -0.5]])
    wrapper = _wrap(pool)
    obs, critic_obs, state = _call(wrapper.reset, call)(_key())
    step, action = _call(wrapper.step, call), _action(4)
    np.testing.assert_array_equal(obs, [[env, 0, 0, 0.5] for env in range(4)])
    np.testing.assert_array_equal(critic_obs, obs)
    _, _, state, _, done, _ = step(_key(), state, action)
    assert np.asarray(done).tolist() == [False] * 4 and np.asarray(state.truncated).tolist() == [0.0] * 4

    obs, critic_obs, state, reward, done, _ = jax.block_until_ready(step(_key(), state, action))
    np.testing.assert_array_equal(pool.actions[-1].numpy(), action)
    assert np.asarray(done).tolist() == [True, True, True, False], "success, horizon and NaN end the episode"
    for name, value in {"state.truncated": state.truncated, "truncation": state.info["truncation"]}.items():
        assert np.asarray(value).tolist() == [0.0, 1.0, 0.0, 0.0], f"{name}: the horizon alone"
    assert np.asarray(reward).tolist() == [1.0, 0.25, 0.0, -0.5]
    np.testing.assert_array_equal(obs, [[0, 1, 0, 0.5], [1, 1, 0, 0.5], [2, 1, 0, 0.5], [3, 0, 2, 0.5]])
    np.testing.assert_array_equal(critic_obs, obs)


@direct_and_jit
def test_the_log_is_the_mean_of_every_envs_last_finished_episode_and_nan_before_the_first(call):
    # catches: 0 before the first end, the mean over the envs that ended in this step (NaN in most steps), over all
    # episodes so far, or counting an env without a finished episode as 0
    ends = [[RUN, RUN], [SUCCESS, RUN], [RUN, HORIZON], [RUN, RUN], [HORIZON, RUN], [RUN, NAN]]
    # Episode lengths at the ends: env 0 has 2 and 3 steps, env 1 has 3 and 3; a measure is its rate times the length.
    expected = [
        {"success": None, "nan": None, "length": None},
        {"success": 1.0, "nan": 0.0, "length": 2.0},
        {"success": 0.5, "nan": 0.0, "length": 2.5},
        {"success": 0.5, "nan": 0.0, "length": 2.5},
        {"success": 0.0, "nan": 0.0, "length": 3.0},
        {"success": 0.0, "nan": 0.5, "length": 3.0},
    ]
    wrapper = _wrap(ScriptedPool(ends))
    _, _, state = _call(wrapper.reset, call)(_key())
    step = _call(wrapper.step, call)
    for number, values in enumerate(expected, start=1):
        _, _, state, _, _, info = jax.block_until_ready(step(_key(), state, _action(2)))
        assert sorted(info) == LOG_KEYS
        length = values.pop("length")
        for rate, name in enumerate(MEASURES):
            values[name] = None if length is None else (rate + 1) * length
        for name, value in values.items():
            logged = np.asarray(info[name])
            assert logged.dtype == np.float32 and logged.shape == (2,), f"info[{name!r}]: one float32 per env"
            wanted = [math.nan if value is None else value] * 2
            np.testing.assert_allclose(logged, wanted, rtol=1e-6, err_msg=f"{name} after step {number}")


def _assert_stops(call, named: str) -> None:
    with pytest.raises(Exception) as excinfo:
        jax.block_until_ready(call())
    # JAX wraps an error of a host callback and quotes its traceback, so look only at the ValueError's own line.
    error = f"{excinfo.type.__name__}: {excinfo.value}"
    assert re.search(rf"ValueError: .*({named})", error), f"no ValueError that names {named} in: {error}"


@pytest.mark.parametrize("bad_value", [math.nan, math.inf])
@pytest.mark.parametrize(("what", "named"), [("obs", "observation|obs"), ("reward", "reward")])
@direct_and_jit
def test_a_non_finite_observation_or_reward_stops_the_run(call, what, named, bad_value):
    # catches: no check (one NaN row reaches every env through the observation statistics), a check of NaN only, a check
    # that is lost under jit
    pool = ScriptedPool([[RUN, RUN]] * 2)
    wrapper = _wrap(pool)
    _, _, state = _call(wrapper.reset, call)(_key())
    step = _call(wrapper.step, call)
    _, _, state, *_ = jax.block_until_ready(step(_key(), state, _action(2)))  # finite values are fine
    pool.poison = (what, bad_value)
    _assert_stops(lambda: step(_key(), state, _action(2)), named)


def test_a_non_finite_reset_observation_stops_the_run():
    # catches: checking the observations of step() only
    pool = ScriptedPool([[RUN, RUN]])
    pool.poison = ("obs", math.nan)
    wrapper = _wrap(pool)
    _assert_stops(lambda: wrapper.reset(_key()), "observation|obs")


# --- the trainer's targets on the wrapper ---------------------------------------------------------------------------

TARGET_ENVS, TARGET_STEPS = 2, 4


@pytest.fixture(scope="module")
def train_on() -> Callable[..., tuple[dict[str, bytes], float]]:
    """Trains one iteration of the real trainer on a scripted pool: (network weights by path, mean critic target).

    Compiled once: the pool sits behind host callbacks, so another script needs no new compilation. The entropy
    temperature is close to 0, which leaves reward and bootstrap in the targets. The critic is the categorical one
    (HL-Gauss) of the DexJoCo config, wide enough that no target is clipped; on a symmetric support an untrained one
    gives exactly 0, which would hide a missing bootstrap.
    """
    pool = ScriptedPool([[RUN] * TARGET_ENVS] * TARGET_STEPS)
    cfg = reppo.ReppoConfig(
        lr=3e-2, gamma=TASK_GAMMA, total_time_steps=TARGET_ENVS * TARGET_STEPS, num_steps=TARGET_STEPS, lmbda=0.95,
        lmbda_min=0.5, num_mini_batches=1, num_envs=TARGET_ENVS, num_epochs=1, max_grad_norm=0.5, normalize_env=True,
        polyak=1.0, exploration_noise_min=1.0, exploration_noise_max=1.0, exploration_base_envs=0, ent_start=1e-12,
        ent_target_mult=0.5, kl_start=0.01, num_eval=1, max_episode_steps=HORIZON_STEPS, critic_hidden_dim=16,
        actor_hidden_dim=16, hl_gauss=True, num_bins=51, vmin=-10, vmax=30,
    )  # fmt: skip
    train_fn = reppo.make_train_fn(cfg, _wrap(pool), log_callback=lambda state, metrics: None, evaluate=False)
    compiled = jax.jit(train_fn, static_argnums=(1,))

    def train(ends, rewards, constant_obs=False):
        pool.load(ends, rewards, constant_obs)
        state, metrics = jax.block_until_ready(compiled(_key(), cfg))
        weights = {
            network + jax.tree_util.keystr(path): np.asarray(leaf).tobytes()
            for network in ("actor", "critic")
            for path, leaf in jax.tree_util.tree_leaves_with_path(getattr(state, network).params)
        }
        return weights, float(metrics["train/target_values"][0, 0])

    return train


def test_the_horizon_rows_reward_reaches_no_weight_and_the_rows_around_it_do(train_on):
    # catches: the horizon reported as terminal or its truncation lost (the row then trains the critic with its reward
    # as the target), the horizon row's return mixed into the row before it, a success masked like a horizon
    ends = [[RUN, RUN], [RUN, SUCCESS], [HORIZON, RUN], [RUN, RUN]]
    rewards = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]]
    base, _ = train_on(ends, rewards)

    def weights_with_another_reward(row, env):
        changed = [list(values) for values in rewards]
        changed[row][env] += 5.0
        return train_on(ends, changed)[0]

    assert train_on(ends, rewards)[0] == base, "training is not repeatable: this tests nothing"
    assert weights_with_another_reward(2, 0) == base, "the horizon row entered a loss"
    for row, env, what in ((1, 0, "before the horizon"), (3, 0, "after the horizon"), (1, 1, "of the success")):
        assert weights_with_another_reward(row, env) != base, f"the row {what} trains no weight"


def test_a_success_rows_target_is_its_reward(train_on):
    # catches: a success reported as truncated or as no end (its target then has a bootstrap)
    rewards = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.9]]
    _, mean_target = train_on([[SUCCESS] * 2] * TARGET_STEPS, rewards)
    assert mean_target == pytest.approx(np.mean(rewards), abs=1e-5)


def test_the_row_before_a_horizon_bootstraps_from_the_critic(train_on):
    # Constant observations: the two runs differ only in whether the first row ends with a success.
    # catches: the row before the horizon cut off as well (its target is then its reward, as after a success)
    rewards = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.9]]
    rest = [[HORIZON] * 2, [SUCCESS] * 2, [SUCCESS] * 2]
    _, running = train_on([[RUN] * 2, *rest], rewards, constant_obs=True)
    _, ended = train_on([[SUCCESS] * 2, *rest], rewards, constant_obs=True)
    assert abs(running - ended) > 1e-3, "the row before the horizon has no bootstrap"


# --- the config ----------------------------------------------------------------------------------------------------


def compose_dexjoco(*overrides: str):
    """The primary DexJoCo config as main() hands it to run()."""
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(REPPO_CONFIG_DIR), version_base=None):
        cfg = compose(config_name="reppo_dexjoco", overrides=list(overrides))
    cfg.hyperparameters = OmegaConf.merge(cfg.hyperparameters, cfg.experiment_overrides.hyperparameters)
    return cfg


def test_the_default_config_holds_the_decided_settings_and_passes_the_check():
    # catches: REPPO's own defaults left in place (10 trials, vmax 150, ent_start 0.01, gamma 0.99, obs_norm_eps 0.01),
    # a step budget that the trainer would cut to fewer iterations
    cfg = compose_dexjoco("env.worker_python=/some/python")
    env, hyper = cfg.env, cfg.hyperparameters
    assert (env.type, env.reward, env.online_eval) == ("dexjoco", "success", False)
    assert (env.num_eval_envs, env.num_curve_scenes) == (5, 50)
    assert (hyper.vmin, hyper.vmax, hyper.num_bins, hyper.ent_start, hyper.num_envs) == (-2, 2, 301, 2.5e-4, 32)
    assert hyper.gamma is None, "null: the task's discount"
    assert (hyper.total_time_steps, hyper.num_steps, hyper.num_mini_batches) == (10_000_000, 1250, 80)
    assert (hyper.lmbda, hyper.num_eval) == (0.98, 10)
    assert hyper.obs_norm_eps == 1e-4, "the food's position has a std of about 1 cm"
    assert (cfg.num_trials, cfg.num_seeds, bool(cfg.diagnostic)) == (1, 1, False)
    assert hyper.total_time_steps % (hyper.num_envs * hyper.num_steps) == 0, "not a whole number of iterations"
    reppo_dexjoco.check_run_settings(cfg)


def test_every_env_setting_that_a_run_may_choose_passes_the_check():
    # catches: a list of known keys that misses one
    cfg = compose_dexjoco(
        *FAKE_TASK, "env.name=other", "env.reward=success", "env.num_eval_envs=2", "env.num_curve_scenes=7",
        "env.reward_scaling=1.0", "env.vmin=-1", "env.vmax=3", "seed=3",
    )  # fmt: skip
    reppo_dexjoco.check_run_settings(cfg)


# --- make_dexjoco_env and run() on real workers --------------------------------------------------------------------


class FakePools:
    """`build_pool` on the fake simulation, and the checkout. Keeps the pools, their arguments and their processes."""

    def __init__(self, patch: pytest.MonkeyPatch) -> None:
        self.factory = fake_sim.FakeFactory(SPEC, success_step=SUCCESS_STEP, success_step_spread=4)
        self.checkout = dict(CHECKOUT)
        self.edit_pool: Callable[[Any], None] = lambda pool: None
        self.pools: list[Any] = []
        self.arguments: list[dict[str, Any]] = []
        self.processes: list[Any] = []  # close() empties the pool's own list
        patch.setattr(reppo_dexjoco, "build_pool", self.build_pool)
        patch.setattr(reppo_dexjoco, "dexjoco_checkout", self.dexjoco_checkout)
        patch.setattr(reppo_dexjoco, "worker_mujoco_version", lambda worker_python: WORKER_MUJOCO)

    def dexjoco_checkout(self, worker_python):
        return dict(self.checkout)

    def build_pool(self, cfg_env, num_envs, run_seed, device, record_poses=False):
        pool = DexJocoVecEnv(self.factory, sys.executable, num_envs, run_seed, str(device), record_poses=record_poses)
        self.pools.append(pool)
        self.arguments.append({"num_envs": num_envs, "run_seed": run_seed, "device": str(device),
                               "worker_python": cfg_env.worker_python, "record_poses": record_poses})  # fmt: skip
        self.processes += pool._processes
        self.edit_pool(pool)
        return pool

    def close(self) -> None:
        for pool in self.pools:
            pool.close()


@pytest.fixture
def fake_pools(monkeypatch) -> Iterator[FakePools]:
    pools = FakePools(monkeypatch)
    yield pools
    pools.close()


def _build_cfg(*overrides: str):
    return compose_dexjoco(*FAKE_TASK, f"seed={RUN_SEED}", f"hyperparameters.num_envs={NUM_ENVS}", *overrides)


def _first_rewards(wrapper, steps: int) -> list[float]:
    """Env 0's rewards for zero actions."""
    _, _, state = wrapper.reset(_key())
    rewards = []
    for _ in range(steps):
        _, _, state, reward, _, _ = wrapper.step(_key(), state, np.zeros((NUM_ENVS, ACTION_DIM), np.float32))
        rewards.append(float(reward[0]))
    return rewards


def test_the_builder_trains_one_pool_of_the_runs_envs_and_describes_it_in_plain_json(fake_pools):
    # catches: another seed or number of envs, poses recorded in training, this process's mujoco version, tuples, enums
    # or NaN in the description (json.dumps then fails, or it compares unequal after a round trip)
    wrapper = reppo_dexjoco.make_dexjoco_env(_build_cfg())
    assert isinstance(wrapper, reppo_dexjoco.DexJocoWrapper)
    assert fake_pools.arguments == [{"num_envs": NUM_ENVS, "run_seed": RUN_SEED, "device": "cpu",
                                     "worker_python": sys.executable, "record_poses": False}]  # fmt: skip
    assert wrapper.gamma == TASK_GAMMA, "gamma null: the task's"
    described = wrapper.describe()
    assert json.loads(json.dumps(described, allow_nan=False)) == described, "not plain JSON types"
    assert (described["kind"], described["dexjoco_env"]) == ("dexjoco", CHECKOUT)
    assert described["worker_mujoco"] == WORKER_MUJOCO, "the workers' simulator, for the evaluation to compare"
    spec = described["spec"]
    assert (spec["task"], spec["horizon"], spec["gamma"]) == ("fake", HORIZON_STEPS, TASK_GAMMA)
    assert spec["end_semantics"].upper() == "SUCCESS_TERMINATES_HORIZON_TRUNCATES"
    assert spec["seeds"]["train_start"] == fake_sim.FAKE_TRAIN_START, "the evaluation checks its scenes against it"


def test_the_tasks_own_discount_is_accepted_and_another_one_refused(fake_pools):
    # catches: training with a discount other than the shared task's, or refusing every explicit value
    wrapper = reppo_dexjoco.make_dexjoco_env(_build_cfg(f"hyperparameters.gamma={TASK_GAMMA}"))
    assert wrapper.gamma == TASK_GAMMA
    with pytest.raises(ValueError, match="gamma") as refusal:
        reppo_dexjoco.make_dexjoco_env(_build_cfg("hyperparameters.gamma=0.99"))
    assert "0.99" in str(refusal.value) and str(TASK_GAMMA) in str(refusal.value), "names both discounts"


def _wrist_food_distance(progress):
    return progress[fake_sim.WRIST_FOOD_DISTANCE]


def test_the_staged_reward_is_shaped_with_the_tasks_discount_and_success_is_the_pools_own(fake_pools, monkeypatch):
    # catches: env.reward ignored, shaping with REPPO's 0.99, a success not scaled, the same description for both
    monkeypatch.setitem(staged_reward.STAGED_POTENTIALS, SPEC.task, _wrist_food_distance)
    fake_pools.factory = fake_sim.FakeFactory(SPEC, success_step=2)
    scale, start = staged_reward.SUCCESS_SCALE, fake_sim.FAKE_START_DISTANCE
    plain = reppo_dexjoco.make_dexjoco_env(_build_cfg())
    # The narrowest range that clips neither end.
    staged_cfg = _build_cfg("env.reward=staged", f"hyperparameters.vmin={-scale / 2}", f"hyperparameters.vmax={scale}")
    staged = reppo_dexjoco.make_dexjoco_env(staged_cfg)
    assert _first_rewards(plain, 2) == [0.0, 1.0]
    # The fake's wrist-food distance is `start` at the reset and falls by 1 per step; a success ends at potential 0.
    assert _first_rewards(staged, 2) == pytest.approx([TASK_GAMMA * (start - 1) - start, scale - (start - 1)])
    assert plain.describe()["reward"] != staged.describe()["reward"]


@pytest.mark.parametrize(
    ("has_potential", "vmin", "vmax", "named"),
    [(False, -10, 12, "potential"), (True, -10, 9.5, "vmax"), (True, -2, 12, "vmin"), (True, -4.5, 12, "vmin")],
    ids=["no-potential", "success-clipped", "loss-clipped", "loss-just-clipped"],
)
def test_the_staged_reward_is_refused_where_it_cannot_work(fake_pools, monkeypatch, has_potential, vmin, vmax, named):
    # A success is worth SUCCESS_SCALE = 10, and losing the highest potential costs half of it.
    # catches: falling back to the success reward, checking one end of the critic's range only, comparing env.vmin and
    # env.vmax (wide enough here) instead of the critic's
    if has_potential:
        monkeypatch.setitem(staged_reward.STAGED_POTENTIALS, SPEC.task, _wrist_food_distance)
    assert staged_reward.SUCCESS_SCALE == 10, "the cases were chosen for 10"
    critic = (f"hyperparameters.vmin={vmin}", f"hyperparameters.vmax={vmax}")
    cfg = _build_cfg("env.reward=staged", "env.vmin=-100", "env.vmax=100", *critic)
    with pytest.raises(ValueError, match=named):
        reppo_dexjoco.make_dexjoco_env(cfg)
    assert all(process.poll() is not None for process in fake_pools.processes), "a worker outlived the refusal"


def test_an_unknown_reward_is_refused(fake_pools):
    # catches: training on the success reward under another name
    with pytest.raises(ValueError, match="dense"):
        reppo_dexjoco.make_dexjoco_env(_build_cfg("env.reward=dense"))


class OtherEndRule(Enum):
    EVERY_END_TERMINATES = "every_end_terminates"


class Interrupting:
    """A spec that is interrupted when it is first read, as by Ctrl-C during the start."""

    def __getattr__(self, name):
        raise KeyboardInterrupt


def _another_end_rule(pool):
    pool.spec = replace(pool.spec, end_semantics=OtherEndRule.EVERY_END_TERMINATES)


def _another_discount(pool):
    pool.spec = replace(pool.spec, gamma=0.5)


def _interrupt(pool):
    pool.spec = Interrupting()


@pytest.mark.parametrize(
    ("edit_pool", "error", "named"),
    [
        (_another_end_rule, ValueError, "EVERY_END_TERMINATES"),
        (_another_discount, ValueError, "gamma"),
        (_interrupt, KeyboardInterrupt, None),
    ],
    ids=["end-rule", "discount", "interrupt"],
)
def test_a_start_that_fails_after_the_pool_was_built_leaves_no_worker(fake_pools, edit_pool, error, named):
    # catches: another end rule trained on, workers left running by a refusal, cleaning up on Exception only
    fake_pools.edit_pool = edit_pool
    with pytest.raises(error, match=named):
        reppo_dexjoco.make_dexjoco_env(_build_cfg(f"hyperparameters.gamma={TASK_GAMMA}"))
    assert len(fake_pools.processes) == NUM_ENVS, "it failed before the pool: this tests nothing"
    assert all(process.poll() is not None for process in fake_pools.processes)


@pytest.fixture
def run_dir(monkeypatch, tmp_path) -> Path:
    """The working directory of a run() that is refused; no W&B run is started from it."""
    fake_wandb = FakeWandb([])
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    monkeypatch.setattr(reppo, "wandb", fake_wandb)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    ("override", "named"),
    [
        ("num_trials=2", "num_trials"),
        ("num_trials=0", "num_trials"),
        ("num_seeds=2", "num_seeds"),
        ("env.online_eval=true", "online_eval"),
        ("env.reward_scaling=0.5", "reward_scaling"),
        ("+env.clip=box-30-230", "clip"),
        ("+env.success_step=3", "success_step"),
    ],
)
def test_run_refuses_a_setting_before_the_pool_also_for_a_diagnostic_run(fake_pools, run_dir, override, named):
    # catches: a setting that is silently ignored, a check that diagnostic=true switches off, a check after the start
    with pytest.raises(ValueError, match=named):
        reppo.run(_build_cfg("diagnostic=true", override), None)
    assert fake_pools.pools == []


def test_run_without_a_worker_interpreter_is_refused_before_the_pool(fake_pools, run_dir):
    # catches: a default interpreter (this process's own has no simulator)
    cfg = compose_dexjoco("env.task=fake", "env.hand=fake", "env.device=cpu")
    with pytest.raises(Exception, match="worker_python"):
        reppo.run(cfg, None)
    assert fake_pools.pools == []


PROBLEMS = ["uncommitted change:  M pool.py", "simulator at c3c3c3 but the repository pins d4d4d4"]


def test_a_checkout_with_problems_is_refused_before_the_pool_unless_the_run_is_diagnostic(fake_pools):
    # catches: training for days on code whose score is not reportable, a refusal that names only the first problem
    fake_pools.checkout["problems"] = PROBLEMS
    with pytest.raises((RuntimeError, ValueError), match="diagnostic") as refusal:
        reppo_dexjoco.make_dexjoco_env(_build_cfg())
    assert all(problem in str(refusal.value) for problem in PROBLEMS)
    assert fake_pools.pools == []
    wrapper = reppo_dexjoco.make_dexjoco_env(_build_cfg("diagnostic=true"))
    assert wrapper.describe()["dexjoco_env"]["problems"] == PROBLEMS, "a diagnostic run records them"


def _interpreter_that_reports(tmp_path: Path, state: CheckoutState) -> str:
    """This interpreter, but `-m dexjoco_env.version` answers with `state`."""
    answer, script = tmp_path / "version.json", tmp_path / "python"
    answer.write_text(json.dumps(asdict(state)))
    script.write_text(
        f'#!/bin/sh\ncase "$*" in *dexjoco_env.version*) cat "{answer}"; exit 0;; esac\nexec "{sys.executable}" "$@"\n'
    )
    script.chmod(0o755)
    return str(script)


@pytest.mark.parametrize("same", [True, False], ids=["same", "other"])
def test_workers_on_another_checkout_than_this_process_are_refused_before_the_pool(monkeypatch, tmp_path, same):
    # catches: recording this process's checkout while the workers run other code, or trusting the workers' alone
    here = CheckoutState(HEAD, SIMULATOR_HEAD, SIMULATOR_HEAD, (), True)
    monkeypatch.setattr("dexjoco_env.version.checkout_state", lambda: here)
    monkeypatch.setattr(reppo_dexjoco, "checkout_state", lambda: here, raising=False)
    built = []

    def build_pool(cfg_env, num_envs, run_seed, device, record_poses=False):
        built.append(DexJocoVecEnv(fake_sim.FakeFactory(SPEC), sys.executable, num_envs, run_seed, str(device)))
        return built[-1]

    monkeypatch.setattr(reppo_dexjoco, "build_pool", build_pool)
    python = _interpreter_that_reports(tmp_path, here if same else replace(here, head=OTHER_HEAD))
    cfg = _build_cfg(f"env.worker_python={python}", "diagnostic=true")
    try:
        if same:
            assert reppo_dexjoco.make_dexjoco_env(cfg).describe()["dexjoco_env"] == CHECKOUT
            assert len(built) == 1
        else:
            with pytest.raises((RuntimeError, ValueError), match=OTHER_HEAD[:7]):
                reppo_dexjoco.make_dexjoco_env(cfg)
            assert built == []
    finally:
        for pool in built:
            pool.close()


# --- a whole training run ------------------------------------------------------------------------------------------


def train_dexjoco_run(run_dir: Path, patch: pytest.MonkeyPatch) -> SimpleNamespace:
    """`python -m src.jaxrl.reppo --config-name=reppo_dexjoco ...` in this process, on the fake simulation.

    W&B is a fake that looks online, so the run dir has a wandb_run.json. Checkpoints after 16, 32 and 48 env steps.
    """
    pools = FakePools(patch)
    fake_wandb, logger, trainer_configs = FakeWandb([]), Mock(), []
    vars(fake_wandb.run).update(WANDB_RUN, offline=False, disabled=False, name="a run")
    real_make_train_fn = reppo.make_train_fn

    def make_train_fn(cfg, *args, **kwargs):
        trainer_configs.append(cfg)
        return real_make_train_fn(cfg, *args, **kwargs)

    patch.setitem(sys.modules, "wandb", fake_wandb)
    patch.setattr(reppo, "wandb", fake_wandb)
    patch.setattr(UniversalLogger, "install", logger)
    patch.setattr(reppo, "make_train_fn", make_train_fn)
    patch.setenv("HYDRA_FULL_ERROR", "1")
    patch.chdir(run_dir.parent)
    hyperparameters = {
        "num_envs": NUM_ENVS, "num_steps": NUM_STEPS, "total_time_steps": RUN_STEPS, "num_mini_batches": 2,
        "num_epochs": 1, "num_eval": ITERATIONS, "num_bins": 11, "actor_hidden_dim": 16, "critic_hidden_dim": 16,
    }  # fmt: skip
    patch.setattr(sys, "argv", [
        "reppo.py", f"--config-path={REPPO_CONFIG_DIR}", "--config-name=reppo_dexjoco",
        f"hydra.run.dir={run_dir}", "hydra.job.chdir=True",
        "hydra/job_logging=disabled", "hydra/hydra_logging=disabled", *FAKE_TASK, f"seed={RUN_SEED}",
        f"env.num_eval_envs={NUM_EVAL_ENVS}", f"env.num_curve_scenes={NUM_CURVE_SCENES}",
        *(f"hyperparameters.{key}={value}" for key, value in hyperparameters.items()),
    ])  # fmt: skip
    GlobalHydra.instance().clear()
    try:
        reppo.main()
        env_steps = [pool.total_env_steps for pool in pools.pools]
    finally:
        pools.close()
    return SimpleNamespace(run_dir=run_dir, pools=pools, env_steps=env_steps, wandb=fake_wandb, logger=logger,
                           trainer_configs=trainer_configs)  # fmt: skip


@pytest.fixture(scope="module")
def finished_run(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        yield train_dexjoco_run(tmp_path_factory.mktemp("trained") / "run", patch)


def test_a_run_trains_with_the_tasks_discount_and_the_configs_normaliser_and_records_them_with_the_env(finished_run):
    # catches: gamma null (or REPPO's default) in the config that was saved or in the one that trains, REPPO's episode
    # length instead of the task's horizon, a provenance without the env, ReppoConfig's own normaliser
    # constant (0.01) in place of the composed one
    (trained,) = finished_run.trainer_configs
    assert (trained.gamma, trained.max_episode_steps) == (TASK_GAMMA, HORIZON_STEPS)
    config = json.loads((finished_run.run_dir / "config.json").read_text())
    used = config["hyperparameters"]
    assert (used["gamma"], used["max_episode_steps"]) == (TASK_GAMMA, HORIZON_STEPS), "saved before it was resolved"
    assert (trained.obs_norm_eps, used["obs_norm_eps"]) == (1e-4, 1e-4), "reppo_dexjoco's constant, trained and saved"
    assert (config["env"]["type"], config["env"]["worker_python"]) == ("dexjoco", sys.executable)
    env = json.loads((finished_run.run_dir / "provenance.json").read_text())["env"]
    assert (env["kind"], env["dexjoco_env"], env["spec"]["gamma"]) == ("dexjoco", CHECKOUT, TASK_GAMMA)
    assert env["reward"] and env["worker_mujoco"] == WORKER_MUJOCO
    names = {path.name for path in (finished_run.run_dir / "checkpoints").glob("checkpoint_*")}
    steps = [RUN_STEPS // ITERATIONS * (n + 1) for n in range(ITERATIONS)]
    assert names == {f"checkpoint_seed_{RUN_SEED}_{end}" for end in ("final", *(f"step_{n}" for n in steps))}


def test_a_run_steps_its_one_pool_exactly_its_env_steps_without_evaluating(finished_run):
    # catches: a warm-up or an evaluation on the training pool (both move its scene sequence), a second pool in training
    assert [arguments["num_envs"] for arguments in finished_run.pools.arguments] == [NUM_ENVS]
    assert finished_run.pools.arguments[0]["run_seed"] == RUN_SEED
    assert finished_run.env_steps == [RUN_STEPS]


def test_a_run_logs_the_episodes_outcome_without_the_dexmachina_logger(finished_run):
    # catches: the pool's log dropped on the way to W&B, or NaN there because the last step ended no episode, the
    # logger that names a hand and a clip, no shared env-step axis without it
    rows = [row for row in finished_run.wandb.run.logged if "env/success" in row]
    env_steps = [RUN_STEPS // ITERATIONS * (n + 1) for n in range(ITERATIONS)]
    assert [int(row["global/env_step"]) for row in rows] == [int(row["time_step"]) for row in rows] == env_steps
    for row in rows:  # 8 steps with a horizon of 5: every env has finished an episode before each log
        assert all(math.isfinite(float(row[f"env/{key}"])) for key in LOG_KEYS)
        assert not [key for key in row if key.startswith("eval/")]
    assert finished_run.logger.mock_calls == []
