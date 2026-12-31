"""REPPO on the shared DexMachina task: the wrapper around DexMachinaVecEnv, the env builder and the settings a run is
refused for, without a simulator or GPU. The wrapper runs on the real DexMachinaVecEnv over a scripted BaseEnv."""

import random
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

# Skip only where the reppo extra is not installed; any other import error (e.g. a broken jaxlib) must fail loudly.
wrappers = pytest.importorskip(
    "src.env_utils.dexmachina_env", reason="needs the reppo extra", exc_type=ModuleNotFoundError
)
import dexmachina.envs.vec_env as vec_env_module  # noqa: E402  (below the importorskip: needs genesis)
import genesis as gs  # noqa: E402
import jax  # noqa: E402  (the other extras have no jax)
import wandb  # noqa: E402
from dexmachina.envs import benchmark_task  # noqa: E402
from dexmachina.envs.benchmark_task import RunChoices, benchmark_spec  # noqa: E402
from dexmachina.envs.vec_env import DexMachinaVecEnv  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from hydra.core.global_hydra import GlobalHydra  # noqa: E402
from src.jaxrl import reppo  # noqa: E402

REPPO_CONFIG_DIR = Path(wrappers.__file__).resolve().parents[2] / "config"

NUM_ENVS, NUM_OBS, NUM_ACTIONS = 4, 3, 2
# max_episode_length, chunk and demo length differ, so an episode length read from the wrong one shows.
MAX_EPISODE_LENGTH, CHUNK_LENGTH, DEMO_LENGTH = 7, 5, 200
# Every step: env 0 drops the object, env 1 reaches its chunk's time limit, env 2 does both, env 3 goes on.
DROPPED = torch.tensor([True, False, True, False])
CHUNK_ENDED = torch.tensor([False, True, True, False])
DONE = [True, True, True, False]
TRUNCATION = [0.0, 1.0, 0.0, 0.0]
REWARD = torch.tensor([0.25, -1.5, 3.0, 0.0])
PER_ENV = torch.tensor([1.0, 2.0, 3.0, 4.0])
PER_LINK = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 3.0], [-1.0, 1.0, 0.0], [4.0, 4.0, 4.0]])  # row means 2, 1, 0, 4
LOG_KEYS = ["flag", "per_env", "per_link", "scalar_float", "scalar_int", "scalar_tensor"]
NOT_WRITTEN = object()


def _draw_from_global_rngs():
    return random.random(), float(np.random.rand()), float(torch.rand(()))


class FakeBaseEnv:
    """What DexMachinaVecEnv and REPPO's wrapper use of BaseEnv, on CPU, with scripted and distinguishable outputs.

    Like BaseEnv it returns its own buffers and updates them in place, sets both done flags for every reset, draws from
    the global RNGs, and advances the curriculum's env-step clock only while `record_curriculum` is on.
    """

    def __init__(self):
        self.num_envs = NUM_ENVS
        self.num_obs = self.obs_dim = NUM_OBS
        self.num_actions = self.action_dim = NUM_ACTIONS
        self.max_episode_length = MAX_EPISODE_LENGTH
        self.chunk_ep_length = CHUNK_LENGTH
        self.demo_length = DEMO_LENGTH
        self.device = "cpu"
        self.use_rl_games = True
        self.obs_clip, self.action_clip = 5.0, 1.0
        self.n_objects = 1
        self.nan_envs = torch.zeros(NUM_ENVS, dtype=torch.bool)
        self.early_reset_mask = torch.zeros(NUM_ENVS, dtype=torch.bool)
        self.early_reset_overrides = torch.zeros(NUM_ENVS, dtype=torch.bool)
        self.fell_off_mask = torch.zeros(NUM_ENVS, dtype=torch.bool)
        self.curriculum = SimpleNamespace(env_steps=0)
        self.record_curriculum = True
        self.extras = {}
        self.obs_buf = torch.zeros(NUM_ENVS, NUM_OBS)
        self.rew_buf = torch.zeros(NUM_ENVS)
        self.log_bufs = {"per_env": torch.zeros(NUM_ENVS), "per_link": torch.zeros(NUM_ENVS, 3)}
        self.episode_steps = torch.zeros(NUM_ENVS)
        self.steps = 0
        self.actions = []
        self.events = []  # ("reset" | "step", record_curriculum at that time)
        self.set_curriculum_calls = []
        # Set by a test, for the next steps.
        self.step_error = None
        self.next_rewards = None
        self.log_changes = {}

    def get_observations(self):
        # Differs per env, per step and between the ended and the new episode.
        rows = torch.arange(NUM_ENVS * NUM_OBS, dtype=torch.float32).reshape(NUM_ENVS, NUM_OBS)
        policy = rows - 5.0 + 100.0 * self.steps + 1000.0 * self.episode_steps[:, None]
        # Another size than the policy's: the shared task has one observation, so nobody may read this one.
        return {"policy": policy, "critic": torch.full((NUM_ENVS, NUM_OBS + 2), -1.0)}

    def _observe(self):
        observations = self.get_observations()
        self.obs_buf[:] = observations["policy"]
        return {**observations, "policy": self.obs_buf}

    def reset_idx(self, env_idxs, update_curriculum=True):
        self.episode_steps[env_idxs] = 0

    def reset(self):
        self.events.append(("reset", self.record_curriculum))
        _draw_from_global_rngs()
        self.reset_idx(torch.arange(NUM_ENVS))
        return self._observe(), self.extras

    def _get_dones(self):
        self.fell_off_mask = DROPPED.clone()
        return DROPPED | CHUNK_ENDED, CHUNK_ENDED.clone()

    def step(self, actions):
        self.events.append(("step", self.record_curriculum))
        if self.step_error is not None:
            raise self.step_error
        _draw_from_global_rngs()
        self.steps += 1
        self.actions.append(actions.clone())
        self.episode_steps += 1
        need_reset, timeout = self._get_dones()
        resets = need_reset | timeout
        self.reset_idx(resets.nonzero().squeeze(-1))
        self.rew_buf[:] = REWARD * self.steps if self.next_rewards is None else torch.tensor(self.next_rewards)
        self._update_log(int(resets.sum()))
        if self.record_curriculum:
            self.curriculum.env_steps += NUM_ENVS
        return self._observe(), self.rew_buf, resets.clone(), resets.clone(), self.extras

    def _update_log(self, num_resets):
        k = self.steps  # 1 in the wrapper's warm-up step
        warm_up = k == 1
        self.log_bufs["per_env"][:] = PER_ENV * k
        self.log_bufs["per_link"][:] = PER_LINK * k
        written = dict(
            self.log_bufs,
            flag=torch.tensor([True, False, True, False]),
            # The curriculum's reward gradients change from Python to numpy floats during a run.
            scalar_float=0.25 * k if warm_up else np.float64(0.25 * k),
            scalar_int=k,
            scalar_tensor=torch.tensor(0.5 * k),
            # One value per env that reset: by chance one per env in the warm-up step.
            episode_rew=torch.full((NUM_ENVS if warm_up else num_resets,), 9.0),
            other_shape=torch.ones(NUM_ENVS + 1),
        )
        if not warm_up:
            written["late_key"] = torch.full((NUM_ENVS,), 7.0)
        written.update(self.log_changes)
        # BaseEnv keeps one log dict and only updates it: a key it stops writing stays there with its last value.
        log = self.extras.setdefault("log", {})
        log.update({key: value for key, value in written.items() if value is not NOT_WRITTEN})

    def set_curriculum(self, epoch):
        self.set_curriculum_calls.append(epoch)
        return False


SPEC = benchmark_spec(RunChoices(hand="allegro_hand", clip="box-30-230", seed=7, num_envs=NUM_ENVS))


def _wrap(base_env, seed=7):
    vec_env = DexMachinaVecEnv(base_env)
    vec_env.spec = SPEC
    return wrappers.DexmachinaGymnaxWrapper(vec_env, seed)


def _key():
    return jax.random.PRNGKey(0)


def _call(fn, call):
    return jax.jit(fn) if call == "jit" else fn


ACTION = np.array([[-0.5, 0.3], [0.7, -0.1], [0.9, -0.9], [0.5, -0.4]], np.float32)

direct_and_jit = pytest.mark.parametrize("call", ["direct", "jit"])


# --- Construction -------------------------------------------------------------------------------------------------


def test_wrapper_exposes_the_vec_env_its_sizes_and_the_clips_episode_length():
    base_env = FakeBaseEnv()
    vec_env = DexMachinaVecEnv(base_env)
    vec_env.spec = SPEC
    wrapper = wrappers.DexmachinaGymnaxWrapper(vec_env, 7)
    assert wrapper.env is vec_env, "env = the DexMachinaVecEnv, not the BaseEnv in it"
    assert wrapper.spec is SPEC
    assert (wrapper.num_envs, wrapper.obs_dim, wrapper.action_dim) == (NUM_ENVS, NUM_OBS, NUM_ACTIONS)
    assert wrapper.max_episode_steps == MAX_EPISODE_LENGTH
    # What the trainer sizes the networks by.
    assert [space.shape for space in wrapper.observation_space(None)] == [(NUM_OBS,)] * 2, "critic obs = actor obs"
    assert wrapper.action_space(None).shape == (NUM_ACTIONS,)


def test_warm_up_is_one_reset_and_one_zero_action_step_that_the_curriculum_does_not_count():
    base_env = FakeBaseEnv()
    wrapper = _wrap(base_env)
    assert base_env.events == [("reset", False), ("step", False)], "warm-up with record_curriculum off"
    assert base_env.actions[0].tolist() == [[0.0] * NUM_ACTIONS] * NUM_ENVS
    assert base_env.record_curriculum is True, "the curriculum records again after the warm-up"
    assert base_env.curriculum.env_steps == 0, "the curriculum clock has not moved"
    assert wrapper.env.total_env_steps == 0, "the warm-up runs on the BaseEnv, so the vec env counts no steps"


def test_a_failing_warm_up_step_leaves_curriculum_recording_on():
    base_env = FakeBaseEnv()
    base_env.step_error = RuntimeError("simulator failed")
    with pytest.raises(RuntimeError, match="simulator failed"):
        _wrap(base_env)
    assert base_env.events[-1] == ("step", False), "the warm-up step itself failed"
    assert base_env.record_curriculum is True


@pytest.mark.parametrize("seed", [0, 7])
def test_after_construction_the_global_rngs_are_as_freshly_seeded_with_the_run_seed(seed):
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)
    _wrap(FakeBaseEnv(), seed=seed)
    draws = _draw_from_global_rngs()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    assert draws == _draw_from_global_rngs(), "(random, numpy, torch) after the warm-up's own draws"


def test_extra_log_keys_are_exactly_the_warm_up_steps_per_env_and_scalar_entries():
    assert list(_wrap(FakeBaseEnv()).extra_log_keys) == LOG_KEYS, (
        "sorted; without episode_rew, entries of another shape, and keys the env does not log"
    )


def test_wrapper_runs_on_a_cpu_env_without_touching_cuda(monkeypatch):
    synchronized = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: synchronized.append(args))
    # A wrapper that picks the device from torch.cuda.is_available() instead of env.device would now go to CUDA.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    base_env = FakeBaseEnv()
    wrapper = _wrap(base_env)
    for call in ("direct", "jit"):
        _, _, state = _call(wrapper.reset, call)(_key())
        jax.block_until_ready(_call(wrapper.step, call)(_key(), state, ACTION))
    assert [action.device.type for action in base_env.actions] == ["cpu"] * 3, "actions must be on the env's device"
    assert synchronized == [], "CUDA must only be synchronised when the env's device is a CUDA device"


# --- reset and step -----------------------------------------------------------------------------------------------


@direct_and_jit
def test_reset_returns_the_env_observation_twice_and_a_zero_clock(call):
    base_env = FakeBaseEnv()
    wrapper = _wrap(base_env)
    base_env.events.clear()
    obs, critic_obs, state = jax.block_until_ready(_call(wrapper.reset, call)(_key()))
    assert base_env.events == [("reset", True)], "one env reset, no step"
    assert obs.dtype == np.float32
    np.testing.assert_array_equal(obs, base_env.get_observations()["policy"].numpy())
    np.testing.assert_array_equal(critic_obs, obs, err_msg="the shared task has one observation: critic obs = obs")
    for name, value in {"time": state.time, "truncated": state.truncated, **state.info}.items():
        assert np.asarray(value).tolist() == [0] * NUM_ENVS, f"{name} must be 0 after a reset"
    assert set(state.info) == {"steps", "truncation"}


@direct_and_jit
def test_step_passes_the_vec_envs_outputs_through_and_tells_truncated_from_terminated(call):
    base_env = FakeBaseEnv()
    wrapper = _wrap(base_env)
    _, _, state = _call(wrapper.reset, call)(_key())
    step = _call(wrapper.step, call)
    for n in (1, 2, 3):
        obs, critic_obs, state, reward, done, _ = jax.block_until_ready(step(_key(), state, ACTION))
        np.testing.assert_array_equal(base_env.actions[-1].numpy(), ACTION, err_msg="action must reach the env as is")
        assert obs.dtype == reward.dtype == np.float32
        # Envs 0 to 2 ended: this is the new episode's first observation, not info["final_obs"].
        np.testing.assert_array_equal(obs, base_env.get_observations()["policy"].numpy())
        np.testing.assert_array_equal(critic_obs, obs, err_msg="critic obs = obs")
        np.testing.assert_array_equal(reward, (REWARD * (n + 1)).numpy(), err_msg="reward must pass through")
        assert done.dtype == np.bool_
        assert np.asarray(done).tolist() == DONE, "done = terminated | truncated"
        for name, value in {"state.truncated": state.truncated, "truncation": state.info["truncation"]}.items():
            assert value.dtype == np.float32
            assert np.asarray(value).tolist() == TRUNCATION, f"{name} = truncated & ~terminated"
        assert np.asarray(state.time).tolist() == [n] * NUM_ENVS, "time must grow by 1 per step"
        assert np.asarray(state.info["steps"]).tolist() == [n] * NUM_ENVS, "info['steps'] must grow by 1 per step"


@direct_and_jit
def test_step_info_has_one_float_per_env_for_every_warm_up_log_key(call):
    wrapper = _wrap(FakeBaseEnv())
    _, _, state = _call(wrapper.reset, call)(_key())
    *_, info = jax.block_until_ready(_call(wrapper.step, call)(_key(), state, ACTION))  # the env's step k = 2
    assert sorted(info) == LOG_KEYS, "late_key was not in the warm-up step, episode_rew has one value per reset"
    for key, value in info.items():
        assert value.dtype == np.float32 and value.shape == (NUM_ENVS,), f"info[{key!r}] must be float32 (num_envs,)"
    assert {key: np.asarray(value).tolist() for key, value in info.items()} == {
        "flag": [1.0, 0.0, 1.0, 0.0],
        "per_env": [2.0, 4.0, 6.0, 8.0],
        "per_link": [4.0, 2.0, 0.0, 8.0],  # averaged over the trailing dim
        "scalar_float": [0.5] * NUM_ENVS,
        "scalar_int": [2.0] * NUM_ENVS,
        "scalar_tensor": [1.0] * NUM_ENVS,
    }


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("per_env", NOT_WRITTEN),
        ("scalar_float", None),
        ("per_env", torch.ones(NUM_ENVS + 1)),
        ("per_env", 1.0),
        ("per_link", torch.ones(NUM_ENVS, 2)),
        ("scalar_float", torch.ones(NUM_ENVS)),
    ],
    ids=["not-written", "none", "other-first-dim", "per-env-to-scalar", "other-trailing-dim", "scalar-to-per-env"],
)
@direct_and_jit
def test_a_log_key_that_vanishes_or_changes_its_shape_stops_the_run(call, key, value):
    base_env = FakeBaseEnv()
    wrapper = _wrap(base_env)
    _, _, state = _call(wrapper.reset, call)(_key())
    step = _call(wrapper.step, call)
    jax.block_until_ready(step(_key(), state, ACTION))  # an unchanged log is fine
    base_env.log_changes = {key: value}
    _assert_stops(step, state, key)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
@direct_and_jit
def test_a_reward_that_is_not_finite_stops_the_run(call, bad_value):
    base_env = FakeBaseEnv()
    wrapper = _wrap(base_env)
    _, _, state = _call(wrapper.reset, call)(_key())
    base_env.next_rewards = [1.0, bad_value, 1.0, 1.0]
    _assert_stops(_call(wrapper.step, call), state, "reward")


def _assert_stops(step, state, named):
    with pytest.raises(Exception) as excinfo:
        jax.block_until_ready(step(_key(), state, ACTION))
    # JAX wraps an error of a host callback and quotes its traceback, so look only at the ValueError's own line.
    error = f"{excinfo.type.__name__}: {excinfo.value}"
    assert re.search(rf"ValueError: .*{named}", error), f"no ValueError that names {named!r} in: {error}"


def test_training_moves_the_envs_own_curriculum_clock_by_exactly_the_runs_env_steps():
    base_env = FakeBaseEnv()
    wrapper = _wrap(base_env)
    num_steps, iterations = 4, 3
    cfg = reppo.ReppoConfig(
        lr=3e-4, gamma=0.99, total_time_steps=iterations * num_steps * NUM_ENVS, num_steps=num_steps, lmbda=0.95,
        lmbda_min=0.5, num_mini_batches=2, num_envs=NUM_ENVS, num_epochs=1, max_grad_norm=0.5, normalize_env=True,
        polyak=1.0, exploration_noise_min=1.0, exploration_noise_max=1.0, exploration_base_envs=0, ent_start=0.01,
        ent_target_mult=0.5, kl_start=0.01, num_eval=1, max_episode_steps=wrapper.max_episode_steps,
        critic_hidden_dim=16, actor_hidden_dim=16, hl_gauss=True, num_bins=11, vmin=0, vmax=50,
    )  # fmt: skip
    train_fn = reppo.make_train_fn(cfg, wrapper, log_callback=lambda state, metrics: None, evaluate=False)
    _, metrics = jax.block_until_ready(jax.jit(train_fn, static_argnums=(1,))(_key(), cfg))
    env_steps = iterations * num_steps * NUM_ENVS
    assert base_env.curriculum.env_steps == wrapper.env.total_env_steps == env_steps, "warm-up not counted"
    assert base_env.set_curriculum_calls == [], "the env's clock drives the gains, not the wrapper"
    assert float(metrics["env/per_env"][-1][0]) == 2.5 * (1 + iterations * num_steps), "the last step's log is logged"


# --- make_dexmachina_env ------------------------------------------------------------------------------------------


def _build_cfg(**env):
    return OmegaConf.create(
        {
            "seed": 7, "num_trials": 1, "num_seeds": 1, "diagnostic": True, "checkpoint_dir": None,
            "env": {
                "type": "dexmachina", "name": "dexmachina", "device": "cpu", "hand": "inspire_hand",
                "clip": "mixer-0-150", "online_eval": False, "reward_scaling": 1.0, "vmin": 0, "vmax": 400, **env,
            },
            "hyperparameters": {
                "num_envs": NUM_ENVS, "num_steps": 8, "num_mini_batches": 2, "total_time_steps": 64, "num_eval": 1,
            },
        }
    )  # fmt: skip


def test_run_spec_is_the_benchmark_task_with_the_runs_hand_clip_seed_and_num_envs():
    spec = wrappers.run_spec(_build_cfg())
    assert spec == benchmark_spec(RunChoices(hand="inspire_hand", clip="mixer-0-150", seed=7, num_envs=NUM_ENVS))


@pytest.fixture
def simulator(monkeypatch):
    """Genesis and dexmachina's env builder replaced by recorders; `events` is what happened, in order."""
    record = SimpleNamespace(events=[], gs_init=[], make_env=[], base_envs=[])
    real_devices = jax.devices

    def devices(*args, **kwargs):
        record.events.append("jax.devices")
        return real_devices(*args, **kwargs)

    def init(**kwargs):
        record.events.append("gs.init")
        record.gs_init.append(kwargs)
        monkeypatch.setattr(gs, "_initialized", True)

    def make_env(spec, device, reward_overrides):
        record.events.append("make_env")
        record.make_env.append((spec, device, reward_overrides))
        # Like a library that reseeds the global RNGs while the env is built.
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        record.base_envs.append(FakeBaseEnv())
        return record.base_envs[-1]

    monkeypatch.setattr(wrappers, "_GENESIS_INITIALIZED", False, raising=False)
    monkeypatch.setattr(gs, "_initialized", False)
    monkeypatch.setattr(gs, "init", init)
    monkeypatch.setattr(jax, "devices", devices)
    monkeypatch.setattr(vec_env_module, "make_env", make_env)
    return record


@pytest.mark.parametrize(("device", "backend_name"), [("cpu", "cpu"), ("cuda", "gpu"), ("cuda:0", "gpu")])
def test_builder_starts_jax_then_genesis_once_and_builds_the_shared_task(simulator, device, backend_name):
    cfg = _build_cfg(device=device)
    wrapper = wrappers.make_dexmachina_env(cfg)
    draws = _draw_from_global_rngs()
    assert simulator.events[0] == "jax.devices", "JAX must claim its devices before Genesis starts"
    assert [event for event in simulator.events if event != "jax.devices"] == ["gs.init", "make_env"]
    init = simulator.gs_init[0]
    assert init["backend"] == getattr(gs, backend_name), f"device {device!r} must init Genesis on gs.{backend_name}"
    assert init["seed"] == 7, "Genesis must get the run seed"
    assert simulator.make_env == [(wrappers.run_spec(cfg), device, {})], "the shared task without reward overrides"

    assert isinstance(wrapper, wrappers.DexmachinaGymnaxWrapper) and isinstance(wrapper.env, DexMachinaVecEnv)
    assert wrapper.env.env is simulator.base_envs[0]
    assert wrapper.spec == wrappers.run_spec(cfg)
    assert [name for name, _ in wrapper.env.env.events] == ["reset", "step"], "the warm-up"
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    assert draws == _draw_from_global_rngs(), "the run seed decides the draws after the build and the warm-up"

    wrappers.make_dexmachina_env(cfg)
    assert len(simulator.gs_init) == 1, "Genesis can be initialised only once per process"


@pytest.mark.parametrize("device", ["cuda:1", "mps", ""])
def test_unsupported_device_raises_before_genesis_starts(simulator, device):
    with pytest.raises(ValueError) as excinfo:
        wrappers.make_dexmachina_env(_build_cfg(device=device))
    message = str(excinfo.value)
    assert repr(device) in message, "the error must name the rejected device"
    for allowed in ("cpu", "cuda", "cuda:0"):
        assert repr(allowed) in message, f"the error must name the allowed device {allowed!r}"
    assert simulator.gs_init == simulator.make_env == [], "rejected before Genesis or an env build"


def test_missing_config_device_raises_before_genesis_starts(simulator):
    cfg = _build_cfg()
    del cfg.env.device
    # AttributeError/KeyError: OmegaConf's missing key; ValueError: an explicit check. A silent default does not raise.
    with pytest.raises((AttributeError, KeyError, ValueError)):
        wrappers.make_dexmachina_env(cfg)
    assert simulator.gs_init == simulator.make_env == []


# --- Settings a run is refused for --------------------------------------------------------------------------------


def _compose(*overrides):
    """The primary DexMachina config as main() hands it to run()."""
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(REPPO_CONFIG_DIR), version_base=None):
        cfg = compose(config_name="reppo_dexmachina", overrides=list(overrides))
    cfg.hyperparameters = OmegaConf.merge(cfg.hyperparameters, cfg.experiment_overrides.hyperparameters)
    return cfg


def _main_settings(cfg):
    hyper = cfg.hyperparameters
    return {
        "total_time_steps": hyper.total_time_steps, "num_envs": hyper.num_envs, "num_steps": hyper.num_steps,
        "num_mini_batches": hyper.num_mini_batches, "num_bins": hyper.num_bins, "num_eval": hyper.num_eval,
        "num_trials": cfg.num_trials, "actor_min_std": hyper.actor_min_std, "obs_norm_eps": hyper.obs_norm_eps,
    }  # fmt: skip


def test_the_default_dexmachina_config_holds_the_benchmark_settings_and_passes_the_check():
    cfg = _compose()
    assert _main_settings(cfg) == {
        "total_time_steps": 50_069_504, "num_envs": 8192, "num_steps": 32, "num_mini_batches": 512, "num_bins": 301,
        "num_eval": 16, "num_trials": 1, "actor_min_std": 0.1, "obs_norm_eps": 0.01,
    }  # fmt: skip
    assert (cfg.env.type, cfg.env.device, cfg.num_seeds) == ("dexmachina", "cuda:0", 1)
    assert not cfg.diagnostic, "a run is a benchmark run unless it says otherwise"
    wrappers.check_run_settings(cfg)


def test_the_command_line_overrides_every_benchmark_setting_of_the_config():
    cfg = _compose(
        "hyperparameters.total_time_steps=1000", "hyperparameters.num_envs=16", "hyperparameters.num_steps=4",
        "hyperparameters.num_mini_batches=8", "hyperparameters.num_bins=51", "hyperparameters.num_eval=3",
        "num_trials=2",
    )  # fmt: skip
    assert _main_settings(cfg) == {
        "total_time_steps": 1000, "num_envs": 16, "num_steps": 4, "num_mini_batches": 8, "num_bins": 51, "num_eval": 3,
        "num_trials": 2, "actor_min_std": 0.1, "obs_norm_eps": 0.01,
    }  # fmt: skip


diagnostic_or_not = pytest.mark.parametrize("diagnostic", ["false", "true"])


@pytest.mark.parametrize("setting", ["num_trials", "num_seeds"])
@pytest.mark.parametrize("value", [0, 2])
@diagnostic_or_not
def test_more_or_less_than_one_trial_or_seed_is_refused_also_for_a_diagnostic_run(setting, value, diagnostic):
    # One env with one curriculum clock: a second trial or seed would start where the first one ended.
    cfg = _compose(f"{setting}={value}", f"diagnostic={diagnostic}")
    with pytest.raises(ValueError, match=setting) as refusal:
        wrappers.check_run_settings(cfg)
    assert re.search(r"\b(1|one)\b", str(refusal.value)), "the error must say that the value has to be 1"


# 2 envs x 8 steps = 16 env steps per iteration; the patched budget of 1000 is no multiple of it: 63 iterations = 1008.
SMALL_RUN = ("hyperparameters.num_envs=2", "hyperparameters.num_steps=8", "hyperparameters.num_mini_batches=2")


@pytest.fixture
def small_budget(monkeypatch):
    task = replace(benchmark_task.BENCHMARK_TASK, budget_env_steps=1000)
    monkeypatch.setattr(benchmark_task, "BENCHMARK_TASK", task)


@pytest.mark.parametrize(
    ("total_time_steps", "allowed"),
    [(16, False), (1000, False), (1007, False), (1008, True), (1023, True), (1024, False), (50_069_504, False)],
)
def test_a_run_needs_the_task_budgets_iterations_rounded_up_unless_it_is_diagnostic(
    small_budget, total_time_steps, allowed
):
    # 1000: the budget itself, but the trainer rounds down to 62 iterations = 992 env steps and stops short of it.
    overrides = (*SMALL_RUN, f"hyperparameters.total_time_steps={total_time_steps}")
    wrappers.check_run_settings(_compose(*overrides, "diagnostic=true"))
    if allowed:
        wrappers.check_run_settings(_compose(*overrides))
        return
    with pytest.raises(ValueError, match="total_time_steps") as refusal:
        wrappers.check_run_settings(_compose(*overrides))
    message = re.sub(r"(?<=\d)[,_](?=\d)", "", str(refusal.value))  # 1,008 and 1_008 read as 1008
    assert re.search(r"\b1008\b", message) or "diagnostic=true" in message, f"the fix is not named in: {message}"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("reward_cfg", {"action_penalty": 0.01}),
        ("rand_init_ratio", benchmark_task.BENCHMARK_TASK.rand_init_ratio),  # the task's own value is ignored as well
        ("curriculum", False),
        ("max_episode_steps", None),  # the clip's length counts
        ("not_a_setting", None),
    ],
)
@diagnostic_or_not
def test_an_env_setting_the_shared_task_would_ignore_is_refused_also_for_a_diagnostic_run(key, value, diagnostic):
    cfg = _compose(f"diagnostic={diagnostic}")
    OmegaConf.update(cfg, f"env.{key}", value, force_add=True)
    with pytest.raises(ValueError, match=key):
        wrappers.check_run_settings(cfg)


@pytest.mark.parametrize(
    ("override", "named"),
    [
        ("env.online_eval=true", "online_eval"),
        ("env.reward_scaling=0.5", "reward_scaling"),
        ("env.reward_scaling=2.0", "reward_scaling"),
    ],
)
@diagnostic_or_not
def test_online_evaluation_and_a_scaled_reward_are_refused_also_for_a_diagnostic_run(override, named, diagnostic):
    with pytest.raises(ValueError, match=named):
        wrappers.check_run_settings(_compose(override, f"diagnostic={diagnostic}"))


def test_every_env_setting_that_a_run_may_choose_passes_the_check():
    wrappers.check_run_settings(
        _compose(
            "env.name=other", "env.device=cpu", "env.hand=inspire_hand", "env.clip=mixer-0-150",
            "env.vmin=-10", "env.vmax=100", "seed=3",
        )  # fmt: skip
    )


# --- run() --------------------------------------------------------------------------------------------------------


class EnvBuildReached(Exception):
    """Raised by the stand-in env builder: the run got as far as building the simulator env."""


@pytest.fixture
def run_events(simulator, monkeypatch, tmp_path):
    """What run() does towards a simulator and W&B until it builds the env; the run dir is a temporary one."""

    def make_env(*args, **kwargs):
        simulator.events.append("make_env")
        raise EnvBuildReached

    monkeypatch.setattr(vec_env_module, "make_env", make_env)
    monkeypatch.setattr(wandb, "init", lambda *args, **kwargs: simulator.events.append("wandb.init"))
    monkeypatch.chdir(tmp_path)
    return simulator.events


def test_run_starts_the_default_dexmachina_config_as_it_is(run_events):
    with pytest.raises(EnvBuildReached):
        reppo.run(_compose(), trial=None)
    assert [event for event in run_events if event in ("gs.init", "make_env")] == ["gs.init", "make_env"]


@pytest.mark.parametrize(
    ("override", "named"),
    [
        ("env.online_eval=true", "online_eval"),
        ("num_trials=2", "num_trials"),
        ("num_seeds=2", "num_seeds"),
        ("hyperparameters.total_time_steps=50_000_000", "total_time_steps"),  # 190 iterations, the budget needs 191
        ("+env.rand_init_ratio=0.5", "rand_init_ratio"),
    ],
)
def test_run_refuses_a_setting_that_breaks_the_benchmark_before_genesis_starts(run_events, override, named):
    with pytest.raises(ValueError, match=named):
        reppo.run(_compose(override), trial=None)
    assert [event for event in run_events if event != "jax.devices"] == [], "refused only after Genesis or W&B started"


def test_run_refuses_online_evaluation_also_for_a_diagnostic_run(run_events):
    with pytest.raises(ValueError, match="online_eval"):
        reppo.run(_compose("env.online_eval=true", "diagnostic=true"), trial=None)
    assert [event for event in run_events if event != "jax.devices"] == []
