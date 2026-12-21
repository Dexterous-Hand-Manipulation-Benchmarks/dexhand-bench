"""REPPO's DexMachina wrapper: device choice, episode-end flags, seeding and the torch/JAX bridge, without a simulator
or GPU."""

import math
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

# Skip only where the reppo extra is not installed; any other import error (e.g. a broken jaxlib) must fail loudly.
wrappers = pytest.importorskip(
    "src.env_utils.jax_wrappers", reason="needs the reppo extra", exc_type=ModuleNotFoundError
)
import jax  # noqa: E402  (below the importorskip: the other extras have no jax)

REPPO_ENV_CONFIG = Path(wrappers.__file__).resolve().parents[2] / "config" / "env" / "dexmachina.yaml"


def test_every_episode_end_is_terminal():
    # DexMachina sets terminated == truncated == True on every reset (time-out, drop, early reset, NaN env).
    terminated = torch.tensor([True, False, True])
    truncated = torch.tensor([True, False, True])
    done, truncation = wrappers.dexmachina_episode_end_flags(terminated, truncated)
    assert done.tolist() == [True, False, True]
    assert truncation.dtype == torch.float32
    assert truncation.tolist() == [0.0, 0.0, 0.0]


def _minimal_env_kwargs():
    return {
        "curriculum_cfg": {
            "schedule": "uniform",
            "zero_epoch": 9000,
            "wait_epochs": 100,
            "interval": 40,
            "upper_ratios": {},
            "rew_thresholds": {},
        },
        "object_cfgs": {"box": {"actuated": True, "kp": 80.0}},
        "env_cfg": {"scene_kwargs": {}},
    }


def _build(monkeypatch, seed, cfg_env=None, builds=1, calls=None):
    """Runs make_dexmachina_env with Genesis, dexmachina's config builder and BaseEnv replaced by fakes.

    Records into `calls` (also when make_dexmachina_env raises).
    """
    calls = {} if calls is None else calls
    calls.update(gs_init=[], cfg_device=[])

    def fake_gs_init(**kwargs):
        calls["gs_init"].append(kwargs)

    def fake_get_all_env_cfg(args, device):
        calls["args_seed"] = args.seed
        calls["cfg_device"].append(device)
        return _minimal_env_kwargs()

    class ReseedingBaseEnv:
        """Like dexmachina's BaseEnv: building it reseeds the global RNGs with 42 (curriculum, ADD vertices)."""

        def __init__(self, **kwargs):
            random.seed(42)
            np.random.seed(42)
            torch.manual_seed(42)

    monkeypatch.setattr(wrappers, "_GENESIS_INITIALIZED", False)
    monkeypatch.setattr(wrappers.gs, "init", fake_gs_init)
    monkeypatch.setattr(wrappers, "get_all_env_cfg", fake_get_all_env_cfg)
    monkeypatch.setattr(wrappers, "BaseEnv", ReseedingBaseEnv)
    hyper = SimpleNamespace(total_time_steps=1000, num_steps=10, num_envs=4, lr=3e-4)
    cfg = OmegaConf.create({"device": "cuda:0"} if cfg_env is None else cfg_env)
    for _ in range(builds):
        wrappers.make_dexmachina_env(cfg, hyper, seed=seed)
    calls["draws"] = (torch.rand(3), np.random.rand(3), random.random())
    return calls


def test_run_seed_reaches_genesis_and_dexmachina(monkeypatch):
    calls = _build(monkeypatch, seed=7)
    assert calls["gs_init"][0]["seed"] == 7
    assert calls["args_seed"] == 7


def test_run_seed_decides_global_draws_after_env_construction(monkeypatch):
    first, second, other = (_build(monkeypatch, s)["draws"] for s in (0, 0, 1))
    assert torch.equal(first[0], second[0]) and np.array_equal(first[1], second[1]) and first[2] == second[2]
    assert not torch.equal(first[0], other[0])
    assert not np.array_equal(first[1], other[1])
    assert first[2] != other[2]


# --- R1: device from the config ---------------------------------------------------------------------------------


def test_reppo_env_config_defaults_to_the_first_cuda_device():
    cfg = OmegaConf.load(REPPO_ENV_CONFIG)
    assert cfg.get("device") == "cuda:0", "config/env/dexmachina.yaml must set device: cuda:0 (today's GPU behaviour)"


@pytest.mark.parametrize(("device", "backend_name"), [("cpu", "cpu"), ("cuda", "gpu"), ("cuda:0", "gpu")])
def test_config_device_picks_genesis_backend_and_reaches_dexmachina(monkeypatch, device, backend_name):
    calls = _build(monkeypatch, seed=3, cfg_env={"device": device}, builds=2)
    assert len(calls["gs_init"]) == 1, "Genesis must still be initialised once per process"
    init = calls["gs_init"][0]
    expected_backend = getattr(wrappers.gs, backend_name)
    assert init["backend"] == expected_backend, f"device {device!r} must init Genesis on gs.{backend_name}"
    assert init["seed"] == 3, "Genesis must still get the run seed"
    assert calls["cfg_device"] == [device, device], "cfg_env.device must be passed as device= to get_all_env_cfg"


@pytest.mark.parametrize("device", ["cuda:1", "mps", ""])
def test_unsupported_device_raises_before_genesis_init(monkeypatch, device):
    calls = {}
    with pytest.raises(ValueError) as excinfo:
        _build(monkeypatch, seed=0, cfg_env={"device": device}, calls=calls)
    message = str(excinfo.value)
    assert repr(device) in message or (device and device in message), "the error must name the rejected device"
    for allowed in ("cpu", "cuda", "cuda:0"):
        assert repr(allowed) in message, f"the error must name the allowed device {allowed!r}"
    assert calls["gs_init"] == [], "the device must be rejected before Genesis is initialised"


def test_missing_config_device_raises(monkeypatch):
    # AttributeError/KeyError: OmegaConf's missing key; ValueError: an explicit check. A silent default does not raise.
    with pytest.raises((AttributeError, KeyError, ValueError)):
        _build(monkeypatch, seed=0, cfg_env={})


# --- Fake BaseEnv for the bridge tests (R2, R3) -------------------------------------------------------------------

NUM_ENVS = 4
NUM_OBS = 3
NUM_ACTIONS = 2
NUM_STATES = 5
TERMINATED = [True, False, True, False]
TRUNCATED = [True, True, False, False]
PER_LINK = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 3.0], [-1.0, 1.0, 0.0], [4.0, 4.0, 4.0]])  # row means 2, 1, 0, 4


def _log(k):
    """extras["log"] of the env's k-th step (k = 1 is the wrapper's warm-up step)."""
    log = {
        "per_env": torch.tensor([1.0, 2.0, 3.0, 4.0]) * k,
        "per_link": PER_LINK * k,
        "scalar_float": 0.25 * k,
        "scalar_int": int(k),
        "episode_rew": torch.full((NUM_ENVS,), 9.0),  # blocklisted, even though it is per-env here
        "pos_dist": torch.full((NUM_ENVS,), 0.5),
    }
    if k > 1:
        log["late_key"] = torch.full((NUM_ENVS,), 7.0)  # not published in the warm-up step
    return log


class FakeCurriculum:
    """Only what the wrapper's diagnostic prints read."""

    rew_deques = {}
    ep_lens = []
    num_epoch_since_last_decay = 0

    def determine_decay(self, epoch):
        return False, "fake"

    def get_current_gains(self):
        return {}


class FakeBaseEnv:
    """dexmachina BaseEnv's use_rl_games=True API on CPU with scripted, distinguishable outputs.

    Everything returned is recorded as a clone, so a wrapper that edits the returned tensors in place cannot hide it.
    """

    def __init__(self, num_states=NUM_STATES, critic_dim=NUM_STATES, device="cpu"):
        self.num_envs = NUM_ENVS
        self.num_obs = NUM_OBS
        self.num_actions = NUM_ACTIONS
        if num_states is not None:
            self.num_states = num_states
        self._critic_dim = critic_dim
        self.max_episode_length = 200
        self.device = device
        self.extras = {}
        self.steps = 0
        self.actions = []
        self.curriculum_calls = []  # (env steps taken so far, epoch)
        self.returned = []
        self.curriculum = FakeCurriculum()
        self.nan_envs = torch.zeros(NUM_ENVS, dtype=torch.bool)
        self.episode_length_buf = torch.zeros(NUM_ENVS, dtype=torch.long)
        self.object = SimpleNamespace(root_pos=torch.zeros(NUM_ENVS, 3))
        self.robots = {}

    def _obs(self):
        k = self.steps
        policy = (torch.arange(NUM_ENVS * NUM_OBS, dtype=torch.float32).reshape(NUM_ENVS, NUM_OBS) - 5.0) * (k + 1)
        obs = {"policy": policy}
        if self._critic_dim is not None:
            critic = torch.arange(NUM_ENVS * self._critic_dim, dtype=torch.float32).reshape(NUM_ENVS, self._critic_dim)
            obs["critic"] = critic + 100.0 * (k + 1)
        return obs

    def reset(self):
        obs = self._obs()
        self.extras = {}
        self.returned.append({key: val.clone() for key, val in obs.items()})
        return obs, self.extras

    def step(self, actions):
        self.steps += 1
        self.actions.append(actions.clone())
        obs = self._obs()
        rew = torch.tensor([0.25, -1.5, 3.0, 0.0]) * self.steps
        terminated, truncated = torch.tensor(TERMINATED), torch.tensor(TRUNCATED)
        self.extras = {"log": _log(self.steps)}
        self.returned.append({**{key: val.clone() for key, val in obs.items()}, "rew": rew.clone()})
        return obs, rew, terminated, truncated, self.extras

    def set_curriculum(self, epoch):
        self.curriculum_calls.append((self.steps, epoch))
        return False


def _key():
    return jax.random.PRNGKey(0)


def _call(fn, call):
    return jax.jit(fn) if call == "jit" else fn


# --- R2: the wrapper uses the env's device ------------------------------------------------------------------------


def test_wrapper_runs_on_a_cpu_env_without_touching_cuda(monkeypatch):
    synchronized = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: synchronized.append(args))
    # A wrapper that picks the device from torch.cuda.is_available() instead of env.device would now go to CUDA.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    env = FakeBaseEnv()
    wrapper = wrappers.DexmachinaGymnaxWrapper(env, num_steps=8)
    assert env.actions[0].device == torch.device("cpu"), "the warm-up actions must be on the env's device"
    obs, critic, state = wrapper.reset(_key())
    obs, critic, state, *_ = wrapper.step(_key(), state, np.zeros((NUM_ENVS, NUM_ACTIONS), np.float32))
    obs, critic, state = jax.jit(wrapper.reset)(_key())
    obs, critic, state, reward, done, info = jax.jit(wrapper.step)(
        _key(), state, np.zeros((NUM_ENVS, NUM_ACTIONS), np.float32)
    )
    assert obs.shape == (NUM_ENVS, NUM_OBS) and reward.shape == (NUM_ENVS,)
    assert all(a.device == torch.device("cpu") for a in env.actions), "actions must reach the env on its device"
    assert synchronized == [], "CUDA must only be synchronised when the env's device is a CUDA device"


# --- R3: bridge behaviour on the normal path ----------------------------------------------------------------------


def test_reset_returns_policy_and_critic_entries_and_a_zero_clock():
    env = FakeBaseEnv()
    wrapper = wrappers.DexmachinaGymnaxWrapper(env, num_steps=8)
    obs, critic, state = wrapper.reset(_key())
    assert obs.dtype == np.float32 and obs.shape == (NUM_ENVS, NUM_OBS)
    assert critic.dtype == np.float32 and critic.shape == (NUM_ENVS, NUM_STATES)
    np.testing.assert_array_equal(obs, env.returned[-1]["policy"].numpy(), err_msg="reset obs = the 'policy' entry")
    np.testing.assert_array_equal(
        critic, env.returned[-1]["critic"].numpy(), err_msg="asymmetric reset critic obs = the 'critic' entry"
    )
    assert np.asarray(state.time).tolist() == [0] * NUM_ENVS, "reset state time must be 0"
    assert np.asarray(state.info["steps"]).tolist() == [0] * NUM_ENVS, "reset info['steps'] must be 0"


@pytest.mark.parametrize(
    ("asymmetric_obs", "critic_dim"),
    [(False, NUM_OBS), (True, None)],
    ids=["symmetric-ignores-critic-entry", "asymmetric-without-critic-entry"],
)
def test_critic_obs_is_the_policy_obs_unless_asymmetric_with_a_critic_entry(asymmetric_obs, critic_dim):
    env = FakeBaseEnv(num_states=None, critic_dim=critic_dim)
    wrapper = wrappers.DexmachinaGymnaxWrapper(env, num_steps=8, asymmetric_obs=asymmetric_obs)
    obs, critic, state = wrapper.reset(_key())
    np.testing.assert_array_equal(critic, obs, err_msg="reset critic obs must be the policy obs")
    obs, critic, *_ = wrapper.step(_key(), state, np.zeros((NUM_ENVS, NUM_ACTIONS), np.float32))
    np.testing.assert_array_equal(critic, obs, err_msg="step critic obs must be the policy obs")


ACTION = np.array([[-2.0, 0.3], [0.7, -0.1], [5.0, -5.0], [0.5, -0.5]], np.float32)


@pytest.mark.parametrize(
    ("clip_actions", "expected"),
    [(0.5, [[-0.5, 0.3], [0.5, -0.1], [0.5, -0.5], [0.5, -0.5]]), (math.inf, ACTION.tolist())],
    ids=["finite", "inf"],
)
def test_step_hands_the_env_the_action_clamped_only_when_clip_is_finite(clip_actions, expected):
    env = FakeBaseEnv()
    wrapper = wrappers.DexmachinaGymnaxWrapper(env, num_steps=8, clip_actions=clip_actions)
    _, _, state = wrapper.reset(_key())
    wrapper.step(_key(), state, ACTION)
    np.testing.assert_allclose(
        env.actions[-1].numpy(), np.array(expected, np.float32), err_msg=f"action clamp, clip_actions={clip_actions}"
    )


def test_step_clamps_the_policy_obs_but_not_the_critic_entry():
    env = FakeBaseEnv()
    wrapper = wrappers.DexmachinaGymnaxWrapper(env, num_steps=8, clip_obs=3.0)
    _, _, state = wrapper.reset(_key())
    obs, critic, *_ = wrapper.step(_key(), state, np.zeros((NUM_ENVS, NUM_ACTIONS), np.float32))
    sent = env.returned[-1]
    assert sent["policy"].abs().max() > 3.0 and sent["critic"].min() > 3.0  # the clamp has something to do
    np.testing.assert_array_equal(
        obs, sent["policy"].clamp(-3.0, 3.0).numpy(), err_msg="policy obs must be clamped to +-clip_obs"
    )
    np.testing.assert_array_equal(critic, sent["critic"].numpy(), err_msg="the 'critic' entry must not be clamped")


@pytest.mark.parametrize("call", ["direct", "jit"])
def test_step_reports_every_end_as_terminal_and_advances_the_clock(call):
    env = FakeBaseEnv()
    wrapper = wrappers.DexmachinaGymnaxWrapper(env, num_steps=8)
    _, _, state = _call(wrapper.reset, call)(_key())
    step = _call(wrapper.step, call)
    for n in (1, 2, 3):
        _, _, state, reward, done, _ = step(_key(), state, np.zeros((NUM_ENVS, NUM_ACTIONS), np.float32))
        assert reward.dtype == np.float32
        np.testing.assert_array_equal(reward, env.returned[-1]["rew"].numpy(), err_msg="reward must pass through")
        assert done.dtype == np.bool_
        expected_done = [t or u for t, u in zip(TERMINATED, TRUNCATED)]
        assert np.asarray(done).tolist() == expected_done, "done = terminated | truncated"
        assert np.asarray(state.truncated).tolist() == [0.0] * NUM_ENVS, "state truncated must be 0, also if truncated"
        assert np.asarray(state.info["truncation"]).tolist() == [0.0] * NUM_ENVS, "info['truncation'] must be 0"
        assert np.asarray(state.time).tolist() == [n] * NUM_ENVS, "time must grow by 1 per step"
        assert np.asarray(state.info["steps"]).tolist() == [n] * NUM_ENVS, "info['steps'] must grow by 1 per step"


def test_step_info_has_one_float_entry_per_warmup_log_key_reduced_per_env():
    env = FakeBaseEnv()
    wrapper = wrappers.DexmachinaGymnaxWrapper(env, num_steps=8)
    _, _, state = wrapper.reset(_key())
    *_, info = wrapper.step(_key(), state, np.zeros((NUM_ENVS, NUM_ACTIONS), np.float32))  # env step k = 2
    published = {"per_env", "per_link", "scalar_float", "scalar_int", "pos_dist"}
    assert set(info) == published | set(wrappers.DEX_EXTRA_LOG_KEYS), (
        "info = the warm-up step's per-env/scalar log keys minus the blocklist, plus DEX_EXTRA_LOG_KEYS"
    )
    for key, val in info.items():
        assert val.dtype == np.float32 and val.shape == (NUM_ENVS,), f"info[{key!r}] must be float32 (num_envs,)"
    assert np.asarray(info["per_env"]).tolist() == [2.0, 4.0, 6.0, 8.0], "a per-env tensor passes through as is"
    assert np.asarray(info["per_link"]).tolist() == [4.0, 2.0, 0.0, 8.0], "a (num_envs, k) tensor is averaged over k"
    assert np.asarray(info["scalar_float"]).tolist() == [0.5] * NUM_ENVS, "a Python float is broadcast to all envs"
    assert np.asarray(info["scalar_int"]).tolist() == [2.0] * NUM_ENVS, "a Python int is broadcast to all envs"
    assert np.asarray(info["pos_dist"]).tolist() == [0.5] * NUM_ENVS, "a DEX_EXTRA_LOG_KEYS entry passes through"


# num_envs 4, total_env_steps 40 -> 10 host steps; max epochs 5 -> epoch after step n = n * 5 // 10 = 0,1,1,2,2,3,...
CURRICULUM = dict(curriculum_max_epochs=5, total_env_steps=40)


def test_training_wrapper_sets_each_curriculum_epoch_once_after_the_step_that_reaches_it():
    env = FakeBaseEnv()
    wrapper = wrappers.DexmachinaGymnaxWrapper(env, num_steps=8, advance_curriculum=True, **CURRICULUM)
    _, _, state = wrapper.reset(_key())
    for _ in range(10):
        _, _, state, *_ = wrapper.step(_key(), state, np.zeros((NUM_ENVS, NUM_ACTIONS), np.float32))
    # env steps include the warm-up step (env step 1), so wrapper step n is env step n + 1
    assert env.curriculum_calls == [(2, 0), (3, 1), (5, 2), (7, 3), (9, 4), (11, 5)], (
        "set_curriculum(n * max_epochs // (total_env_steps // num_envs)) after step n, once per new epoch, "
        "warm-up step not counted"
    )


@pytest.mark.parametrize(
    ("advance_curriculum", "total_env_steps"), [(False, 40), (True, 0)], ids=["advance-off", "no-step-budget"]
)
def test_wrapper_without_curriculum_clock_never_sets_the_curriculum(advance_curriculum, total_env_steps):
    env = FakeBaseEnv()
    wrapper = wrappers.DexmachinaGymnaxWrapper(
        env,
        num_steps=8,
        advance_curriculum=advance_curriculum,
        curriculum_max_epochs=5,
        total_env_steps=total_env_steps,
    )
    _, _, state = wrapper.reset(_key())
    for _ in range(4):
        _, _, state, *_ = wrapper.step(_key(), state, np.zeros((NUM_ENVS, NUM_ACTIONS), np.float32))
    assert env.curriculum_calls == [], "set_curriculum must not be called without an active curriculum clock"
