"""FlashSAC's DexJoCo adapter against dexjoco_env's fake simulation (no MuJoCo)."""

import dataclasses
import json
import subprocess
import sys
from collections.abc import Callable, Iterator
from enum import Enum
from pathlib import Path
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf

flash_dexjoco = pytest.importorskip("flash_rl.envs.dexjoco", reason="needs the flashsac extra")
flash_envs = pytest.importorskip("flash_rl.envs")
staged_reward = pytest.importorskip("dexjoco_env.staged_reward", reason="needs the dexjoco_env package")
fake_sim = pytest.importorskip("dexjoco_env.fake_sim", reason="needs the dexjoco_env package")
hydra = pytest.importorskip("hydra")

CONFIG_DIR = str(Path(__file__).parents[1] / "algorithms/FlashSAC/configs")
CONFIG_NAME = "flashSAC_base"
NUM_ENVS = 2
SEED = 3
SUCCESS_STEP = 2
WORKER_PYTHON = sys.executable
HYDRA_KWARGS: dict[str, Any] = {
    "task": "fake",
    "hand": "fake",
    "worker_python": WORKER_PYTHON,
    "gamma": fake_sim.FAKE_GAMMA,
    "bootstrap_on_timeout": True,
    "n_step": 1,
    "use_effective_gamma": True,
    "num_train_envs": NUM_ENVS,
    "num_eval_envs": 1,
    "seed": SEED,
    "nonfinite_reward": "raise",
    "reward": "success",
}
MUJOCO_PROBE = """
import json
import sys
import torch
from dexjoco_env.fake_sim import FakeFactory, fake_spec
from dexjoco_env.pool import DexJocoVecEnv
from flash_rl.envs.dexjoco import DexJocoEnvConfig, DexJocoFlashSACWrapper

config = DexJocoEnvConfig.from_hydra(json.loads(sys.argv[1]))
env = DexJocoFlashSACWrapper(DexJocoVecEnv(FakeFactory(fake_spec()), sys.executable, 1, 0), config)
env.reset()
env.step(torch.zeros(1, env.num_actions))
env.close()
print("mujoco" in sys.modules)
"""


class OtherSemantics(Enum):
    EVERY_END_TERMINAL = "every_end_terminal"


@pytest.fixture
def make_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Any]]:
    """Builds the wrapper through make_dexjoco_env, with the fake simulation in place of the upstream one."""
    envs: list[Any] = []

    def make(success_step: int | None = None, **config_overrides: Any) -> Any:
        monkeypatch.setattr(
            "dexjoco_env.simulation.UpstreamFactory",
            lambda task, hand: fake_sim.FakeFactory(fake_sim.fake_spec(), success_step=success_step),
        )
        config = flash_dexjoco.DexJocoEnvConfig.from_hydra({**HYDRA_KWARGS, **config_overrides})
        envs.append(flash_dexjoco.make_dexjoco_env(config, "cpu"))
        return envs[-1]

    yield make
    for env in envs:
        env.close()


@pytest.fixture
def wrapper(make_env: Callable[..., Any]) -> Any:
    return make_env(success_step=SUCCESS_STEP)


def test_env_config_file_links_the_run_settings_and_needs_a_worker_python() -> None:
    hydra.core.global_hydra.GlobalHydra.instance().clear()
    with hydra.initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = hydra.compose(config_name=CONFIG_NAME, overrides=["env=dexjoco", "env.worker_python=/some/python"])
        missing = hydra.compose(config_name=CONFIG_NAME, overrides=["env=dexjoco"])
    assert cfg.num_eval_envs == 5 and cfg.env.num_eval_envs == 5
    assert cfg.num_eval_episodes % cfg.num_eval_envs == 0 and 150 % cfg.num_eval_envs == 0
    assert (cfg.env.gamma, cfg.env.n_step) == (cfg.gamma, cfg.n_step)
    assert cfg.env.bootstrap_on_timeout == cfg.agent.bootstrap_on_timeout
    assert cfg.env.use_effective_gamma == cfg.agent.use_effective_gamma
    config = flash_dexjoco.DexJocoEnvConfig.from_hydra(OmegaConf.to_container(cfg.env, resolve=True))
    assert (config.task, config.hand, config.worker_python) == ("pick_bucket", "inspire", "/some/python")
    assert (config.gamma, config.num_train_envs, config.num_eval_envs, config.seed) == (
        cfg.gamma,
        cfg.num_train_envs,
        cfg.num_eval_envs,
        cfg.seed,
    )
    with pytest.raises(Exception, match="worker_python"):
        _ = missing.env.worker_python
    hydra.core.global_hydra.GlobalHydra.instance().clear()


def test_bootstrap_on_timeout_false_is_refused() -> None:
    with pytest.raises(ValueError, match="bootstrap_on_timeout is false"):
        flash_dexjoco.DexJocoEnvConfig.from_hydra({**HYDRA_KWARGS, "bootstrap_on_timeout": False})


def test_n_step_above_one_needs_the_effective_gamma() -> None:
    with pytest.raises(ValueError, match="use_effective_gamma is false"):
        flash_dexjoco.DexJocoEnvConfig.from_hydra({**HYDRA_KWARGS, "n_step": 3, "use_effective_gamma": False})
    flash_dexjoco.DexJocoEnvConfig.from_hydra({**HYDRA_KWARGS, "n_step": 3})
    flash_dexjoco.DexJocoEnvConfig.from_hydra({**HYDRA_KWARGS, "n_step": 1, "use_effective_gamma": False})


def test_gamma_that_differs_from_the_task_is_refused(make_env: Callable[..., Any]) -> None:
    with pytest.raises(ValueError, match=rf"gamma is 0.95 but the task 'fake' defines gamma {fake_sim.FAKE_GAMMA}"):
        make_env(gamma=0.95)


def test_other_end_semantics_are_refused() -> None:
    spec = dataclasses.replace(fake_sim.fake_spec(), end_semantics=OtherSemantics.EVERY_END_TERMINAL)
    config = flash_dexjoco.DexJocoEnvConfig.from_hydra(HYDRA_KWARGS)
    with pytest.raises(ValueError, match="EVERY_END_TERMINAL"):
        flash_dexjoco.check_task_spec(config, spec)


def test_spaces_follow_the_task_spec(wrapper: Any) -> None:
    spec = fake_sim.fake_spec()
    assert wrapper.observation_space.shape == (spec.observation.dim,)
    assert wrapper.action_space.shape == (spec.action.dim,)
    assert wrapper.num_envs == NUM_ENVS


def test_step_reports_final_obs_and_the_means_of_the_episodes_that_ended(wrapper: Any) -> None:
    wrapper.reset()
    for _ in range(1, SUCCESS_STEP):
        _, _, terminated, truncated, infos = wrapper.step(torch.zeros(NUM_ENVS, wrapper.num_actions))
        assert not (terminated.any() or truncated.any())
        assert infos["episode_means"] == ()

    obs, reward, terminated, truncated, infos = wrapper.step(torch.zeros(NUM_ENVS, wrapper.num_actions))
    assert terminated.all() and not truncated.any()
    assert reward.tolist() == [1.0] * NUM_ENVS
    assert (infos["final_obs"][:, fake_sim.STEP_ENTRY] == SUCCESS_STEP).all()
    assert (obs[:, fake_sim.STEP_ENTRY] == 0).all()  # already the new episode
    means = {episode_mean.metric: episode_mean for episode_mean in infos["episode_means"]}
    assert {episode_mean.episodes for episode_mean in means.values()} == {NUM_ENVS}
    assert means["train/success"].mean == 1.0
    assert means["train/ep_length"].mean == SUCCESS_STEP
    assert means["train/nan_rate"].mean == 0.0
    assert means[f"env/{fake_sim.FOOD_RISE}"].mean == pytest.approx(fake_sim.FAKE_RISE_PER_STEP * SUCCESS_STEP)


def test_step_reports_the_mean_training_return_of_the_episodes_that_ended(wrapper: Any) -> None:
    wrapper.reset()
    action = torch.zeros(NUM_ENVS, wrapper.num_actions)
    *_, first = wrapper.step(action)
    assert all(m.metric != "train/return" for m in first["episode_means"])
    # The fake pays 0 on the first step and 1 on the success step: each episode's return is 1.
    *_, second = wrapper.step(action)
    returns = [(m.mean, m.episodes) for m in second["episode_means"] if m.metric == "train/return"]
    assert returns == [(1.0, NUM_ENVS)]
    # The sums restart with the new episode: its first step pays 0, so nothing is left over.
    *_, third = wrapper.step(action)
    assert all(m.metric != "train/return" for m in third["episode_means"])
    *_, fourth = wrapper.step(action)
    returns = [(m.mean, m.episodes) for m in fourth["episode_means"] if m.metric == "train/return"]
    assert returns == [(1.0, NUM_ENVS)]


def test_progress_without_a_value_does_not_count_as_an_episode(wrapper: Any) -> None:
    wrapper.reset()
    real_step = wrapper.pool.step

    def step_with_one_stepless_episode(action: torch.Tensor) -> Any:
        *returned, info = real_step(action)
        info["log"][fake_sim.FOOD_RISE][0] = float("nan")
        return (*returned, info)

    wrapper.pool.step = step_with_one_stepless_episode
    for _ in range(1, SUCCESS_STEP):
        wrapper.step(torch.zeros(NUM_ENVS, wrapper.num_actions))
    *_, infos = wrapper.step(torch.zeros(NUM_ENVS, wrapper.num_actions))
    means = {episode_mean.metric: episode_mean for episode_mean in infos["episode_means"]}
    assert means["train/success"].episodes == NUM_ENVS
    assert means[f"env/{fake_sim.FOOD_RISE}"].episodes == NUM_ENVS - 1


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
@pytest.mark.parametrize("which", ["obs", "final_obs"])
def test_non_finite_observations_are_refused(wrapper: Any, which: str, bad_value: float) -> None:
    wrapper.reset()
    real_step = wrapper.pool.step

    def poisoned_step(actions: torch.Tensor) -> tuple[Any, ...]:
        obs, reward, terminated, truncated, info = real_step(actions)
        if which == "final_obs":
            info["final_obs"][0, 0] = bad_value
        else:
            obs[0, 0] = bad_value
        return obs, reward, terminated, truncated, info

    wrapper.pool.step = poisoned_step
    with pytest.raises(ValueError, match=f"{which}: envs 0"):
        wrapper.step(torch.zeros(NUM_ENVS, wrapper.num_actions))


def test_non_finite_observations_are_refused_although_the_reward_policy_is_zero(make_env: Any) -> None:
    wrapper = make_env(nonfinite_reward="zero")
    wrapper.reset()
    real_step = wrapper.pool.step

    def poisoned_step(actions: torch.Tensor) -> tuple[Any, ...]:
        obs, reward, terminated, truncated, info = real_step(actions)
        obs[0, 0] = float("nan")
        return obs, reward, terminated, truncated, info

    wrapper.pool.step = poisoned_step
    with pytest.raises(ValueError, match="obs: envs 0"):
        wrapper.step(torch.zeros(NUM_ENVS, wrapper.num_actions))


def test_a_non_finite_reward_is_refused_with_the_env_ids_and_the_flag(wrapper: Any) -> None:
    wrapper.reset()
    real_step = wrapper.pool.step

    def poisoned_step(actions: torch.Tensor) -> tuple[Any, ...]:
        obs, reward, terminated, truncated, info = real_step(actions)
        reward[1] = float("nan")
        return obs, reward, terminated, truncated, info

    wrapper.pool.step = poisoned_step
    with pytest.raises(ValueError, match=r"reward: envs 1\).*env.nonfinite_reward=zero"):
        wrapper.step(torch.zeros(NUM_ENVS, wrapper.num_actions))


def test_create_envs_requires_the_non_finite_reward_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("flash_rl.envs.mp.set_start_method", lambda *args, **kwargs: None)
    kwargs = {
        key: HYDRA_KWARGS[key] for key in ("task", "hand", "worker_python", "gamma", "bootstrap_on_timeout")
    }
    with pytest.raises(ValueError, match="env.nonfinite_reward is not set"):
        flash_envs.create_envs(
            env_type="dexjoco", seed=SEED, env_name="dexjoco/fake", num_train_envs=NUM_ENVS, num_eval_envs=1,
            num_record_envs=1, rescale_action=None, max_episode_steps=None, rl_device="cpu", n_step=1,
            use_effective_gamma=True, **kwargs,
        )  # fmt: skip


def test_create_envs_builds_the_training_env_and_an_evaluator_that_does_not_share_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("flash_rl.envs.mp.set_start_method", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "dexjoco_env.simulation.UpstreamFactory", lambda task, hand: fake_sim.FakeFactory(fake_sim.fake_spec())
    )
    kwargs = {
        key: HYDRA_KWARGS[key]
        for key in ("task", "hand", "worker_python", "gamma", "bootstrap_on_timeout", "nonfinite_reward", "reward")
    }
    train_env, eval_env, record_env = flash_envs.create_envs(
        env_type="dexjoco", seed=SEED, env_name="dexjoco/fake", num_train_envs=NUM_ENVS, num_eval_envs=1,
        num_record_envs=1, rescale_action=None, max_episode_steps=None, rl_device="cpu", n_step=1,
        use_effective_gamma=True, **kwargs,
    )  # fmt: skip
    try:
        train_env.reset()
        train_env.step(torch.zeros(NUM_ENVS, train_env.num_actions))
        assert isinstance(eval_env, flash_dexjoco.DexJocoEvaluator)
        with pytest.raises(NotImplementedError, match="cannot record videos"):
            record_env.reset()
    finally:
        train_env.close()


def test_adapter_and_fake_pool_load_no_mujoco() -> None:
    result = subprocess.run(
        [sys.executable, "-c", MUJOCO_PROBE, json.dumps({**HYDRA_KWARGS, "num_train_envs": 1})],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert result.stdout.splitlines()[-1] == "False"


def fake_potential(progress: Any) -> torch.Tensor:
    return progress[fake_sim.WRIST_FOOD_DISTANCE]


def test_the_staged_reward_trains_on_the_shaped_reward_and_success_on_the_task_reward(
    make_env: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("dexjoco_env.staged_reward.STAGED_POTENTIALS", {fake_sim.fake_spec().task: fake_potential})
    rewards = {}
    for choice in ("success", "staged"):
        env = make_env(success_step=SUCCESS_STEP, reward=choice)
        env.reset()
        rewards[choice] = [env.step(torch.zeros(NUM_ENVS, env.num_actions))[1] for _ in range(SUCCESS_STEP)]
    assert [float(r[0]) for r in rewards["success"]] == [0.0, 1.0]
    # The fake's wrist-food distance is FAKE_START_DISTANCE at reset and falls by 1 per step.
    start, gamma = fake_sim.FAKE_START_DISTANCE, fake_sim.FAKE_GAMMA
    expected = [gamma * (start - 1) - start, staged_reward.SUCCESS_SCALE + gamma * (start - 2) - (start - 1)]
    assert [float(r[0]) for r in rewards["staged"]] == pytest.approx(expected)


def test_the_staged_reward_is_refused_for_a_task_without_a_potential(
    make_env: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("dexjoco_env.staged_reward.STAGED_POTENTIALS", {})
    with pytest.raises(ValueError, match="no staged potential for the task"):
        make_env(reward="staged")


def test_an_unknown_training_reward_is_refused() -> None:
    with pytest.raises(ValueError, match="env.reward is 'dense'"):
        flash_dexjoco.DexJocoEnvConfig.from_hydra({**HYDRA_KWARGS, "reward": "dense"})
