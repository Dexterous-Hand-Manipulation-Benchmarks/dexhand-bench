"""FlashSAC's DexJoCo adapter against dexjoco_bench's fake simulation (no MuJoCo)."""

import dataclasses
import subprocess
import sys
from collections.abc import Iterator
from enum import Enum
from pathlib import Path
from typing import Any

import pytest
import torch

flash_dexjoco = pytest.importorskip("flash_rl.envs.dexjoco", reason="needs the flashsac extra")
fake_sim = pytest.importorskip("dexjoco_bench.fake_sim", reason="needs the dexjoco_bench package")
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
}
MUJOCO_PROBE = """
import sys
import torch
from dexjoco_bench.fake_sim import FakeFactory, fake_spec
from dexjoco_bench.pool import DexJocoVecEnv
from flash_rl.envs.dexjoco import DexJocoEnvConfig, DexJocoFlashSACWrapper

config = DexJocoEnvConfig.from_hydra({hydra_kwargs!r})
env = DexJocoFlashSACWrapper(DexJocoVecEnv(FakeFactory(fake_spec()), sys.executable, 1, 0), config)
env.reset()
env.step(torch.zeros(1, env.num_actions))
env.close()
print("mujoco" in sys.modules)
"""


class OtherSemantics(Enum):
    EVERY_END_TERMINAL = "every_end_terminal"


def make_wrapper(
    success_step: int | None = None, **config_overrides: Any
) -> Any:
    from dexjoco_bench.pool import DexJocoVecEnv  # noqa: PLC0415

    config = flash_dexjoco.DexJocoEnvConfig.from_hydra({**HYDRA_KWARGS, **config_overrides})
    pool = DexJocoVecEnv(
        fake_sim.FakeFactory(fake_sim.fake_spec(), success_step=success_step), WORKER_PYTHON, NUM_ENVS, SEED
    )
    try:
        return flash_dexjoco.DexJocoFlashSACWrapper(pool, config)
    except ValueError:
        pool.close()
        raise


@pytest.fixture
def wrapper() -> Iterator[Any]:
    env = make_wrapper(success_step=SUCCESS_STEP)
    yield env
    env.close()


def test_config_reads_the_hydra_kwargs() -> None:
    config = flash_dexjoco.DexJocoEnvConfig.from_hydra(HYDRA_KWARGS)
    assert (config.task, config.hand, config.worker_python) == ("fake", "fake", WORKER_PYTHON)
    assert (config.gamma, config.num_train_envs, config.num_eval_envs, config.seed) == (
        fake_sim.FAKE_GAMMA, NUM_ENVS, 1, SEED
    )


def test_env_config_file_links_the_run_settings_and_needs_a_worker_python() -> None:
    hydra.core.global_hydra.GlobalHydra.instance().clear()
    with hydra.initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = hydra.compose(config_name=CONFIG_NAME, overrides=["env=dexjoco", "env.worker_python=/some/python"])
        missing = hydra.compose(config_name=CONFIG_NAME, overrides=["env=dexjoco"])
    assert (cfg.env.gamma, cfg.env.n_step) == (cfg.gamma, cfg.n_step)
    assert cfg.env.bootstrap_on_timeout == cfg.agent.bootstrap_on_timeout
    assert cfg.env.use_effective_gamma == cfg.agent.use_effective_gamma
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


def test_gamma_that_differs_from_the_task_is_refused() -> None:
    with pytest.raises(ValueError, match=rf"gamma is 0.95 but the task 'fake' defines gamma {fake_sim.FAKE_GAMMA}"):
        make_wrapper(gamma=0.95)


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
        assert infos["episode_info"] == {}

    obs, reward, terminated, truncated, infos = wrapper.step(torch.zeros(NUM_ENVS, wrapper.num_actions))
    assert terminated.all() and not truncated.any()
    assert reward.tolist() == [1.0] * NUM_ENVS
    assert (infos["final_obs"][:, fake_sim.STEP_ENTRY] == SUCCESS_STEP).all()
    assert (obs[:, fake_sim.STEP_ENTRY] == 0).all()  # already the new episode
    metrics = infos["episode_info"]
    assert metrics["train/success"] == 1.0
    assert metrics["train/ep_length"] == SUCCESS_STEP
    assert metrics["train/nan_rate"] == 0.0
    assert metrics[f"env/{fake_sim.FOOD_RISE}"] == pytest.approx(fake_sim.FAKE_RISE_PER_STEP * SUCCESS_STEP)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
@pytest.mark.parametrize("which", ["next observation", "final_obs"])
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
    with pytest.raises(ValueError, match=f"non-finite {which}"):
        wrapper.step(torch.zeros(NUM_ENVS, wrapper.num_actions))


def test_adapter_and_fake_pool_load_no_mujoco() -> None:
    script = MUJOCO_PROBE.format(hydra_kwargs={**HYDRA_KWARGS, "num_train_envs": 1})
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert result.stdout.splitlines()[-1] == "False"
