"""dexhand-ppo's default run reaches the benchmark's env-step budget and overshoots it by less than one iteration."""
import pytest

config = pytest.importorskip("dexhand_ppo.config", reason="needs the dexhand-ppo extra")
from dexmachina.envs.benchmark_task import BENCHMARK_BUDGET_ENV_STEPS  # noqa: E402
from hydra import compose, initialize_config_module  # noqa: E402
from hydra.core.global_hydra import GlobalHydra  # noqa: E402
from omegaconf import open_dict  # noqa: E402


def test_default_run_reaches_the_task_budget_and_overshoots_by_less_than_one_iteration():
    config.register_configs()
    GlobalHydra.instance().clear()
    with initialize_config_module(config_module="dexhand_ppo.configs", version_base="1.3"):
        cfg = compose(config_name="config")
    with open_dict(cfg):
        cfg.run_dir = "unused"
    batch = cfg.env.num_envs * cfg.ppo.num_steps
    iterations = config.num_iterations(cfg)
    assert cfg.total_steps == BENCHMARK_BUDGET_ENV_STEPS
    assert (iterations - 1) * batch < BENCHMARK_BUDGET_ENV_STEPS <= iterations * batch
