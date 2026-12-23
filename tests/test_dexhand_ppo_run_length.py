"""dexhand-ppo's default run reaches the benchmark's env-step budget and overshoots it by less than one iteration, and
a DexMachina run of any other length is refused before it starts unless it is marked diagnostic."""
import re
from dataclasses import replace

import pytest

config = pytest.importorskip("dexhand_ppo.config", reason="needs the dexhand-ppo extra")
envs = pytest.importorskip("dexhand_ppo.envs", reason="needs the dexhand-ppo extra")
dex = pytest.importorskip("dexhand_ppo.envs.dexmachina", reason="needs the dexhand-ppo extra")
from dexmachina.envs import benchmark_task, factory  # noqa: E402
from dexmachina.envs.vec_env import DexMachinaVecEnv  # noqa: E402
from hydra import compose, initialize_config_module  # noqa: E402
from hydra.core.global_hydra import GlobalHydra  # noqa: E402
from omegaconf import open_dict  # noqa: E402

# A small run: 2 envs x 8 steps = 16 env steps per iteration. The patched budget is no multiple of 16, so the budget
# in whole iterations (63 x 16 = 1008) differs from the budget itself.
SMALL_RUN = ("env.num_envs=2", "ppo.num_steps=8", "ppo.num_minibatches=2")
PATCHED_BUDGET = 1000
PATCHED_BUDGET_IN_ITERATIONS = 1008


class EnvBuildReached(Exception):
    """Raised by the stand-in env builders: the run got as far as building a simulator env."""


@pytest.fixture
def startup_calls(monkeypatch):
    """What make_envs does towards a simulator, with Genesis and the env builders replaced."""
    import genesis

    calls = []

    def build_env(*args, **kwargs):
        calls.append("build env")
        raise EnvBuildReached

    monkeypatch.setattr(genesis, "init", lambda *args, **kwargs: calls.append("gs.init"))
    monkeypatch.setattr(dex, "init_genesis", lambda *args, **kwargs: calls.append("init_genesis"))
    monkeypatch.setattr(DexMachinaVecEnv, "from_spec", build_env)
    monkeypatch.setattr(factory, "make_eval_env", build_env)
    return calls


@pytest.fixture
def patched_budget(monkeypatch):
    monkeypatch.setattr(benchmark_task, "BENCHMARK_TASK",
                        replace(benchmark_task.BENCHMARK_TASK, budget_env_steps=PATCHED_BUDGET))


def _compose(*overrides):
    config.register_configs()
    GlobalHydra.instance().clear()
    with initialize_config_module(config_module="dexhand_ppo.configs", version_base="1.3"):
        cfg = compose(config_name="config", overrides=list(overrides))
    with open_dict(cfg):
        cfg.run_dir = "unused"
    return cfg


def _assert_starts(cfg, calls, requirement):
    calls.clear()
    with pytest.raises(EnvBuildReached):
        envs.make_envs(cfg)
    assert calls == ["init_genesis", "build env"], requirement


def _assert_refused(cfg, calls, run_env_steps, budget_env_steps, requirement):
    calls.clear()
    with pytest.raises(ValueError) as refusal:
        envs.make_envs(cfg)
    assert calls == [], f"refused only after Genesis or an env build ({requirement})"
    message = re.sub(r"(?<=\d)[,_](?=\d)", "", str(refusal.value))    # 50,000 and 50_000 read as 50000
    for steps in (run_env_steps, budget_env_steps):
        assert re.search(rf"(?<!\d){steps}(?!\d)", message), f"{steps} env steps not named in: {message}"
    assert "diagnostic=true" in message, f"the fix is not named in: {message}"


def test_default_run_reaches_the_task_budget_and_overshoots_by_less_than_one_iteration(startup_calls):
    cfg = _compose()
    batch = cfg.env.num_envs * cfg.ppo.num_steps
    iterations = config.num_iterations(cfg)
    budget = benchmark_task.BENCHMARK_BUDGET_ENV_STEPS
    assert cfg.total_steps == budget
    assert (iterations - 1) * batch < budget <= iterations * batch
    assert cfg.diagnostic is False, "a run is a protocol run unless it says otherwise"
    _assert_starts(cfg, startup_calls, "the default run at the real budget starts")
    for wrong_iterations in (iterations - 1, iterations + 1):
        _assert_refused(_compose(f"total_steps={wrong_iterations * batch}"), startup_calls,
                        wrong_iterations * batch, iterations * batch,
                        "one iteration off the real budget")


@pytest.mark.parametrize("total_steps, run_env_steps", [
    (630, 640),             # far too short
    (992, 992),             # the budget rounded down: one iteration short
    (1009, 1024),           # one iteration too long
    (50_000_000, 50_000_000),   # the real budget, which is not the patched task's
])
@pytest.mark.parametrize("eval_enabled", ["true", "false"])
def test_a_dexmachina_run_off_the_benchmark_tasks_budget_is_refused_before_genesis(
        startup_calls, patched_budget, total_steps, run_env_steps, eval_enabled):
    cfg = _compose(*SMALL_RUN, f"total_steps={total_steps}", f"eval.enabled={eval_enabled}")
    _assert_refused(cfg, startup_calls, run_env_steps, PATCHED_BUDGET_IN_ITERATIONS,
                    "the run's iterations are not the benchmark task's")


@pytest.mark.parametrize("total_steps", [993, PATCHED_BUDGET, PATCHED_BUDGET_IN_ITERATIONS])
def test_a_run_with_the_budgets_number_of_iterations_starts_whatever_its_total_steps(
        startup_calls, patched_budget, total_steps):
    cfg = _compose(*SMALL_RUN, f"total_steps={total_steps}")
    _assert_starts(cfg, startup_calls, "63 iterations are the patched budget's")


@pytest.mark.parametrize("total_steps", [16, 50_000_000])
def test_a_diagnostic_dexmachina_run_of_any_length_starts(startup_calls, patched_budget, total_steps):
    cfg = _compose(*SMALL_RUN, f"total_steps={total_steps}", "diagnostic=true")
    _assert_starts(cfg, startup_calls, "diagnostic=true runs any length")
