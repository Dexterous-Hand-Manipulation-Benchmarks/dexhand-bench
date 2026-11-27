"""DexJoCo evaluation on its own pool, the run files, the env-step checks and the Genesis-free start of train.py."""

import argparse
import json
import subprocess
import sys
from collections.abc import Generator, MutableMapping
from pathlib import Path
from typing import Any

import pytest
import torch

from test_flashsac_dexjoco_bootstrap import ENV_OVERRIDES, MeterLogger
from test_flashsac_train_loop import NUM_ENVS, train_run  # noqa: F401  (a fixture)

flash_dexjoco = pytest.importorskip("flash_rl.envs.dexjoco", reason="needs the flashsac extra")
flash_envs = pytest.importorskip("flash_rl.envs")
flash_evaluation = pytest.importorskip("flash_rl.evaluation")
fake_sim = pytest.importorskip("dexjoco_bench.fake_sim", reason="needs the dexjoco_bench package")
eval_protocol = pytest.importorskip("dexjoco_bench.eval_protocol")
GlobalHydra = pytest.importorskip("hydra.core.global_hydra").GlobalHydra
import dexjoco_bench  # noqa: E402

FLASHSAC_DIR = Path(__file__).parents[1] / "algorithms/FlashSAC"
PROTOCOL_SCENES = 150
NUM_INTERACTION_STEPS = 12
SUCCESS_STEP = 2
NUM_EVAL_ENVS = 2
SHA_LENGTH = 40
editable_install = pytest.mark.skipif(
    not (Path(dexjoco_bench.__file__).parents[2] / ".git").exists(),
    reason="reads the commit of dexjoco_bench's checkout, so needs an editable install (--with-editable)",
)
GENESIS_BLOCKER = """
import importlib.util, sys
sys.modules["genesis"] = None  # makes `import genesis` raise ImportError
sys.argv = ["train.py", "--overrides", sys.argv[1]]
spec = importlib.util.spec_from_file_location("flashsac_train", {train_path!r})
spec.loader.exec_module(importlib.util.module_from_spec(spec))
"""


class ConstantAgent:
    """Answers like FlashSAC's agent with training=False and records how it was asked."""

    def __init__(self, action_dim: int) -> None:
        self.action_dim = action_dim
        self.training_flags: list[bool] = []

    def sample_actions(
        self, interaction_step: int, prev_transition: MutableMapping[str, torch.Tensor], training: bool
    ) -> torch.Tensor:
        self.training_flags.append(training)
        return torch.full((len(prev_transition["next_observation"]), self.action_dim), 0.25)


@pytest.fixture(autouse=True)
def fake_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    scenes = tuple(eval_protocol.EvalScene(10_000 + index, index) for index in range(PROTOCOL_SCENES))
    monkeypatch.setattr("dexjoco_bench.eval_protocol.eval_scenes", lambda task: scenes)
    monkeypatch.setattr(
        "dexjoco_bench.simulation.UpstreamFactory",
        lambda task, hand: fake_sim.FakeFactory(fake_sim.fake_spec(), success_step=SUCCESS_STEP),
    )


def make_config(**overrides: Any) -> Any:
    kwargs: dict[str, Any] = {
        "task": "fake", "hand": "fake", "worker_python": sys.executable, "gamma": fake_sim.FAKE_GAMMA,
        "bootstrap_on_timeout": True, "n_step": 1, "use_effective_gamma": True,
        "num_train_envs": NUM_ENVS, "num_eval_envs": NUM_EVAL_ENVS, "seed": 0,
    }  # fmt: skip
    return flash_dexjoco.DexJocoEnvConfig.from_hydra({**kwargs, **overrides})


@pytest.fixture
def train_env() -> Generator[Any, None, None]:
    env = flash_dexjoco.make_dexjoco_env(make_config(), "cpu")
    env.reset()
    yield env
    env.close()


class PoolSpyEvaluator(flash_dexjoco.DexJocoEvaluator):
    def __init__(self, config: Any) -> None:
        super().__init__(config, "cpu")
        self.pools: list[Any] = []

    def build_pool(self) -> Any:
        self.pools.append(super().build_pool())
        return self.pools[-1]


def test_evaluation_runs_on_its_own_pool_and_closes_it(train_env: Any) -> None:
    evaluator = PoolSpyEvaluator(make_config())
    agent = ConstantAgent(train_env.num_actions)
    steps_before = train_env.pool.total_env_steps

    metrics = flash_evaluation.evaluate(agent, evaluator, 4, "dexjoco")

    assert train_env.pool.total_env_steps == steps_before
    (pool,) = evaluator.pools
    assert pool is not train_env.pool and pool.total_env_steps > 0
    with pytest.raises(RuntimeError, match="pool is closed"):
        pool.reset()
    assert set(metrics) == {
        "eval/dexjoco_success", "eval/dexjoco_success_ci_low", "eval/dexjoco_success_ci_high",
        "eval/return", "eval/ep_length", "eval/diverged",
    }  # fmt: skip
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert metrics["eval/dexjoco_success"] == 1.0 and metrics["eval/ep_length"] == SUCCESS_STEP
    assert metrics["eval/diverged"] == 0.0
    assert agent.training_flags and not any(agent.training_flags)  # the deterministic policy


def test_a_deterministic_policy_gives_the_same_evaluation_twice(train_env: Any) -> None:
    evaluator = flash_dexjoco.DexJocoEvaluator(make_config(), "cpu")
    agent = ConstantAgent(train_env.num_actions)
    first = flash_evaluation.evaluate(agent, evaluator, 5, "dexjoco")
    assert flash_evaluation.evaluate(agent, evaluator, 5, "dexjoco") == first


def test_in_training_evaluations_use_a_prefix_of_the_protocol_and_the_final_one_all_of_it() -> None:
    evaluator = flash_dexjoco.DexJocoEvaluator(make_config(), "cpu")
    assert [scene.scene_seed for scene in evaluator.scenes(3)] == [10_000, 10_001, 10_002]
    assert evaluator.num_final_episodes == PROTOCOL_SCENES
    with pytest.raises(ValueError, match=f"between 1 and {PROTOCOL_SCENES}"):
        evaluator.scenes(PROTOCOL_SCENES + 1)


def test_a_missing_protocol_file_names_the_editable_install(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(task: str) -> None:
        raise FileNotFoundError("eval_protocol.json")

    monkeypatch.setattr("dexjoco_bench.eval_protocol.eval_scenes", missing)
    with pytest.raises(RuntimeError, match="installed editable"):
        flash_dexjoco.DexJocoEvaluator(make_config(), "cpu").scenes(1)


def test_the_env_step_count_must_be_whole_interaction_steps() -> None:
    flash_dexjoco.check_env_step_count(64, 16)
    with pytest.raises(ValueError, match="multiple of 16"):
        flash_dexjoco.check_env_step_count(70, 16)


def test_the_training_pool_must_have_stepped_exactly_the_loops_env_steps(train_env: Any) -> None:
    train_env.step(torch.zeros(NUM_ENVS, train_env.num_actions))
    flash_dexjoco.check_trained_env_steps(train_env, 1)
    with pytest.raises(ValueError, match="stepped 2 env steps but the training loop ran 4"):
        flash_dexjoco.check_trained_env_steps(train_env, 2)


@pytest.mark.parametrize("override", ["env=dexjoco", "env=dexmachina"])
def test_train_py_imports_genesis_except_for_dexjoco(override: str) -> None:
    script = GENESIS_BLOCKER.format(train_path=str(FLASHSAC_DIR / "train.py"))
    result = subprocess.run(
        [sys.executable, "-c", script, override], capture_output=True, text=True, check=False, cwd=FLASHSAC_DIR
    )
    if override == "env=dexjoco":
        assert result.returncode == 0, result.stderr[-500:]
    else:
        assert result.returncode != 0 and "genesis" in result.stderr


@editable_install
def test_train_run_evaluates_on_its_own_pool_and_writes_the_run_files(
    train_run: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = train_run.module
    monkeypatch.setattr("flash_rl.envs.mp.set_start_method", lambda *args, **kwargs: None)
    logger = MeterLogger()
    asked: list[int] = []

    def recording_evaluate(agent: Any, env: Any, num_episodes: int, env_type: str) -> dict[str, float]:
        asked.append(num_episodes)
        return flash_evaluation.evaluate(agent, env, num_episodes, env_type)

    monkeypatch.setattr(module, "create_envs", flash_envs.create_envs)
    monkeypatch.setattr(module, "create_logger", lambda cfg: logger)
    monkeypatch.setattr(module, "evaluate", recording_evaluate)
    monkeypatch.setattr(module, "record_video", flash_evaluation.record_video)
    GlobalHydra.instance().clear()
    module.run(
        argparse.Namespace(
            config_path="./configs",
            config_name="flashSAC_base",
            overrides=[*ENV_OVERRIDES, "num_eval_envs=1", f"num_env_steps={NUM_ENVS * NUM_INTERACTION_STEPS}"],
            allow_dirty_dexmachina=False,
        )
    )
    GlobalHydra.instance().clear()

    assert asked == [1, PROTOCOL_SCENES]  # before training the configured count, at the end every test scene
    assert "eval/dexjoco_success" in logger.logged[0] and "eval/dexjoco_success" in logger.logged[-1]
    run_directory = next(train_run.directory.rglob(flash_dexjoco.VERSIONS_FILENAME)).parent
    versions = json.loads((run_directory / flash_dexjoco.VERSIONS_FILENAME).read_text())
    assert len(versions["client"]["sha"]) == SHA_LENGTH and versions["client"] == versions["worker"]
    assert (run_directory / "config.yaml").exists()
    assert (run_directory / "training_finished").exists()
    assert not (run_directory / "env_spec.json").exists()


@editable_install
def test_client_and_worker_commits_are_recorded_and_must_agree(monkeypatch: pytest.MonkeyPatch) -> None:
    client, worker = flash_dexjoco.dexjoco_bench_states(sys.executable)
    assert client == worker
    other = flash_dexjoco.PackageState("0" * SHA_LENGTH, dirty=False)
    states = iter([client, other])
    monkeypatch.setattr(flash_dexjoco, "_package_state", lambda directory: next(states))
    with pytest.raises(RuntimeError, match="same commit"):
        flash_dexjoco.dexjoco_bench_states(sys.executable)
