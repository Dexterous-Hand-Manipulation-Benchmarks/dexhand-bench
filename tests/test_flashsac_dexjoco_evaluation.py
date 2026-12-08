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
fake_sim = pytest.importorskip("dexjoco_env.fake_sim", reason="needs the dexjoco_env package")
eval_protocol = pytest.importorskip("dexjoco_env.eval_protocol")
dexjoco_evaluation = pytest.importorskip("dexjoco_env.evaluation")
GlobalHydra = pytest.importorskip("hydra.core.global_hydra").GlobalHydra
import dexjoco_env  # noqa: E402

FLASHSAC_DIR = Path(__file__).parents[1] / "algorithms/FlashSAC"
PROTOCOL_SCENES = 150
TEST_SEED_START = 10_000
VALIDATION_SEED_START = 30_000
IN_TRAINING_METRICS = {
    "eval/dexjoco_success", "eval/dexjoco_success_ci_low", "eval/dexjoco_success_ci_high",
    "eval/return", "eval/ep_length", "eval/diverged",
}  # fmt: skip
OBS_DIM = fake_sim.FAKE_OBS_DIM
NUM_INTERACTION_STEPS = 12
SUCCESS_STEP = 2
NUM_EVAL_ENVS = 2
SHA_LENGTH = 40
editable_install = pytest.mark.skipif(
    not (Path(dexjoco_env.__file__).parents[2] / ".git").exists(),
    reason="reads the commit of dexjoco_env's checkout, so needs an editable install (--with-editable)",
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
    """The fake task has no protocol entry: its test and validation scenes are made up here."""
    test_scenes = tuple(eval_protocol.EvalScene(TEST_SEED_START + index, index) for index in range(PROTOCOL_SCENES))
    monkeypatch.setattr("dexjoco_env.eval_protocol.eval_scenes", lambda task: test_scenes)
    monkeypatch.setattr(
        "dexjoco_env.eval_protocol.validation_scenes",
        lambda task, count: tuple(
            eval_protocol.EvalScene(VALIDATION_SEED_START + index, VALIDATION_SEED_START + index)
            for index in range(count)
        ),
    )
    monkeypatch.setattr(
        "dexjoco_env.simulation.UpstreamFactory",
        lambda task, hand: fake_sim.FakeFactory(fake_sim.fake_spec(), success_step=SUCCESS_STEP),
    )


@pytest.fixture
def evaluated_scenes(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """The scenes of every evaluation that runs, in order."""
    played: list[tuple[Any, ...]] = []
    real_evaluate = dexjoco_evaluation.evaluate

    def recording_evaluate(env: Any, policy: Any, scenes: Any) -> Any:
        played.append(tuple(scenes))
        return real_evaluate(env, policy, scenes)

    monkeypatch.setattr("dexjoco_env.evaluation.evaluate", recording_evaluate)
    return played


def make_config(**overrides: Any) -> Any:
    kwargs: dict[str, Any] = {
        "task": "fake", "hand": "fake", "worker_python": sys.executable, "gamma": fake_sim.FAKE_GAMMA,
        "bootstrap_on_timeout": True, "n_step": 1, "use_effective_gamma": True,
        "num_train_envs": NUM_ENVS, "num_eval_envs": NUM_EVAL_ENVS, "seed": 0, "nonfinite_reward": "raise",
        "reward": "success",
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
    assert set(metrics) == IN_TRAINING_METRICS
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert metrics["eval/dexjoco_success"] == 1.0 and metrics["eval/ep_length"] == SUCCESS_STEP
    assert metrics["eval/diverged"] == 0.0
    assert agent.training_flags and not any(agent.training_flags)  # the deterministic policy


def test_a_deterministic_policy_gives_the_same_evaluation_twice(train_env: Any) -> None:
    evaluator = flash_dexjoco.DexJocoEvaluator(make_config(), "cpu")
    agent = ConstantAgent(train_env.num_actions)
    first = flash_evaluation.evaluate(agent, evaluator, 5, "dexjoco")
    assert flash_evaluation.evaluate(agent, evaluator, 5, "dexjoco") == first


def test_in_training_evaluations_play_validation_scenes_and_the_final_one_the_test_scenes(
    train_env: Any, evaluated_scenes: list[tuple[Any, ...]]
) -> None:
    evaluator = flash_dexjoco.DexJocoEvaluator(make_config(), "cpu")
    agent = ConstantAgent(train_env.num_actions)

    flash_dexjoco.evaluate_dexjoco(agent, evaluator, 3)
    flash_dexjoco.evaluate_dexjoco_final(agent, evaluator)

    in_training, final = evaluated_scenes
    assert [scene.scene_seed for scene in in_training] == [VALIDATION_SEED_START + index for index in range(3)]
    assert [scene.scene_seed for scene in final] == [TEST_SEED_START + index for index in range(PROTOCOL_SCENES)]


def test_the_final_evaluation_has_keys_of_its_own_and_no_curve_gets_its_point(train_env: Any) -> None:
    evaluator = flash_dexjoco.DexJocoEvaluator(make_config(), "cpu")
    agent = ConstantAgent(train_env.num_actions)
    final = flash_dexjoco.evaluate_dexjoco_final(agent, evaluator)
    assert set(final) == {f"{name}_final" for name in IN_TRAINING_METRICS}
    assert not set(final) & IN_TRAINING_METRICS


def test_a_missing_protocol_file_names_the_editable_install(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(task: str) -> None:
        raise FileNotFoundError("eval_protocol.json")

    monkeypatch.setattr("dexjoco_env.eval_protocol.eval_scenes", missing)
    with pytest.raises(RuntimeError, match="installed editable"):
        flash_dexjoco.DexJocoEvaluator(make_config(), "cpu").test_scenes()


class ObservationAgent:
    """An agent whose action depends on the observation, recording the batch shapes it is asked for."""

    def __init__(self, action_dim: int) -> None:
        self.action_dim = action_dim
        self.batch_shapes: list[tuple[int, ...]] = []

    def sample_actions(
        self, interaction_step: int, prev_transition: MutableMapping[str, torch.Tensor], training: bool
    ) -> torch.Tensor:
        observations = prev_transition["next_observation"]
        self.batch_shapes.append(tuple(observations.shape))
        return torch.tanh(observations[:, : self.action_dim] * 0.5)


def test_the_policy_always_asks_the_agent_for_all_envs_and_answers_like_a_per_row_call() -> None:
    action_dim = 3
    agent = ObservationAgent(action_dim)
    running = torch.arange(3 * OBS_DIM, dtype=torch.float32).reshape(3, OBS_DIM) / 10
    policy = flash_dexjoco.deterministic_policy(agent, NUM_EVAL_ENVS + 2)

    padded_call = policy(running, ())
    per_row_calls = torch.cat([agent.sample_actions(0, {"next_observation": row[None]}, False) for row in running])

    torch.testing.assert_close(padded_call, per_row_calls)
    assert agent.batch_shapes[0] == (NUM_EVAL_ENVS + 2, OBS_DIM)
    assert padded_call.shape == (3, action_dim)


def test_a_null_num_eval_envs_is_refused_with_the_fix() -> None:
    with pytest.raises(ValueError, match="num_eval_envs is null"):
        make_config(num_eval_envs=None)


def test_dirty_dexjoco_code_refuses_the_run_and_names_the_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    from dexjoco_env.version import CheckoutState  # noqa: PLC0415

    def state(uncommitted: tuple[str, ...]) -> Any:
        return CheckoutState("a" * SHA_LENGTH, "b" * SHA_LENGTH, "b" * SHA_LENGTH, uncommitted, True)

    monkeypatch.setattr(flash_dexjoco, "dexjoco_env_states", lambda worker_python: state(()))
    flash_dexjoco.refuse_dirty_dexjoco(sys.executable)
    monkeypatch.setattr(flash_dexjoco, "dexjoco_env_states", lambda worker_python: state((" M src/x.py",)))
    with pytest.raises(RuntimeError, match=r"(?s)uncommitted change:  M src/x.py.*--allow-dirty-dexjoco"):
        flash_dexjoco.refuse_dirty_dexjoco(sys.executable)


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


def test_a_dirty_checkout_is_refused_before_the_training_pool_is_built(
    train_run: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = train_run.module

    def refuse(worker_python: str) -> None:
        raise RuntimeError("dirty checkout")

    def build_pool(**kwargs: Any) -> None:
        raise AssertionError("the training pool was built before the checkout was checked")

    monkeypatch.setattr(module, "refuse_dirty_dexjoco", refuse)
    monkeypatch.setattr(module, "create_envs", build_pool)
    GlobalHydra.instance().clear()
    args = argparse.Namespace(
        config_path="./configs",
        config_name="flashSAC_base",
        overrides=ENV_OVERRIDES,
        allow_dirty_dexmachina=False,
        allow_dirty_dexjoco=False,
    )
    with pytest.raises(RuntimeError, match="dirty checkout"):
        module.run(args)
    GlobalHydra.instance().clear()
    monkeypatch.setattr(module, "refuse_dirty_dexjoco", lambda worker_python: pytest.fail("flag ignored"))
    args.allow_dirty_dexjoco = True
    with pytest.raises(AssertionError, match="before the checkout was checked"):
        module.run(args)
    GlobalHydra.instance().clear()


@editable_install
def test_train_run_evaluates_on_its_own_pool_and_writes_the_run_files(
    train_run: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = train_run.module
    monkeypatch.setattr("flash_rl.envs.mp.set_start_method", lambda *args, **kwargs: None)
    logger = MeterLogger()
    asked: list[int] = []
    final_evaluations: list[dict[str, float]] = []

    def recording_evaluate(agent: Any, env: Any, num_episodes: int, env_type: str) -> dict[str, float]:
        asked.append(num_episodes)
        return flash_evaluation.evaluate(agent, env, num_episodes, env_type)

    def recording_final(agent: Any, env: Any) -> dict[str, float]:
        final_evaluations.append(flash_dexjoco.evaluate_dexjoco_final(agent, env))
        return final_evaluations[-1]

    monkeypatch.setattr(module, "create_envs", flash_envs.create_envs)
    monkeypatch.setattr(module, "create_logger", lambda cfg: logger)
    monkeypatch.setattr(module, "evaluate", recording_evaluate)
    monkeypatch.setattr(module, "evaluate_dexjoco_final", recording_final)
    monkeypatch.setattr(module, "record_video", flash_evaluation.record_video)
    GlobalHydra.instance().clear()
    module.run(
        argparse.Namespace(
            config_path="./configs",
            config_name="flashSAC_base",
            overrides=[*ENV_OVERRIDES, "num_eval_envs=1", f"num_env_steps={NUM_ENVS * NUM_INTERACTION_STEPS}"],
            allow_dirty_dexmachina=False,
            allow_dirty_dexjoco=False,
        )
    )
    GlobalHydra.instance().clear()

    assert asked == [1]  # before training, the configured count of validation scenes
    assert len(final_evaluations) == 1
    assert "eval/dexjoco_success" in logger.logged[0] and "eval/dexjoco_success_final" not in logger.logged[0]
    assert "eval/dexjoco_success_final" in logger.logged[-1] and "eval/dexjoco_success" not in logger.logged[-1]
    run_directory = next(train_run.directory.rglob(flash_dexjoco.VERSIONS_FILENAME)).parent
    versions = json.loads((run_directory / flash_dexjoco.VERSIONS_FILENAME).read_text())
    assert len(versions["head"]) == SHA_LENGTH and versions["simulator_has_exactly_our_patches"]
    assert (run_directory / "config.yaml").exists()
    assert (run_directory / "training_finished").exists()
    assert not (run_directory / "env_spec.json").exists()


@editable_install
def test_the_workers_checkout_is_the_clients_and_a_different_one_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    state = flash_dexjoco.dexjoco_env_states(sys.executable)
    assert len(state.head) == SHA_LENGTH and state.simulator_has_exactly_our_patches

    real_run = subprocess.run

    def run(command: list[str], *args: Any, **kwargs: Any) -> Any:
        result = real_run(command, *args, **kwargs)
        if "dexjoco_env.version" in command:
            other = {**json.loads(result.stdout), "simulator_head": "0" * SHA_LENGTH}
            return subprocess.CompletedProcess(command, 0, json.dumps(other), "")
        return result

    monkeypatch.setattr(flash_dexjoco.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="same commit and simulator"):
        flash_dexjoco.dexjoco_env_states(sys.executable)
