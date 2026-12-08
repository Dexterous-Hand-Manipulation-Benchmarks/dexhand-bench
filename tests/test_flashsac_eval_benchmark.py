"""FlashSAC's benchmark evaluation: it rebuilds agent and env from what the run saved, and refuses what disagrees."""
import ast
import importlib.util
import math
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from conftest import flashsac_env_kwargs, load_golden
from fakes import FakeDexEnv, FakeDexVecEnv

flash_dex = pytest.importorskip("flash_rl.envs.dexmachina", reason="needs the flashsac extra")
nonfinite = pytest.importorskip("flash_rl.envs.nonfinite_reward", reason="needs the flashsac extra")
OmegaConf = pytest.importorskip("omegaconf").OmegaConf
gym = pytest.importorskip("gymnasium")
create_agent = pytest.importorskip("flash_rl.agents").create_agent
import dexmachina.envs.run_spec as run_spec  # noqa: E402
from dexmachina.envs.evaluation import (  # noqa: E402  (after the skip: needs dexmachina)
    EVAL_SEED,
    BenchmarkEvaluation,
    EvalScore,
    load_trajectory,
    score,
)
from dexmachina.envs.run_spec import DexmachinaState, current_dexmachina_state  # noqa: E402

FLASHSAC_DIR = Path(__file__).parents[1] / "algorithms/FlashSAC"
CONFIG_DIR = str(FLASHSAC_DIR / "configs")
GOLDEN = "flashsac_allegro_box"
CPU = "cpu"
STEP_DIRNAME = "step1"
# What the training run's Hydra config turns into on the CPU: no AMP, a tiny unused replay buffer.
CPU_AGENT_OVERRIDES = [
    "agent.use_amp=false",
    "agent.device_type=cpu",
    "agent.buffer_device_type=cpu",
    "agent.buffer_max_length=10",
    "agent.buffer_min_length=1",
]
TRAINING_SAMPLES = 3
TRAIN_NUM_ENVS = 4
SAMPLE_BATCH = 4

_module = importlib.util.spec_from_file_location("flashsac_eval_dexmachina", FLASHSAC_DIR / "eval_dexmachina.py")
assert _module is not None and _module.loader is not None
eval_dexmachina = importlib.util.module_from_spec(_module)
sys.modules[_module.name] = eval_dexmachina
_module.loader.exec_module(eval_dexmachina)
PREFIX = eval_dexmachina.BENCHMARK_PREFIX


@pytest.fixture(autouse=True)
def clean_dexmachina(monkeypatch):
    """The tests save and evaluate runs in this checkout of dexmachina, which may have uncommitted changes."""
    clean = DexmachinaState(current_dexmachina_state().sha, False, None)
    monkeypatch.setattr(run_spec, "current_dexmachina_state", lambda: clean)
    monkeypatch.setattr(eval_dexmachina, "current_dexmachina_state", lambda: clean)
    return clean


@pytest.fixture(autouse=True)
def no_dynamo(monkeypatch):
    # The agent compiles helper functions even with use_compile=false; these tests only need its weights and actions.
    monkeypatch.setattr("torch._dynamo.config.disable", True)


def _save_run(run_dir: Path, normalize_observation: bool = True, use_compile: bool = False) -> tuple[Path, Any]:
    """Trains a fresh agent for a few samples and saves it and the run files the way train.py does."""
    meta = load_golden(GOLDEN)[1]
    kwargs = flashsac_env_kwargs(meta["env_kwargs"])
    spec, reward_overrides = flash_dex.dexmachina_spec(TRAIN_NUM_ENVS, kwargs, meta["seed"], kwargs["env_name"])
    vec: Any = FakeDexVecEnv(FakeDexEnv())
    vec.spec, vec.reward_overrides = spec, reward_overrides
    cfg, _ = flash_dex.compose_eval_config(
        CONFIG_DIR,
        "flashSAC_base",
        [
            "env=dexmachina",
            f"agent.normalize_observation={str(normalize_observation).lower()}",
            f"agent.use_compile={str(use_compile).lower()}",
            *CPU_AGENT_OVERRIDES,
        ],
    )
    env = flash_dex.GenesisFlashSACWrapper(vec, flash_dex.NonfiniteReward.ZERO, rl_device=CPU)
    flash_dex.save_run_files(cfg, env, run_dir)
    agent = create_agent(
        observation_space=gym.spaces.Box(-float("inf"), float("inf"), (meta["obs_dim"],), dtype="float32"),
        action_space=gym.spaces.Box(-1.0, 1.0, (meta["action_dim"],), dtype="float32"),
        env_info={},
        cfg=cfg.agent,
    )
    for _ in range(TRAINING_SAMPLES):  # make the normalizer statistics differ from a fresh one's
        transition = {"next_observation": 5.0 + 3.0 * torch.randn(SAMPLE_BATCH, meta["obs_dim"])}
        agent.sample_actions(interaction_step=0, prev_transition=transition, training=True)
    agent.save(str(run_dir / STEP_DIRNAME))
    return run_dir / STEP_DIRNAME, agent


@pytest.mark.sim
def test_the_eval_seed_does_not_change_the_score(genesis_cpu, isolated_hand_cfgs, tmp_path):
    step_dir, _ = _save_run(tmp_path)
    first = eval_dexmachina.evaluate_benchmark(step_dir, CPU, eval_seed=EVAL_SEED)
    for trajectory in step_dir.glob(eval_dexmachina.TRAJECTORY_FILENAME.format(sha="*")):
        trajectory.unlink()
    second = eval_dexmachina.evaluate_benchmark(step_dir, CPU, eval_seed=EVAL_SEED + 1)
    assert (second.eval_score, second.floor) == (first.eval_score, first.floor)
    assert (first.provenance()[f"{PREFIX}/eval_seed"], second.provenance()[f"{PREFIX}/eval_seed"]) == (0, 1)


def _emitted_by_the_training_eval() -> set[str]:
    """Every string constant in flash_rl/evaluation.py: the metric names the in-training eval can log."""
    tree = ast.parse((FLASHSAC_DIR / "flash_rl/evaluation.py").read_text())
    return {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)}


@pytest.mark.sim
def test_a_fresh_agent_is_scored_on_the_saved_spec(genesis_cpu, isolated_hand_cfgs, tmp_path, clean_dexmachina):
    step_dir, _ = _save_run(tmp_path)
    sha = clean_dexmachina.sha

    evaluation = eval_dexmachina.evaluate_benchmark(step_dir, CPU)

    metrics = evaluation.metrics()
    expected = {
        "auc_add", "auc_add_of_mean", "mean_add", "success_2cm", "success_5cm", "nan_rate", "drop_rate",
        "floor/auc_add", "checkpoint_step", "env_step", "auc_add_part/top", "auc_add_part/bottom",
    }  # fmt: skip
    assert set(metrics) == {f"{PREFIX}/{name}" for name in expected}
    assert all(math.isfinite(value) for value in metrics.values()), metrics
    assert 0.0 <= evaluation.eval_score.auc_add <= 1.0
    assert metrics[f"{PREFIX}/floor/auc_add"] == evaluation.floor.auc_add
    assert 0.0 <= evaluation.floor.auc_add <= 1.0
    assert (metrics[f"{PREFIX}/checkpoint_step"], metrics[f"{PREFIX}/env_step"]) == (1.0, float(TRAIN_NUM_ENVS))
    assert evaluation.evaluated_state == clean_dexmachina
    short_sha = sha[: eval_dexmachina.SHORT_SHA_LENGTH]
    stored = load_trajectory(step_dir / eval_dexmachina.TRAJECTORY_FILENAME.format(sha=short_sha))
    assert score(stored) == evaluation.eval_score
    assert stored.spec_hash == evaluation.task_hash


def _stub_evaluation() -> Any:
    result = EvalScore(
        auc_add=0.5, auc_add_of_mean=0.5, auc_add_part={"top": 0.5, "bottom": 0.5}, mean_add=0.01,
        success_2cm=0.5, success_5cm=0.5, nan_rate=0.0, drop_rate=0.0,
    )  # fmt: skip
    return eval_dexmachina.BenchmarkEvaluation(
        eval_score=result, task_hash="t", saved_state=DexmachinaState("a", False, None),
        evaluated_state=DexmachinaState("a", False, None), floor=replace(result, auc_add=0.1),
        checkpoint_step=1, env_step=1, eval_seed=0,
    )


def test_the_logged_keys_stay_clear_of_the_ones_the_training_eval_logs():
    evaluation = _stub_evaluation()
    keys = set(evaluation.metrics()) | set(evaluation.provenance())
    emitted = _emitted_by_the_training_eval()
    assert "eval/success_2cm" in emitted  # the derivation sees what it should avoid
    assert keys.isdisjoint(emitted)
    assert all(key.startswith(f"{PREFIX}/") for key in keys)


def test_flashsac_logs_the_same_benchmark_keys_as_the_shared_record():
    # FlashSAC still has its own copy of the record; until it switches to dexmachina's, the two must not drift.
    # Every field differs from its neighbours, so a swapped field in either copy shows.
    flashsac = replace(
        _stub_evaluation(),
        evaluated_state=DexmachinaState("b", True, "d"), checkpoint_step=2, env_step=4096, eval_seed=7,
    )
    assert type(flashsac) is not BenchmarkEvaluation, "FlashSAC uses the shared record now: delete this test"
    shared = BenchmarkEvaluation(**{name: getattr(flashsac, name) for name in flashsac.__dataclass_fields__})
    assert flashsac.metrics() == shared.metrics()
    assert flashsac.provenance() == shared.provenance()


def _stop_before_the_env(monkeypatch):
    monkeypatch.setattr(eval_dexmachina, "make_eval_env", lambda spec, device: pytest.fail("built the env"))


def test_a_run_without_env_spec_json_points_at_the_old_protocol(tmp_path):
    step_dir, _ = _save_run(tmp_path)
    (tmp_path / "env_spec.json").unlink()
    with pytest.raises(FileNotFoundError, match="--old-protocol"):
        eval_dexmachina.evaluate_benchmark(step_dir, CPU)


def test_a_different_dexmachina_commit_is_warned_about(tmp_path, monkeypatch, clean_dexmachina, capsys):
    step_dir, _ = _save_run(tmp_path)
    other_commit = "0" * len(clean_dexmachina.sha)
    monkeypatch.setattr(
        eval_dexmachina, "current_dexmachina_state", lambda: clean_dexmachina._replace(sha=other_commit)
    )
    _stop_before_the_env(monkeypatch)
    with pytest.raises(pytest.fail.Exception, match="built the env"):  # the warning comes before the env is built
        eval_dexmachina.evaluate_benchmark(step_dir, CPU)
    assert f"evaluated with {other_commit[:12]}" in capsys.readouterr().out


def test_a_dirty_dexmachina_at_evaluation_is_refused(tmp_path, monkeypatch, clean_dexmachina):
    step_dir, _ = _save_run(tmp_path)
    dirty = clean_dexmachina._replace(dirty=True, diff_sha256="0" * 64)
    monkeypatch.setattr(eval_dexmachina, "current_dexmachina_state", lambda: dirty)
    _stop_before_the_env(monkeypatch)
    with pytest.raises(RuntimeError, match="evaluation: True.*--allow-dirty-dexmachina"):
        eval_dexmachina.evaluate_benchmark(step_dir, CPU)


def test_a_run_trained_on_a_dirty_dexmachina_is_refused(tmp_path, monkeypatch, clean_dexmachina):
    dirty = clean_dexmachina._replace(dirty=True, diff_sha256="0" * 64)
    monkeypatch.setattr(run_spec, "current_dexmachina_state", lambda: dirty)
    step_dir, _ = _save_run(tmp_path)
    _stop_before_the_env(monkeypatch)
    with pytest.raises(RuntimeError, match="training: True.*--allow-dirty-dexmachina"):
        eval_dexmachina.evaluate_benchmark(step_dir, CPU)


def test_a_dirty_dexmachina_is_evaluated_with_a_warning_when_allowed(tmp_path, monkeypatch, clean_dexmachina, capsys):
    step_dir, _ = _save_run(tmp_path)
    dirty = clean_dexmachina._replace(dirty=True, diff_sha256="0" * 64)
    monkeypatch.setattr(eval_dexmachina, "current_dexmachina_state", lambda: dirty)
    _stop_before_the_env(monkeypatch)
    with pytest.raises(pytest.fail.Exception, match="built the env"):
        eval_dexmachina.evaluate_benchmark(step_dir, CPU, allow_dirty_dexmachina=True)
    assert "Not for reported numbers" in capsys.readouterr().out


def test_an_obs_normalizer_file_with_a_config_that_does_not_normalize_is_an_error(tmp_path):
    step_dir, _ = _save_run(tmp_path, normalize_observation=True)
    config_path = tmp_path / flash_dex.RUN_CONFIG_FILENAME
    config = OmegaConf.load(config_path)
    config.agent.normalize_observation = False
    OmegaConf.save(config, config_path)
    with pytest.raises(ValueError, match="normalize_observation false"):
        eval_dexmachina.evaluate_benchmark(step_dir, CPU)


def test_loading_a_checkpoint_without_its_obs_normalizer_file_is_an_error(tmp_path):
    step_dir, _ = _save_run(tmp_path, normalize_observation=True)
    (step_dir / eval_dexmachina.OBS_NORMALIZER_FILENAME).unlink()
    with pytest.raises(FileNotFoundError, match="normalize_observation is true"):
        _eval_agent(tmp_path, step_dir)


def test_a_directory_that_is_not_a_step_directory_is_refused(tmp_path):
    with pytest.raises(ValueError, match="not a checkpoint directory name"):
        eval_dexmachina.checkpoint_step(tmp_path / "final")
    assert eval_dexmachina.checkpoint_step(tmp_path / "step48828") == 48828


def _eval_agent(run_dir: Path, step_dir: Path) -> Any:
    config = OmegaConf.load(run_dir / flash_dex.RUN_CONFIG_FILENAME)
    meta = load_golden(GOLDEN)[1]
    agent = eval_dexmachina.build_eval_agent(config.agent, meta["obs_dim"], meta["action_dim"], 1.0, CPU)
    agent.load(str(step_dir))
    return agent


def test_eval_actions_are_deterministic_and_leave_the_normalizer_alone(tmp_path):
    step_dir, _ = _save_run(tmp_path)
    agent = _eval_agent(tmp_path, step_dir)
    observations = torch.randn(SAMPLE_BATCH, load_golden(GOLDEN)[1]["obs_dim"])
    before = agent.obs_normalizer.count.clone()
    first = eval_dexmachina.deterministic_actions(agent, observations, CPU)
    second = eval_dexmachina.deterministic_actions(agent, observations, CPU)
    assert torch.equal(first, second)
    assert torch.equal(agent.obs_normalizer.count, before)
    agent.sample_actions(0, {"next_observation": observations}, training=True)
    assert not torch.equal(agent.obs_normalizer.count, before)  # the check above can fail


def test_the_loaded_agent_acts_like_the_saved_one(tmp_path):
    step_dir, saved_agent = _save_run(tmp_path)
    (step_dir / "agent_state.pt").unlink()  # the optimizer state is not loaded for evaluation
    loaded = _eval_agent(tmp_path, step_dir)
    observations = torch.randn(SAMPLE_BATCH, load_golden(GOLDEN)[1]["obs_dim"])
    saved_actions = eval_dexmachina.deterministic_actions(saved_agent, observations, CPU)
    assert torch.equal(eval_dexmachina.deterministic_actions(loaded, observations, CPU), saved_actions)


def test_a_config_with_compile_on_loads(tmp_path):
    step_dir, _ = _save_run(tmp_path, use_compile=True)
    assert _eval_agent(tmp_path, step_dir) is not None


def test_asymmetric_observations_are_refused(tmp_path):
    _save_run(tmp_path)
    config = OmegaConf.load(tmp_path / flash_dex.RUN_CONFIG_FILENAME)
    config.agent.asymmetric_observation = True
    with pytest.raises(ValueError, match="asymmetric_observation"):
        eval_dexmachina.build_eval_agent(config.agent, 4, 2, 1.0, CPU)


def test_main_runs_the_protocol_the_flag_names(monkeypatch):
    called: list[str] = []
    monkeypatch.setattr(eval_dexmachina, "run_old_protocol", lambda args: called.append("old"))
    monkeypatch.setattr(eval_dexmachina, "run_benchmark", lambda args: called.append("benchmark"))
    eval_dexmachina.main(["--checkpoint_path", "x"])
    eval_dexmachina.main(["--checkpoint_path", "x", "--old-protocol", "--step", "3"])
    assert called == ["benchmark", "old"]


@pytest.mark.parametrize("flag", [["--step", "3"], ["--num_episodes", "2"], ["--overrides", "a=1"], ["--no-video"]])
def test_old_protocol_arguments_without_the_flag_are_refused(monkeypatch, flag):
    monkeypatch.setattr(eval_dexmachina, "run_benchmark", lambda args: pytest.fail("ran the benchmark"))
    with pytest.raises(SystemExit, match="only apply to --old-protocol"):
        eval_dexmachina.main(["--checkpoint_path", "x", *flag])


def test_the_benchmark_metrics_are_plotted_against_the_env_step(monkeypatch):
    calls: list[tuple[str, Any]] = []
    fake_run = SimpleNamespace(summary=SimpleNamespace(update=lambda values: calls.append(("summary", values))))
    fake_wandb = SimpleNamespace(
        init=lambda **kwargs: fake_run,
        define_metric=lambda name, **kwargs: calls.append(("define_metric", (name, kwargs))),
        log=lambda values: calls.append(("log", values)),
        finish=lambda: None,
    )
    monkeypatch.setattr(eval_dexmachina, "wandb", fake_wandb)
    monkeypatch.setattr(eval_dexmachina.gs, "init", lambda **kwargs: None)
    monkeypatch.setattr(eval_dexmachina, "evaluate_benchmark", lambda *args, **kwargs: _stub_evaluation())
    argv = ["--checkpoint_path", "step1", "--wandb_run_id", "r", "--device", CPU]
    args = eval_dexmachina.build_parser().parse_args(argv)
    eval_dexmachina.run_benchmark(args)
    kinds = [kind for kind, _ in calls]
    assert kinds == ["define_metric", "log", "summary"]  # defined before the first log
    assert calls[0][1] == (f"{PREFIX}/*", {"step_metric": f"{PREFIX}/env_step"})
    assert f"{PREFIX}/task_hash" in calls[2][1]


def test_the_evaluation_resumes_the_training_run_and_never_creates_one(monkeypatch: pytest.MonkeyPatch) -> None:
    init_kwargs: dict[str, Any] = {}

    def fake_init(**kwargs: Any) -> Any:
        init_kwargs.update(kwargs)
        return SimpleNamespace(summary=SimpleNamespace(update=lambda values: None))

    fake_wandb = SimpleNamespace(
        init=fake_init, define_metric=lambda *a, **k: None, log=lambda values: None, finish=lambda: None
    )
    monkeypatch.setattr(eval_dexmachina, "wandb", fake_wandb)
    monkeypatch.setattr(eval_dexmachina.gs, "init", lambda **kwargs: None)
    monkeypatch.setattr(eval_dexmachina, "evaluate_benchmark", lambda *args, **kwargs: _stub_evaluation())
    args = eval_dexmachina.build_parser().parse_args(
        ["--checkpoint_path", "step1", "--wandb_run_id", "r", "--device", CPU]
    )
    eval_dexmachina.run_benchmark(args)
    assert init_kwargs["id"] == "r"
    assert init_kwargs["resume"] == "must"


@pytest.mark.parametrize(
    "flags, expected",
    [
        ([], {"eval_seed": EVAL_SEED, "allow_dirty_dexmachina": False}),
        (["--eval-seed", "7", "--allow-dirty-dexmachina"], {"eval_seed": 7, "allow_dirty_dexmachina": True}),
    ],
)
def test_the_eval_seed_and_the_dirty_flag_reach_the_evaluation(monkeypatch, flags, expected):
    passed: dict[str, Any] = {}

    def fake_evaluate(checkpoint_dir, device, **kwargs):
        passed.update(kwargs)
        return _stub_evaluation()

    monkeypatch.setattr(eval_dexmachina.gs, "init", lambda **kwargs: None)
    monkeypatch.setattr(eval_dexmachina, "evaluate_benchmark", fake_evaluate)
    eval_dexmachina.main(["--checkpoint_path", "step1", "--device", CPU, *flags])
    assert passed == expected


def test_the_eval_seed_is_set_after_the_env_is_built(tmp_path, monkeypatch):
    step_dir, _ = _save_run(tmp_path)
    calls: list[str] = []

    def stop_after_seeding(seed):
        calls.append(f"seed {seed}")
        raise _Stop

    class _Stop(Exception):
        pass

    monkeypatch.setattr(eval_dexmachina, "make_eval_env", lambda spec, device: calls.append("env"))
    monkeypatch.setattr(eval_dexmachina, "set_random_seed", stop_after_seeding)
    with pytest.raises(_Stop):
        eval_dexmachina.evaluate_benchmark(step_dir, CPU, eval_seed=7)
    assert calls == ["env", "seed 7"]


def test_benchmark_arguments_are_refused_with_the_old_protocol():
    with pytest.raises(SystemExit, match="--eval-seed only apply to the default evaluation"):
        eval_dexmachina.main(["--checkpoint_path", "step1", "--old-protocol", "--eval-seed", "3"])


def test_the_old_protocol_builds_its_envs_with_the_evaluations_non_finite_reward_policy(monkeypatch):
    saved = OmegaConf.create({"env": {"env_type": "dexmachina", "hand": "allegro_hand"}})
    built: list[dict[str, Any]] = []

    class _Stop(Exception):
        pass

    def stop_at_create_envs(**kwargs):
        built.append(kwargs)
        raise _Stop

    monkeypatch.setattr(eval_dexmachina, "compose_eval_config", lambda *args: (saved, 1))
    monkeypatch.setattr(eval_dexmachina, "create_envs", stop_at_create_envs)
    args = SimpleNamespace(video=False, config_path=".", config_name="config", overrides=[])
    with pytest.raises(_Stop):
        eval_dexmachina.run_old_protocol(args)
    assert nonfinite.NonfiniteReward.from_hydra(built[0]) is nonfinite.NonfiniteReward.ZERO


def test_a_saved_config_without_the_non_finite_reward_policy_still_builds_the_evaluation_env():
    saved = OmegaConf.create({"env_type": "dexmachina", "hand": "allegro_hand"})
    kwargs = eval_dexmachina.eval_env_kwargs(saved)
    assert nonfinite.NonfiniteReward.from_hydra(kwargs) is nonfinite.NonfiniteReward.ZERO
    assert kwargs["hand"] == "allegro_hand"


def test_the_old_protocol_warns_that_a_fixed_schedule_ignores_the_step(capsys):
    uenv = SimpleNamespace(curriculum=SimpleNamespace(schedule="fixed"))
    eval_dexmachina.warn_if_step_is_ignored(uenv, step=1234)
    assert "[WARNING]" in capsys.readouterr().out


def test_the_old_protocol_does_not_warn_for_a_uniform_schedule(capsys):
    uenv = SimpleNamespace(curriculum=SimpleNamespace(schedule="uniform"))
    eval_dexmachina.warn_if_step_is_ignored(uenv, step=1234)
    assert capsys.readouterr().out == ""


def test_the_old_protocol_does_not_warn_without_a_curriculum(capsys):
    uenv = SimpleNamespace(curriculum=None)
    eval_dexmachina.warn_if_step_is_ignored(uenv, step=1234)
    assert capsys.readouterr().out == ""


def test_the_old_protocol_calls_the_fixed_schedule_warning(monkeypatch):
    warned: list[tuple[object, int | None]] = []

    class _Stop(Exception):
        pass

    def record_then_stop(uenv, step):
        warned.append((uenv, step))
        raise _Stop

    fake_uenv = SimpleNamespace(curriculum=SimpleNamespace(schedule="fixed"))
    fake_env = SimpleNamespace(env=fake_uenv, observation_space=None, action_space=None)
    env_cfg = {"env_type": "dexmachina", "hand": "allegro_hand", "clip": "obj-clip"}
    saved = OmegaConf.create({"env": env_cfg, "agent": {}})
    monkeypatch.setattr(eval_dexmachina, "compose_eval_config", lambda *args: (saved, 1))
    monkeypatch.setattr(eval_dexmachina, "create_envs", lambda **kwargs: (fake_env, None, None))
    monkeypatch.setattr(eval_dexmachina, "get_demo_state_tensor", lambda uenv, device: None)
    monkeypatch.setattr(eval_dexmachina, "create_agent", lambda **kwargs: SimpleNamespace(load=lambda path: None))
    monkeypatch.setattr(eval_dexmachina, "warn_if_step_is_ignored", record_then_stop)
    args = SimpleNamespace(video=False, config_path=".", config_name="config", overrides=[], device="cpu",
                           checkpoint_path="step1", step=1234)
    with pytest.raises(_Stop):
        eval_dexmachina.run_old_protocol(args)
    assert warned == [(fake_uenv, 1234)]
