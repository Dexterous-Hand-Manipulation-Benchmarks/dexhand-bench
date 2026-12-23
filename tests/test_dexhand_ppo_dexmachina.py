"""dexhand-ppo end to end on the real DexMachina env (CPU): the benchmark task, training, curriculum, the shared
evaluation, checkpoints, run spec and provenance."""
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from fakes import FakeWandb

pytestmark = pytest.mark.sim
dex = pytest.importorskip("dexhand_ppo.envs.dexmachina", reason="needs the dexhand-ppo extra")
from dexhand_ppo.config import Config  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

BENCHMARK_ENV = Path(dex.__file__).parents[1] / "configs" / "env" / "dexmachina.yaml"
# The test runs' length (2 iterations of 2 envs x 8 steps); with the benchmark budget patched to it, a run is the
# protocol's.
RUN_TOTAL_STEPS = 32
WANDB_RUN = {"id": "abc123", "project": "test", "entity": None}


def _cfg(tmp_path, preset_overrides=None):
    cfg = OmegaConf.merge(OmegaConf.structured(Config), OmegaConf.load(BENCHMARK_ENV), {
        "device": "cpu", "total_steps": RUN_TOTAL_STEPS, "run_dir": str(tmp_path / "run"),
        "env": {"num_envs": 2},
        "ppo": {"num_steps": 8, "num_minibatches": 2},
        "eval": {"interval_steps": 16}, "checkpoint": {"interval_steps": 16},
    }, preset_overrides or {})
    return cfg


def test_short_training_run(genesis_cpu, isolated_hand_cfgs, monkeypatch, tmp_path):
    from dexhand_ppo.train import train
    from dexmachina.envs.benchmark_task import RunChoices, benchmark_spec
    from dexmachina.envs.evaluation import load_trajectory, score
    from dexmachina.envs.factory import task_hash
    from dexmachina.envs.run_spec import load_run_spec
    from dexmachina.envs.spec import EnvSpec

    cfg = _cfg(tmp_path, {"diagnostic": True})     # 32 env steps of the 50M budget
    result = train(cfg)
    assert result["global_step"] == 32
    run_dir = Path(cfg.run_dir)
    expected_spec = benchmark_spec(RunChoices(hand="allegro_hand", clip="box-30-230", seed=0, num_envs=2))
    provenance = json.loads((run_dir / "provenance.json").read_text())
    assert EnvSpec.from_json(json.dumps(provenance["env"]["spec"])) == expected_spec
    assert provenance["env"]["task_hash"] == task_hash(expected_spec)
    assert (provenance["env"]["obs_dim"], provenance["env"]["action_dim"]) == (510, 44)
    assert provenance["env"]["max_episode_length"] == 200
    assert provenance["env"]["curriculum_zero_epoch"] == 9000
    run_spec = load_run_spec(run_dir / "checkpoints")
    # spec and reward overrides are all that build_env_kwargs reads, so the env got the benchmark task's kwargs
    assert run_spec.spec == expected_spec and run_spec.reward_overrides == {}
    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    last = metrics[-1]
    assert last["curriculum/epoch"] == 5000 and last["train/nan_rewards"] == 0
    for key in ("eval/auc_add", "eval/auc_add_of_mean", "eval/floor/auc_add", "eval/drop_rate"):
        assert 0.0 <= last[key] <= 1.0, key
    # The floor is deterministic on CPU: an evaluation that leaked state into the next would change it.
    evaluations = [m for m in metrics if "eval/floor/auc_add" in m]
    assert len(evaluations) == 2
    floors = [{k: v for k, v in m.items() if k.startswith("eval/floor/")} for m in evaluations]
    assert floors[0] == floors[1]
    final_trajectory = run_dir / "eval_trajectories" / "trajectory_step_32.npz"
    saved = sorted(p.name for p in final_trajectory.parent.iterdir())
    assert saved == ["trajectory_step_16.npz", final_trajectory.name]
    assert score(load_trajectory(final_trajectory)).auc_add == last["eval/auc_add"]
    for name in ("final.pt", "best.pt", "step_16.pt"):
        assert (run_dir / "checkpoints" / name).exists()

    # The checkpoint evaluation, as train.sh calls it (device from the run's config.json, fresh eval env from
    # env_spec.json, EVAL_SEED). 32 env steps of the 50M budget are not the protocol's score: refused before any
    # evaluation work, and with --diagnostic scored into diagnostic files that never reach W&B (spec sim case ii).
    from dexhand_ppo.eval_dexmachina import main as evaluate_checkpoint
    from dexmachina.envs.run_spec import current_dexmachina_state

    final = run_dir / "checkpoints" / "final.pt"
    with pytest.raises(RuntimeError, match="stopped short of the budget"):
        evaluate_checkpoint(["--checkpoint", str(final)])
    assert _result_files(final) == []
    wandb = _fake_wandb(run_dir, monkeypatch)       # a W&B record exists, so a resume would be possible
    evaluate_checkpoint(["--checkpoint", str(final), "--diagnostic"])
    assert wandb.init_calls == [], "a diagnostic evaluation never touches W&B"
    sha12 = current_dexmachina_state().sha[:12]
    assert _result_files(final) == [f"diagnostic_final_{sha12}.json", f"diagnostic_trajectory_final_{sha12}.npz"]
    result = json.loads((final.parent / f"diagnostic_final_{sha12}.json").read_text())
    assert result["reportable"] is False
    assert any("stopped short of the budget" in reason for reason in result["not_reportable_because"])
    # the same evaluation as a reportable one: it reproduces the run's last online evaluation exactly
    assert score(load_trajectory(final.parent / f"diagnostic_trajectory_final_{sha12}.npz")) == score(
        load_trajectory(final_trajectory))
    assert result["metrics"]["benchmark/auc_add"] == last["eval/auc_add"]
    assert result["metrics"]["benchmark/floor/auc_add"] == last["eval/floor/auc_add"]
    assert (result["metrics"]["benchmark/checkpoint_step"], result["metrics"]["benchmark/env_step"]) == (2, 32)
    assert result["provenance"]["benchmark/task_hash"] == task_hash(expected_spec)
    # what the evaluation ran on: the training device from config.json, and the code it scored with
    assert result["evaluation"]["device"] == "cpu"
    evaluated_sha = result["provenance"]["benchmark/dexmachina_sha/evaluated"]
    assert evaluated_sha.startswith(sha12)
    assert result["evaluation"]["repos"]["dexmachina"]["commit"] == evaluated_sha
    with pytest.raises(FileExistsError, match="exists already"):
        evaluate_checkpoint(["--checkpoint", str(final), "--diagnostic"])


def _result_files(checkpoint):
    return sorted(p.name for p in checkpoint.parent.iterdir() if p.name.startswith(("benchmark_", "diagnostic_")))


def _fake_wandb(run_dir, monkeypatch):
    """The run's W&B record and a fake wandb module (no test reaches W&B)."""
    (run_dir / "wandb_run.json").write_text(json.dumps(WANDB_RUN) + "\n")
    wandb = FakeWandb(events=[])
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    return wandb


def _patch_budget(monkeypatch, budget_env_steps):
    """The benchmark task's budget, for training and evaluation alike (both build it with benchmark_spec)."""
    from dexmachina.envs import benchmark_task

    monkeypatch.setattr(benchmark_task, "BENCHMARK_TASK",
                        replace(benchmark_task.BENCHMARK_TASK, budget_env_steps=budget_env_steps))


def test_a_run_that_reaches_the_benchmark_budget_is_reportable_and_its_score_reproduces_the_last_online_evaluation(
        genesis_cpu, isolated_hand_cfgs, clean_checkouts, monkeypatch, tmp_path):
    # spec sim case (i), 2l, 7: the budget patched to the run's 32 env steps
    # catches: a rule that refuses a run meeting every condition (e.g. the taichi version tuple read back as a list),
    # a precision check before the env build or after the W&B resume, W&B not resumed or no benchmark/reportable
    import torch
    from dexhand_ppo.eval_dexmachina import main as evaluate_checkpoint
    from dexhand_ppo.train import train
    from dexmachina.envs.evaluation import load_trajectory, score
    from dexmachina.envs.run_spec import current_dexmachina_state

    _patch_budget(monkeypatch, RUN_TOTAL_STEPS)
    cfg = _cfg(tmp_path)
    train(cfg)
    run_dir = Path(cfg.run_dir)
    last = json.loads((run_dir / "metrics.jsonl").read_text().splitlines()[-1])
    final = run_dir / "checkpoints" / "final.pt"
    sha12 = current_dexmachina_state().sha[:12]

    # A run trained without W&B has no W&B run to log into.
    with pytest.raises(FileNotFoundError, match="trained without W&B"):
        evaluate_checkpoint(["--checkpoint", str(final), "--wandb"])
    assert _result_files(final) == []

    wandb = _fake_wandb(run_dir, monkeypatch)
    # The matmul precision changed since training: refused after the env build, before W&B and any result file.
    precision = (torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32,
                 torch.backends.cudnn.allow_tf32)
    torch.set_float32_matmul_precision("high" if precision[0] != "high" else "highest")
    try:
        with pytest.raises(RuntimeError, match="--diagnostic"):
            evaluate_checkpoint(["--checkpoint", str(final), "--wandb"])
    finally:
        torch.set_float32_matmul_precision(precision[0])
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = precision[1:]
    assert wandb.init_calls == [] and _result_files(final) == []

    evaluate_checkpoint(["--checkpoint", str(final), "--wandb"])
    assert _result_files(final) == [f"benchmark_final_{sha12}.json", f"benchmark_trajectory_final_{sha12}.npz"]
    result = json.loads((final.parent / f"benchmark_final_{sha12}.json").read_text())
    assert result["reportable"] is True and result["not_reportable_because"] == []
    assert score(load_trajectory(final.parent / f"benchmark_trajectory_final_{sha12}.npz")) == score(
        load_trajectory(run_dir / "eval_trajectories" / "trajectory_step_32.npz"))
    assert result["metrics"]["benchmark/auc_add"] == last["eval/auc_add"]
    assert set(result["evaluation"]["torch_precision"]) == {"float32_matmul_precision", "cuda_matmul_allow_tf32",
                                                            "cudnn_allow_tf32"}
    assert "hardware" in result["evaluation"]
    assert len(wandb.init_calls) == 1 and wandb.init_calls[0].get("resume") == "must"
    assert wandb.init_calls[0].get("id") == WANDB_RUN["id"]
    assert wandb.run.summary == {**result["provenance"], "benchmark/reportable": True}
    logged = {key: value for data in wandb.run.logged for key, value in data.items()}
    assert all(logged[key] == pytest.approx(value) for key, value in result["metrics"].items())
    assert wandb.run.finish_calls == 1
    with pytest.raises(FileExistsError, match="exists already"):
        evaluate_checkpoint(["--checkpoint", str(final)])


def test_a_run_whose_total_steps_end_before_the_budget_is_refused_as_stopped_short(
        genesis_cpu, isolated_hand_cfgs, monkeypatch, tmp_path):
    # spec sim case (iii): 16 env steps against a budget of 32; refused before Genesis, so no clean checkout needed
    # catches: comparing the checkpoint's env steps with the run's own total_steps instead of the budget
    from dexhand_ppo.eval_dexmachina import main as evaluate_checkpoint
    from dexhand_ppo.train import train

    _patch_budget(monkeypatch, RUN_TOTAL_STEPS)
    cfg = _cfg(tmp_path, {"total_steps": RUN_TOTAL_STEPS // 2, "diagnostic": True})
    assert train(cfg)["global_step"] == RUN_TOTAL_STEPS // 2
    final = Path(cfg.run_dir) / "checkpoints" / "final.pt"
    with pytest.raises(RuntimeError, match="stopped short of the budget"):
        evaluate_checkpoint(["--checkpoint", str(final)])
    assert _result_files(final) == []


def test_an_evaluation_leaves_the_global_random_streams_alone(genesis_cpu, isolated_hand_cfgs, tmp_path):
    # The online evaluation sets no seed because nothing random reaches it; reseeding would change training.
    import random

    import numpy as np
    import torch

    cfg = _cfg(tmp_path)
    evaluator = dex.DexMachinaEvaluator(dex.run_spec(cfg), torch.device("cpu"), tmp_path / "trajectories")
    before = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    evaluator.evaluate(lambda obs: torch.zeros(obs.shape[0], evaluator.env.action_dim), global_step=0)
    after = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    assert before[0] == after[0]
    numpy_before, numpy_after = cast(tuple[Any, ...], before[1]), cast(tuple[Any, ...], after[1])
    assert all(np.array_equal(a, b) for a, b in zip(numpy_before[1:3], numpy_after[1:3]))
    assert torch.equal(before[2], after[2])
