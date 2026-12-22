"""scripts/fasttd3/train.sh and test_run.sh evaluate every checkpoint on the benchmark protocol, never best.pt;
train_dexjoco.sh scores only final.pt, on the test scenes.

The real script runs against a temporary copy of the layout it needs, with a fake ``uv`` first on PATH: the fake
"training" writes the checkpoints train.py would write, and the fake "evaluation" records its arguments.
"""

import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from fasttd3_flat import flat_imports

REPO_ROOT = Path(__file__).parents[1]
SEEDS = 3
NUM_TRAIN_ENVS = 2048
TOTAL_TIMESTEPS = math.ceil(50_000_000 / NUM_TRAIN_ENVS)
STEP_CHECKPOINT = f"step{TOTAL_TIMESTEPS // 2}.pt"

FAKE_UV = r"""#!/bin/bash
set -e
if [ "$1 $2 $3 $4 $5 $6" != "run --project $FAKE_ROOT --exact --extra fasttd3" ]; then
    echo "fake uv: unexpected call: $*" >&2
    exit 99
fi
shift 6
case "$*" in
    "dexhand-bench env")
        echo "export WANDB_PROJECT=fake-project" ;;
    "dexhand-bench config dexjoco.worker_python")
        echo "$FAKE_WORKER_PYTHON" ;;
    "python fast_td3/train.py "*)
        exp_name=$(echo "$*" | sed -E 's/.*--exp_name ([^ ]+).*/\1/')
        echo "train $*" >> "$FAKE_LOG"
        ckpt_dir="models/FastTD3/${exp_name}/20261124_000000"
        mkdir -p "$ckpt_dir"
        touch "$ckpt_dir/$FAKE_STEP_CHECKPOINT" "$ckpt_dir/best.pt"
        [ -n "$FAKE_NO_FINAL" ] || touch "$ckpt_dir/final.pt" ;;
    "python fast_td3/eval_dexmachina.py "*|"python fast_td3/eval_dexjoco.py "*)
        echo "$2" >> "$FAKE_LOG.evaluators"
        shift 2
        [ -f "$2" ] || { echo "fake eval: no checkpoint $2" >&2; exit 1; }
        echo "eval $*" >> "$FAKE_LOG"
        [ -z "$FAKE_EVAL_FAILS" ] || exit 1 ;;
    *)
        echo "fake uv: unexpected command: $*" >&2
        exit 99 ;;
esac
"""


def run_train_script(
    tmp_path: Path, *, write_final: bool = True, eval_fails: bool = False, script: str = "train.sh",
    worker_python: str = sys.executable, agent: str | None = None,
) -> tuple[subprocess.CompletedProcess, list[str]]:
    root = tmp_path / "repo"
    (root / "scripts/fasttd3").mkdir(parents=True)
    shutil.copy(REPO_ROOT / "scripts/common.sh", root / "scripts/common.sh")
    shutil.copy(REPO_ROOT / f"scripts/fasttd3/{script}", root / f"scripts/fasttd3/{script}")
    shutil.copy(REPO_ROOT / "scripts/fasttd3/agent_args.sh", root / "scripts/fasttd3/agent_args.sh")
    (root / "algorithms/FastTD3").mkdir(parents=True)
    retarget = root / "environments/dexmachina/dexmachina/assets/contact_retarget/allegro_hand/s01/box_use_01.npy"
    retarget.parent.mkdir(parents=True)
    retarget.touch()

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "uv").write_text(FAKE_UV)
    (bin_dir / "uv").chmod(0o755)
    log = tmp_path / "calls.log"
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "UV_PROJECT_ENVIRONMENT": str(tmp_path / "venv"),
        "FAKE_ROOT": str(root),
        "FAKE_LOG": str(log),
        "FAKE_STEP_CHECKPOINT": STEP_CHECKPOINT,
        "FAKE_WORKER_PYTHON": worker_python,
    }
    if not write_final:
        env["FAKE_NO_FINAL"] = "1"
    if agent is not None:
        env["AGENT"] = agent
    if eval_fails:
        env["FAKE_EVAL_FAILS"] = "1"
    result = subprocess.run(
        ["bash", str(root / f"scripts/fasttd3/{script}")], env=env, capture_output=True, text=True, timeout=60
    )
    calls = log.read_text().splitlines() if log.exists() else []
    return result, calls


def evaluations_per_run(calls: list[str]) -> list[list[str]]:
    runs: list[list[str]] = []
    for call in calls:
        if call.startswith("train "):
            runs.append([])
        else:
            runs[-1].append(call.removeprefix("eval "))
    return runs


def evaluated_checkpoints(evaluations: list[str]) -> list[str]:
    """The checkpoint names, after checking every call is exactly `--checkpoint <path> --wandb`."""
    words = [evaluation.split() for evaluation in evaluations]
    assert all(len(w) == 3 and w[0] == "--checkpoint" and w[2] == "--wandb" for w in words), evaluations
    return [Path(w[1]).name for w in words]


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_each_run_evaluates_the_step_checkpoint_and_the_final_checkpoint(tmp_path):
    result, calls = run_train_script(tmp_path)
    assert result.returncode == 0, result.stderr

    runs = evaluations_per_run(calls)
    assert len(runs) == SEEDS
    for evaluations in runs:
        assert evaluated_checkpoints(evaluations) == [STEP_CHECKPOINT, "final.pt"]


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_each_run_trains_the_benchmark_budget_rounded_up_like_dexmachina(tmp_path):
    benchmark_task = pytest.importorskip("dexmachina.envs.benchmark_task", reason="needs genesis and dexmachina")
    result, calls = run_train_script(tmp_path)
    assert result.returncode == 0, result.stderr

    trainings = [call.split() for call in calls if call.startswith("train ")]
    assert len(trainings) == SEEDS
    for words in trainings:
        num_envs = int(words[words.index("--num_envs") + 1])
        total_timesteps = int(words[words.index("--total_timesteps") + 1])
        assert total_timesteps == benchmark_task.interaction_steps(
            benchmark_task.BENCHMARK_BUDGET_ENV_STEPS, num_envs
        ), "train.sh must train dexmachina's benchmark budget, rounded up to whole vec-env steps"


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_a_failing_evaluation_stops_the_script_and_names_the_checkpoint(tmp_path):
    result, calls = run_train_script(tmp_path, eval_fails=True)
    assert result.returncode != 0
    ((evaluation,),) = evaluations_per_run(calls)
    (checkpoint,) = evaluated_checkpoints([evaluation])
    assert checkpoint == STEP_CHECKPOINT
    assert f"Evaluating {evaluation.split()[1]} failed" in result.stderr


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_the_smoke_test_evaluates_its_checkpoints_the_same_way(tmp_path):
    result, calls = run_train_script(tmp_path, script="test_run.sh")
    assert result.returncode == 0, result.stderr
    (evaluations,) = evaluations_per_run(calls)
    assert evaluated_checkpoints(evaluations) == [STEP_CHECKPOINT, "final.pt"]


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_a_missing_final_checkpoint_stops_the_script(tmp_path):
    result, calls = run_train_script(tmp_path, write_final=False)
    assert result.returncode != 0
    assert len(evaluations_per_run(calls)) == 1
    assert "final.pt is missing" in result.stderr


DEXJOCO_SCRIPT = "train_dexjoco.sh"


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_each_dexjoco_run_scores_only_its_final_checkpoint_on_the_test_scenes(tmp_path):
    result, calls = run_train_script(tmp_path, script=DEXJOCO_SCRIPT)
    assert result.returncode == 0, result.stderr
    runs = evaluations_per_run(calls)
    assert len(runs) == SEEDS
    assert all(evaluated_checkpoints(evaluations) == ["final.pt"] for evaluations in runs)
    evaluators = (tmp_path / "calls.log.evaluators").read_text().split()
    assert set(evaluators) == {"fast_td3/eval_dexjoco.py"}


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_the_dexjoco_runs_differ_in_the_seed_and_keep_the_default_budget_and_replay(tmp_path, monkeypatch):
    pytest.importorskip("fast_td3.fast_td3_utils", reason="needs the fasttd3 extra")
    result, calls = run_train_script(tmp_path, script=DEXJOCO_SCRIPT)
    assert result.returncode == 0, result.stderr
    with flat_imports(monkeypatch):
        import tyro
        from hyperparams import DexJoCoArgs

        runs = [tyro.cli(DexJoCoArgs, args=call.split()[3:]) for call in calls if call.startswith("train ")]
        defaults = DexJoCoArgs()
    assert len({run.seed for run in runs}) == SEEDS
    for run in runs:
        assert (run.env_name, run.worker_python) == ("dexjoco|inspire|pick_bucket", sys.executable)
        for name in ("num_envs", "total_timesteps", "learning_starts", "buffer_size", "num_updates", "batch_size"):
            assert getattr(run, name) == getattr(defaults, name), name


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_a_missing_simulator_python_stops_the_dexjoco_script_before_training(tmp_path):
    result, calls = run_train_script(tmp_path, script=DEXJOCO_SCRIPT, worker_python="")
    assert result.returncode != 0
    assert calls == []
    assert "dexjoco.worker_python" in result.stderr


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize(
    ("failure", "message"),
    [({"write_final": False}, "final.pt' is missing"), ({"eval_fails": True}, "failed. To score")],
)
def test_an_unfinished_or_unscored_dexjoco_run_stops_the_script(tmp_path, failure, message):
    result, calls = run_train_script(tmp_path, script=DEXJOCO_SCRIPT, **failure)
    assert result.returncode != 0
    assert sum(call.startswith("train ") for call in calls) == 1
    assert message in result.stderr


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize(("script", "group_suffix"), [("train.sh", ""), (DEXJOCO_SCRIPT, "_DexJoCo")])
@pytest.mark.parametrize(
    ("agent", "trained_agent", "group"),
    [(None, "fasttd3_simbav2", "FastTD3_SimbaV2"), ("fasttd3", "fasttd3", "FastTD3")],
)
def test_the_scripts_train_simbav2_unless_agent_says_otherwise(
    tmp_path, script, group_suffix, agent, trained_agent, group
):
    result, calls = run_train_script(tmp_path, script=script, agent=agent)
    assert result.returncode == 0, result.stderr
    trainings = [call.split() for call in calls if call.startswith("train ")]
    assert len(trainings) == SEEDS
    for words in trainings:
        chosen = (words[words.index("--agent") + 1], words[words.index("--group_name") + 1])
        assert chosen == (trained_agent, group + group_suffix), "SimbaV2 unless AGENT says otherwise"
        assert ("--weight_decay" in words) == (trained_agent == "fasttd3_simbav2"), "each agent has its own settings"
        if script == DEXJOCO_SCRIPT:
            exp_name = words[words.index("--exp_name") + 1]
            assert exp_name.startswith(f"dexjoco_{trained_agent}_inspire_"), "the agents share a checkpoint directory"


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_an_unknown_agent_stops_the_dexjoco_script_before_training(tmp_path):
    result, calls = run_train_script(tmp_path, script=DEXJOCO_SCRIPT, agent="simba")
    assert result.returncode != 0
    assert calls == []
    assert "use fasttd3_simbav2 or fasttd3" in result.stderr
