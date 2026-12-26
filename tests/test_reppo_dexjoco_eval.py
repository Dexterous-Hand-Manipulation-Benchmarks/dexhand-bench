"""How a REPPO DexJoCo run is scored (`src.jaxrl.eval_dexjoco`): the final checkpoint on the test scenes, the learning
curve on the validation scenes.

One short training run on dexjoco_env's fake simulation gives a real run dir; each test evaluates a copy of it with real
worker processes (no MuJoCo). The fake's outcomes follow from the scene seed alone, so every score is known, and which
checkpoint played is read off the policy's action.
"""

import json
import math
import shutil
import sys
from collections.abc import Callable
from dataclasses import replace
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

# Skip only where the reppo extra is not installed; any other import error (e.g. a broken jaxlib) must fail loudly.
reppo = pytest.importorskip("src.jaxrl.reppo", reason="needs the reppo extra", exc_type=ModuleNotFoundError)
fake_sim = pytest.importorskip("dexjoco_env.fake_sim", reason="needs the dexjoco_env package")
import src.jaxrl.eval_dexjoco as ev  # noqa: E402  (after the skip)  # pyright: ignore[reportMissingImports]
from dexjoco_env.eval_protocol import EvalScene  # noqa: E402
from dexjoco_env.evaluation import evaluate, evaluate_with_poses  # noqa: E402
from dexjoco_env.pool import DexJocoVecEnv  # noqa: E402
from dexjoco_env.pose_file import load_poses  # noqa: E402
from dexjoco_env.spec import ObsBlock, SeedPolicy  # noqa: E402

from fakes import FakeWandb  # noqa: E402  (imports dexmachina)
from test_reppo_dexjoco import (  # noqa: E402
    CHECKOUT,
    HEAD,
    NUM_CURVE_SCENES,
    NUM_EVAL_ENVS,
    OBS_DIM,
    OTHER_HEAD,
    RUN_SEED,
    RUN_STEPS,
    SPEC,
    WANDB_RUN,
    WORKER_MUJOCO,
    train_dexjoco_run,
)
from test_reppo_dexmachina_eval import GitStandIn, restored_precision  # noqa: E402, F401  (a fixture)

FINAL = f"checkpoint_seed_{RUN_SEED}_final"
CURVE_STEPS = (16, 32)  # before the end; the last step checkpoint (48) holds the final one's state
EVAL_SUCCESS_STEP, SUCCESS_SPREAD = 2, 4
# Success at step 2 + seed % 5, horizon 5: a seed that ends in 4 fails. Not sorted, so another order shows.
TEST_SCENES = tuple(EvalScene(10_000_000 + n, 900 + n) for n in (4, 0, 2, 1))
TEST_STEPS, TEST_SUCCESS = (5, 2, 4, 3), (False, True, True, True)
VALIDATION_SEEDS = (20_000_004, 20_000_000, 20_000_001)
CURVE_EPISODE_STEPS = (5, 2)
Z_95 = 1.959964
RESULT_PREFIXES = ("benchmark_", "curve_", "diagnostic_")
PROBE = torch.tensor([[1.0e5, 2.0, 0.1, -0.2]])
OTHER_COMMIT = "0123456789abcdef0123456789abcdef01234567"
TRAINED_PROBLEM, EVALUATED_PROBLEM = "uncommitted change:  M trained.py", "uncommitted change:  M evaluated.py"


def step_name(steps: int) -> str:
    return f"checkpoint_seed_{RUN_SEED}_step_{steps}"


def benchmark_files(head: str = HEAD) -> list[str]:
    return [f"benchmark_{FINAL}_{head[:12]}.json", f"benchmark_poses_{FINAL}_{head[:12]}.npz"]


def curve_file(checkpoint: str) -> str:
    return f"curve_{checkpoint}_{HEAD[:12]}.json"


CURVE_FILES = [curve_file(name) for name in (*map(step_name, CURVE_STEPS), FINAL)]


# --- the run and the fakes -----------------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def git(monkeypatch, tmp_path_factory) -> GitStandIn:
    """Every checkout is clean, whatever state the tests run in."""
    return GitStandIn(tmp_path_factory.mktemp("git"), monkeypatch)


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory) -> Path:
    with pytest.MonkeyPatch.context() as patch:
        GitStandIn(tmp_path_factory.mktemp("git"), patch)
        return train_dexjoco_run(tmp_path_factory.mktemp("trained") / "run", patch).run_dir


@pytest.fixture
def run(trained_run, tmp_path) -> Path:
    return Path(shutil.copytree(trained_run, tmp_path / "run"))


class EvalFakes:
    """The names through which the script reaches the pool, the scenes, the episodes and W&B, faked and recorded."""

    def __init__(self, monkeypatch, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.factory = fake_sim.FakeFactory(
            SPEC, success_step=EVAL_SUCCESS_STEP, success_step_spread=SUCCESS_SPREAD
        )  # fmt: skip
        self.checkout = dict(CHECKOUT)
        self.edit_spec: Callable[[Any], Any] = lambda spec: spec
        self.test_scenes = TEST_SCENES
        self.fail_at_play: int | None = None
        self.pools: list[Any] = []
        self.pool_arguments: list[dict[str, Any]] = []
        self.checkout_calls: list[str] = []
        self.scene_calls: list[tuple[Any, ...]] = []
        self.plays: list[dict[str, Any]] = []
        self.events: list[str] = []
        self.wandb = FakeWandb(self.events)
        log = self.wandb.run.log
        self.wandb.run.log = lambda *args, **kwargs: (self.events.append("log"), log(*args, **kwargs))[1]
        monkeypatch.setitem(sys.modules, "wandb", self.wandb)
        monkeypatch.setattr(ev, "wandb", self.wandb, raising=False)
        self.worker_mujoco = WORKER_MUJOCO
        for name in ("build_pool", "dexjoco_checkout", "eval_scenes", "validation_scenes"):
            monkeypatch.setattr(ev, name, getattr(self, name))
        monkeypatch.setattr(ev, "worker_mujoco_version", lambda worker_python: self.worker_mujoco)
        # save_poses reads the commits itself; CI has no simulator checkout
        monkeypatch.setattr("dexjoco_env.pose_file.checkout_state", lambda: SimpleNamespace(**self.checkout))
        monkeypatch.setattr(ev, "play_scenes", lambda *args: self.play(evaluate, *args))
        monkeypatch.setattr(ev, "evaluate_with_poses", lambda *args: self.play(evaluate_with_poses, *args))

    def build_pool(self, cfg_env, num_envs, run_seed, device, record_poses=False):
        pool = DexJocoVecEnv(self.factory, sys.executable, num_envs, run_seed, str(device), record_poses=record_poses)
        self.pools.append(pool)
        worker_python = cfg_env["worker_python"]
        self.pool_arguments.append(
            {"num_envs": num_envs, "worker_python": str(worker_python), "record_poses": record_poses}
        )
        pool.spec = self.edit_spec(pool.spec)
        return pool

    def dexjoco_checkout(self, worker_python):
        self.checkout_calls.append(str(worker_python))
        return dict(self.checkout)

    def eval_scenes(self, task):
        self.scene_calls.append(("test", task))
        return self.test_scenes

    def validation_scenes(self, task, count):
        self.scene_calls.append(("validation", task, count))
        return tuple(EvalScene(seed, seed) for seed in VALIDATION_SEEDS[:count])

    def play(self, real_play, env, policy, scenes):
        files_before = result_files(self.run_dir)
        if self.fail_at_play == len(self.plays):
            raise RuntimeError("the simulator died")
        self.events.append("play")
        action = policy(PROBE.clone(), [scenes[0]]).clone()
        self.plays.append({"scenes": tuple(scenes), "action": action, "files_before": files_before})
        return real_play(env, policy, scenes)


@pytest.fixture
def fakes(monkeypatch, run):
    fakes = EvalFakes(monkeypatch, run)
    yield fakes
    for pool in fakes.pools:
        pool.close()


def checkpoints_of(run_dir: Path) -> Path:
    return run_dir / "checkpoints"


def result_files(run_dir: Path) -> list[str]:
    return sorted(path.name for path in run_dir.rglob("*") if path.name.startswith(RESULT_PREFIXES))


def files(run_dir: Path) -> dict[str, bytes]:
    return {str(path.relative_to(run_dir)): path.read_bytes() for path in run_dir.rglob("*") if path.is_file()}


def _reject_constant(name: str):
    raise ValueError(f"not strict JSON: {name}")


def load_result(run_dir: Path, name: str) -> dict[str, Any]:
    return json.loads((checkpoints_of(run_dir) / name).read_text(), parse_constant=_reject_constant)


def edit_json(path: Path, edit: Callable[[Any], Any]) -> None:
    data = json.loads(path.read_text())
    edit(data)
    path.write_text(json.dumps(data))


def edit_provenance(run_dir: Path, edit: Callable[[Any], Any]) -> None:
    edit_json(run_dir / "provenance.json", edit)


def nodes(tree: Any):
    """Every value of a JSON tree, so that a record can be searched without fixing its layout."""
    yield tree
    for child in tree.values() if isinstance(tree, dict) else tree if isinstance(tree, list) else ():
        yield from nodes(child)


def assert_nothing_happened(fakes: EvalFakes, run_dir: Path, files_before: dict[str, bytes]) -> None:
    assert fakes.plays == [] and fakes.pools == [], "refused only after the pool was built"
    assert fakes.wandb.init_calls == []
    assert files(run_dir) == files_before, "the refused evaluation wrote or changed files"


# --- expected scores -----------------------------------------------------------------------------------------------


def wilson(successes: int, n: int) -> tuple[float, float]:
    rate = successes / n
    scale = 1.0 + Z_95**2 / n
    centre = (rate + Z_95**2 / (2 * n)) / scale
    half = Z_95 * math.sqrt(rate * (1.0 - rate) / n + Z_95**2 / (4 * n**2)) / scale
    return centre - half, centre + half


def fake_progress(steps: int) -> dict[str, float]:
    """Every measure of the fake is monotone, so an episode's aggregate is its value at the last step."""
    return {
        fake_sim.WRIST_FOOD_DISTANCE: fake_sim.FAKE_START_DISTANCE - steps,
        fake_sim.FOOD_RISE: fake_sim.FAKE_RISE_PER_STEP * steps,
        fake_sim.HAND_FOOD_CONTACT: float(steps >= fake_sim.HAND_FOOD_CONTACT_STEP),
        fake_sim.FOOD_IN_BUCKET: float(steps >= fake_sim.FOOD_IN_BUCKET_STEP),
        fake_sim.BUCKET_LIFT: fake_sim.FAKE_LIFT_PER_STEP * steps,
    }


def mean_progress(all_steps) -> dict[str, float]:
    rows = [fake_progress(steps) for steps in all_steps]
    return {name: sum(row[name] for row in rows) / len(rows) for name in rows[0]}


def expected_final_metrics() -> dict[str, float]:
    n, successes = len(TEST_SCENES), sum(TEST_SUCCESS)
    low, high = wilson(successes, n)
    success_steps = [steps for steps, success in zip(TEST_STEPS, TEST_SUCCESS, strict=True) if success]
    return {
        "eval/dexjoco_success_final": successes / n,
        "eval/dexjoco_success_ci_low_final": low,
        "eval/dexjoco_success_ci_high_final": high,
        "eval/return_final": successes / n,  # the pool's own reward: 1 on the success step
        "eval/ep_length_final": sum(TEST_STEPS) / n,
        "eval/diverged_final": 0.0,
        "eval/episodes_final": n,
        "eval/time_to_success_s_final": SPEC.control_dt * sum(success_steps) / len(success_steps),
        "eval/checkpoint_iteration_final": 3,
        "eval/env_step_final": RUN_STEPS,
        **{f"eval/progress/{name}_final": value for name, value in mean_progress(TEST_STEPS).items()},
    }


def expected_curve_metrics() -> dict[str, float]:
    low, high = wilson(1, NUM_CURVE_SCENES)
    return {
        "eval/success": 0.5, "eval/success_ci_low": low, "eval/success_ci_high": high, "eval/return": 0.5,
        "eval/length": sum(CURVE_EPISODE_STEPS) / NUM_CURVE_SCENES, "eval/diverged": 0.0,
        "eval/episodes": NUM_CURVE_SCENES,
        **{f"eval/progress/{name}": value for name, value in mean_progress(CURVE_EPISODE_STEPS).items()},
    }  # fmt: skip


def assert_metrics(actual: dict[str, Any], expected: dict[str, float]) -> None:
    assert {key: actual.get(key) for key in expected} == pytest.approx(expected, rel=1e-6)


# --- the whole run -------------------------------------------------------------------------------------------------


def test_only_the_final_checkpoint_plays_the_test_scenes_and_every_checkpoint_the_validation_scenes(run, fakes):
    # catches: the curve scored on the test scenes, another checkpoint's score under the final one's name, the final
    # state scored twice in the curve (its step checkpoint), one pool per checkpoint or one of the training's size,
    # scenes sorted or cut, curve metrics under final names, a record that differs from its file, a policy that
    # normalises with another constant than the run's config (1e-4)
    records = ev.evaluate_run(run)

    validation = tuple(EvalScene(seed, seed) for seed in VALIDATION_SEEDS[:NUM_CURVE_SCENES])
    assert [play["scenes"] for play in fakes.plays] == [TEST_SCENES, *[validation] * 3], "final test score first"
    assert set(fakes.scene_calls) == {("test", "fake"), ("validation", "fake", NUM_CURVE_SCENES)}
    assert fakes.pool_arguments == [
        {"num_envs": NUM_EVAL_ENVS, "worker_python": sys.executable, "record_poses": True}
    ], "one pool of num_eval_envs workers"
    assert fakes.pools[0]._closed

    assert result_files(run) == sorted(benchmark_files() + CURVE_FILES)
    final = load_result(run, benchmark_files()[0])
    curve = [load_result(run, name) for name in CURVE_FILES]
    assert records[0] == final and len(records) == 4
    assert all(record in records[1:] for record in curve)

    # Which checkpoint played: the files that a play leaves behind name it, its action tells the policy.
    files_after = [play["files_before"] for play in fakes.plays[1:]] + [result_files(run)]
    actions = {}
    for play, after in zip(fakes.plays, files_after, strict=True):
        (written,) = {name for name in after if name.endswith(".json")} - set(play["files_before"])
        actions[written] = play["action"]
    assert set(actions) == {benchmark_files()[0], *CURVE_FILES}, "each score is on disk before the next one is played"
    assert torch.equal(actions[benchmark_files()[0]], actions[curve_file(FINAL)]), "the same final policy"
    policies = [actions[name] for name in CURVE_FILES]
    assert not any(torch.allclose(a, b) for i, a in enumerate(policies) for b in policies[:i])
    hyperparameters = json.loads((run / "config.json").read_text())["hyperparameters"]
    checkpoint = ev.load_checkpoint(checkpoints_of(run) / FINAL, hyperparameters)

    def action_with(eps):
        obs = (PROBE.numpy() - checkpoint.obs_mean) / np.sqrt(checkpoint.obs_var + eps)
        return np.asarray(checkpoint.actor.det_action(obs)).clip(-0.999, 0.999)

    played = actions[benchmark_files()[0]].numpy()
    np.testing.assert_allclose(played, action_with(1e-4), atol=1e-5, err_msg="not reppo_dexjoco's obs_norm_eps")
    assert np.abs(played - action_with(0.01)).max() > 1e-3, "the constant changes nothing here"

    assert (final["reportable"], final["not_reportable_because"]) == (True, [])
    assert set(final["metrics"]) == set(expected_final_metrics())
    assert_metrics(final["metrics"], expected_final_metrics())
    for record in curve:
        assert_metrics(record["metrics"], expected_curve_metrics())
        assert not [key for key in record["metrics"] if key.endswith("_final")]


def test_the_result_holds_every_episode_in_scene_order_with_its_poses_and_where_it_comes_from(run, fakes):
    # catches: episodes in the order they finished, enums as numbers, poses of other episodes or without the reset or
    # the last state, no record of the workers' simulator
    ev.main(["--run-dir", str(run), "--no-curve"])
    assert result_files(run) == sorted(benchmark_files()), "--no-curve plays the test scenes alone"
    assert len(fakes.plays) == 1
    record = load_result(run, benchmark_files()[0])
    poses = load_poses(checkpoints_of(run) / benchmark_files()[1])
    assert (poses.task, poses.hand) == ("fake", "fake")
    assert (poses.dexjoco_env_head, poses.simulator_head) == (CHECKOUT["head"], CHECKOUT["simulator_head"])
    assert poses.scene_seeds == tuple(scene.scene_seed for scene in TEST_SCENES)
    assert len(record["episodes"]) == len(poses.poses) == len(TEST_SCENES)
    rows = zip(record["episodes"], poses.poses, TEST_SCENES, TEST_STEPS, TEST_SUCCESS, strict=True)
    for episode, pose, scene, steps, success in rows:
        assert episode["scene"] == {"scene_seed": scene.scene_seed, "policy_seed": scene.policy_seed}
        assert (episode["success"], episode["steps"]) == (success, steps)
        assert episode["end_cause"] == ("SUCCESS" if success else "HORIZON")
        assert episode["time_to_success_s"] == (pytest.approx(steps * SPEC.control_dt) if success else None)
        assert episode["progress"] == pytest.approx(fake_progress(steps), rel=1e-6)
        # The fake's pose is [scene seed, step in the episode].
        np.testing.assert_array_equal(pose, [[scene.scene_seed, step] for step in range(steps + 1)])
    assert WORKER_MUJOCO in list(nodes(record)), "the workers' mujoco version"


def test_episodes_that_all_diverge_give_nulls_and_no_time_to_success(run, fakes):
    # catches: NaN in the file, a time to success of 0, diverged episodes left out
    fakes.factory = fake_sim.FakeFactory(SPEC, nan_step=1)
    ev.evaluate_run(run, curve=False)
    record = load_result(run, benchmark_files()[0])
    metrics, n = record["metrics"], len(TEST_SCENES)
    assert "eval/time_to_success_s_final" not in metrics
    assert (metrics["eval/diverged_final"], metrics["eval/episodes_final"]) == (n, n)
    assert (metrics["eval/dexjoco_success_final"], metrics["eval/return_final"]) == (0.0, 0.0)
    assert metrics["eval/dexjoco_success_ci_high_final"] == pytest.approx(wilson(0, n)[1])
    for measure in SPEC.progress:
        assert metrics[f"eval/progress/{measure.name}_final"] is None
        assert [episode["progress"][measure.name] for episode in record["episodes"]] == [None] * n
    assert {episode["end_cause"] for episode in record["episodes"]} == {"NAN"}


def test_an_error_in_the_curve_keeps_the_final_score_and_closes_the_pool(run, fakes):
    # catches: files written at the end only, workers left running by an error
    fakes.fail_at_play = 1
    with pytest.raises(RuntimeError, match="the simulator died"):
        ev.evaluate_run(run)
    assert result_files(run) == sorted(benchmark_files())
    assert load_result(run, benchmark_files()[0])["reportable"] is True
    assert all(pool._closed for pool in fakes.pools)


@pytest.mark.parametrize("name", [*benchmark_files(), CURVE_FILES[0]], ids=["json", "poses", "curve"])
def test_an_existing_result_is_refused_at_the_start_and_kept(run, fakes, name):
    # catches: overwriting a reported number, or noticing the file only after the 150 episodes
    (checkpoints_of(run) / name).write_text("an earlier result")
    files_before = files(run)
    with pytest.raises(FileExistsError, match=name):
        ev.evaluate_run(run)
    assert_nothing_happened(fakes, run, files_before)


def test_the_given_worker_interpreter_replaces_the_runs(run, fakes, tmp_path):
    # catches: the run's interpreter used for the pool or for the checkout check
    python = tmp_path / "other-python"
    python.symlink_to(sys.executable)
    ev.main(["--run-dir", str(run), "--no-curve", "--worker-python", str(python)])
    assert [arguments["worker_python"] for arguments in fakes.pool_arguments] == [str(python)]
    assert set(fakes.checkout_calls) == {str(python)}


# --- reportable or not ---------------------------------------------------------------------------------------------


def _set_total_time_steps(run_dir: Path, steps: int) -> None:
    edit_json(run_dir / "config.json", lambda cfg: cfg["hyperparameters"].update(total_time_steps=steps))


def _trained_checkout_with_problems(run_dir, fakes, git):
    edit_provenance(run_dir, lambda trained: trained["env"]["dexjoco_env"].update(problems=[TRAINED_PROBLEM]))
    return TRAINED_PROBLEM


def _evaluated_checkout_with_problems(run_dir, fakes, git):
    fakes.checkout["problems"] = [EVALUATED_PROBLEM]
    return EVALUATED_PROBLEM


def _another_head(run_dir, fakes, git):
    fakes.checkout["head"] = OTHER_HEAD
    return OTHER_HEAD[:7]


def _another_simulator_head(run_dir, fakes, git):
    # The pin moves with it, so the checkout itself has no problem.
    fakes.checkout.update(simulator_head=OTHER_COMMIT, simulator_pinned=OTHER_COMMIT)
    return OTHER_COMMIT[:7]


def _final_checkpoint_of_fewer_steps(run_dir, fakes, git):
    shutil.rmtree(checkpoints_of(run_dir) / FINAL)
    shutil.copytree(checkpoints_of(run_dir) / step_name(32), checkpoints_of(run_dir) / FINAL)
    return "32"


def _planned_for_one_more_iteration(run_dir, fakes, git):
    _set_total_time_steps(run_dir, 64)
    return "64"


def _no_final_checkpoint(run_dir, fakes, git):
    shutil.rmtree(checkpoints_of(run_dir) / FINAL)
    return "final"


def _reppo_changed_now(run_dir, fakes, git):
    git.set_dirty("reppo")
    return "reppo"


def _reppo_sources_changed_since_training(run_dir, fakes, git):
    edit_provenance(run_dir, lambda trained: trained["repos"]["reppo"].update(commit=OTHER_COMMIT))
    git.set_commit(OTHER_COMMIT, changed=True)
    return "reppo"


def _another_gpu(run_dir, fakes, git):
    edit_provenance(run_dir, lambda trained: trained["hardware"].update(gpu="NVIDIA H100"))
    return "gpu"


def _another_jaxlib(run_dir, fakes, git):
    edit_provenance(run_dir, lambda trained: trained["packages"].update(jaxlib="0.4.0"))
    return "jaxlib"


def _another_worker_mujoco(run_dir, fakes, git):
    fakes.worker_mujoco = "9.9.0"
    return "mujoco"


def _diagnostic_training_run(run_dir, fakes, git):
    # DexJoCo has no benchmark budget: that the run reached its own config's says nothing.
    edit_json(run_dir / "config.json", lambda cfg: cfg.update(diagnostic=True))
    return "diagnostic=true"


def _another_precision(run_dir, fakes, git):
    torch.backends.cudnn.allow_tf32 = not torch.backends.cudnn.allow_tf32
    return "precision|tf32"


NOT_REPORTABLE = [
    _trained_checkout_with_problems, _evaluated_checkout_with_problems, _another_head, _another_simulator_head,
    _final_checkpoint_of_fewer_steps, _planned_for_one_more_iteration, _no_final_checkpoint, _reppo_changed_now,
    _reppo_sources_changed_since_training, _another_gpu, _another_jaxlib, _another_worker_mujoco,
    _diagnostic_training_run, _another_precision,
]  # fmt: skip


@pytest.mark.usefixtures("restored_precision")
@pytest.mark.parametrize("setup", NOT_REPORTABLE, ids=lambda setup: setup.__name__.strip("_"))
def test_a_run_that_is_not_reportable_is_refused_before_the_pool_and_any_file(run, fakes, git, setup):
    # catches: a missing condition (the number would be written as benchmark_*), the last step checkpoint of an
    # unfinished run taken for the final one, a check after the episodes
    named = setup(run, fakes, git)
    files_before = files(run)
    with pytest.raises((RuntimeError, ValueError, FileNotFoundError), match=f"(?i){named}"):
        ev.main(["--run-dir", str(run)])
    assert_nothing_happened(fakes, run, files_before)


def test_diagnostic_scores_the_run_into_diagnostic_files_that_say_every_reason(run, fakes, git):
    # catches: a benchmark_* or curve_* file for such a run, only the first reason recorded, one checkout recorded
    # for both, the test scenes played by a step checkpoint because the run is not reported anyway
    named = [_trained_checkout_with_problems(run, fakes, git), _evaluated_checkout_with_problems(run, fakes, git),
             _another_head(run, fakes, git), _planned_for_one_more_iteration(run, fakes, git)]  # fmt: skip
    trained_checkout = json.loads((run / "provenance.json").read_text())["env"]["dexjoco_env"]
    ev.main(["--run-dir", str(run), "--diagnostic"])

    sha = OTHER_HEAD[:12]  # the evaluated code
    curve = [f"diagnostic_curve_{name}_{sha}.json" for name in (*map(step_name, CURVE_STEPS), FINAL)]
    written = result_files(run)
    assert [name for name in written if not name.startswith("diagnostic_")] == []
    assert [name for name in written if name.endswith(".json")] == sorted([f"diagnostic_{FINAL}_{sha}.json", *curve])
    record = load_result(run, f"diagnostic_{FINAL}_{sha}.json")
    reasons = "\n".join(record["not_reportable_because"])
    assert record["reportable"] is False and [name for name in named if name not in reasons] == []
    assert_metrics(record["metrics"], expected_final_metrics())
    recorded = list(nodes(record["provenance"]))
    assert trained_checkout in recorded and fakes.checkout in recorded
    assert [play["scenes"] == TEST_SCENES for play in fakes.plays] == [True, False, False, False]
    assert fakes.wandb.init_calls == []


def test_differences_that_leave_the_task_as_it_is_keep_the_score_reportable(run, fakes):
    # catches: comparing the env steps with total_time_steps itself (15 more are still 3 whole iterations), the whole
    # spec instead of the task's interface, a closed training seed range or one off by one at either end
    _set_total_time_steps(run, RUN_STEPS + 15)
    fakes.factory = fake_sim.FakeFactory(
        replace(SPEC, gamma=0.9, seeds=SeedPolicy(fake_sim.FAKE_EXCLUDED, 3_000_000, 1_000)), success_step=2
    )
    start = fake_sim.FAKE_TRAIN_START
    fakes.test_scenes = (EvalScene(start - 1, 1), EvalScene(start + fake_sim.FAKE_TRAIN_WIDTH, 2))
    (record,) = ev.evaluate_run(run, curve=False)
    assert (record["reportable"], record["not_reportable_because"]) == (True, [])


@pytest.mark.parametrize("diagnostic", [False, True], ids=["reportable", "diagnostic"])
def test_a_test_scene_that_the_run_may_have_trained_on_is_refused(run, fakes, diagnostic):
    # The evaluating pool's own seed range does not contain it: the range of the training run counts.
    # catches: no check, the wrong range, a check that --diagnostic switches off
    seen = fake_sim.FAKE_TRAIN_START
    fakes.test_scenes = (*TEST_SCENES, EvalScene(seen, 1))
    other_seeds = SeedPolicy(fake_sim.FAKE_EXCLUDED, 3_000_000, 1_000)
    fakes.factory = fake_sim.FakeFactory(replace(SPEC, seeds=other_seeds), success_step=2)
    with pytest.raises(ValueError, match=str(seen)):
        ev.evaluate_run(run, diagnostic=diagnostic)
    assert fakes.plays == [] and result_files(run) == []
    assert all(pool._closed for pool in fakes.pools)


class OtherEndRule(Enum):
    EVERY_END_TERMINATES = "every_end_terminates"


# One change per field of the task's interface; each keeps the observation and action sizes, so that the policy could
# run and only the check stops it.
INTERFACE_CHANGES: dict[str, Callable[[Any], Any]] = {
    "task": lambda spec: replace(spec, task="other_task"),
    "hand": lambda spec: replace(spec, hand="other_hand"),
    "horizon": lambda spec: replace(spec, horizon=spec.horizon + 1),
    "control_dt": lambda spec: replace(spec, control_dt=2 * spec.control_dt),
    "end_semantics": lambda spec: replace(spec, end_semantics=OtherEndRule.EVERY_END_TERMINATES),
    "action": lambda spec: replace(spec, action=replace(spec.action, max_translation=1.0)),
    "observation": lambda spec: replace(
        spec, observation=replace(spec.observation, blocks=(ObsBlock("state", OBS_DIM, privileged=True),))
    ),
}


@pytest.mark.parametrize("field", list(INTERFACE_CHANGES))
def test_another_task_interface_is_refused_naming_the_field_also_with_diagnostic(run, fakes, field):
    # catches: comparing names and sizes only, treating it as one more reason that --diagnostic allows
    fakes.edit_spec = INTERFACE_CHANGES[field]
    with pytest.raises(ValueError, match=field):
        ev.evaluate_run(run, diagnostic=True)
    assert len(fakes.pools) == 1 and fakes.pools[0]._closed
    assert fakes.plays == [] and result_files(run) == []


def test_a_dexmachina_run_is_refused_by_its_env_type_also_with_diagnostic(run, fakes):
    # catches: a KeyError deep in the DexJoCo settings, or scoring the policy on another benchmark's scenes
    edit_json(run / "config.json", lambda cfg: cfg["env"].update(type="dexmachina"))
    files_before = files(run)
    with pytest.raises(ValueError, match=r"env\.type"):
        ev.evaluate_run(run, diagnostic=True)
    assert_nothing_happened(fakes, run, files_before)


# --- W&B -----------------------------------------------------------------------------------------------------------


def assert_final_score_is_in_wandb(fakes: EvalFakes) -> None:
    (row,) = [row for row in fakes.wandb.run.logged if "eval/dexjoco_success_final" in row]
    assert_metrics(row, expected_final_metrics())
    assert_metrics(fakes.wandb.run.summary, expected_final_metrics())


def test_wandb_gets_the_final_score_at_once_and_the_curve_in_ascending_steps_after_the_last_episode(run, fakes):
    # catches: a new W&B run, the final score held back until the curve is played, curve points logged between the
    # episodes or without their env steps, final scores that are only logged or only in the summary
    ev.main(["--run-dir", str(run), "--wandb"])
    (init,) = fakes.wandb.init_calls
    assert {key: init.get(key) for key in ("id", "project", "entity", "resume")} == {**WANDB_RUN, "resume": "must"}
    assert fakes.events == ["wandb.init", "play", "log", *["play"] * 3, *["log"] * 3]
    assert_final_score_is_in_wandb(fakes)
    assert "eval/dexjoco_success_final" in fakes.wandb.run.logged[0], "the final score first"
    curve = fakes.wandb.run.logged[1:]
    assert [row["global/env_step"] for row in curve] == [*CURVE_STEPS, RUN_STEPS]
    for row in curve:
        assert_metrics(row, expected_curve_metrics())
    assert fakes.wandb.run.finish_calls == 1


def test_an_error_in_the_curve_leaves_the_final_score_in_wandb(run, fakes):
    # catches: the summary written at the end only, a W&B run left open by an error
    fakes.fail_at_play = 1
    with pytest.raises(RuntimeError, match="the simulator died"):
        ev.main(["--run-dir", str(run), "--wandb"])
    assert_final_score_is_in_wandb(fakes)
    assert len(fakes.wandb.run.logged) == 1 and fakes.wandb.run.finish_calls == 1


def test_wandb_is_refused_for_a_diagnostic_score_or_a_run_without_a_wandb_run(run, fakes):
    # catches: a diagnostic number in the run's W&B history, a new W&B run for a run that trained offline
    files_before = files(run)
    with pytest.raises((SystemExit, ValueError)) as refused:
        ev.main(["--run-dir", str(run), "--wandb", "--diagnostic"])
    assert getattr(refused.value, "code", None) != 0
    assert_nothing_happened(fakes, run, files_before)
    (run / "wandb_run.json").unlink()
    files_before = files(run)
    with pytest.raises(FileNotFoundError, match=r"wandb_run\.json"):
        ev.main(["--run-dir", str(run), "--wandb"])
    assert_nothing_happened(fakes, run, files_before)
