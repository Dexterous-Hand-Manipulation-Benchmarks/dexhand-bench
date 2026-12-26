"""dexhand-ppo's DexJoCo checkpoint evaluation (`dexhand_ppo.eval_dexjoco`) on dexjoco_env's fake simulation.

One short training run on the fake simulation provides a real run dir (config.json, provenance.json, final.pt,
best.pt); each test evaluates a copy of it with real worker processes (no MuJoCo). The fake's observation carries
the scene seed, and its outcomes (success step, divergence) are fixed by the factory, independent of the actions.
"""
import importlib
import json
import math
import random
import shutil
import sys
from dataclasses import fields, replace
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

dexjoco = pytest.importorskip("dexhand_ppo.envs.dexjoco", reason="needs the dexhand-ppo extra")
fake_sim = pytest.importorskip("dexjoco_env.fake_sim", reason="needs the dexjoco_env package")
from dexhand_ppo import train as train_module  # noqa: E402
from dexhand_ppo.config import register_configs  # noqa: E402
from dexhand_ppo.networks import ActorCritic, deterministic_policy  # noqa: E402
from dexhand_ppo.normalizers import observation_normalizer  # noqa: E402
from dexjoco_env import evaluation as dexjoco_evaluation  # noqa: E402
from dexjoco_env.eval_protocol import EvalScene  # noqa: E402
from dexjoco_env.pool import DexJocoVecEnv  # noqa: E402
from dexjoco_env.pose_file import load_poses  # noqa: E402
from dexjoco_env.spec import ObsBlock, SeedPolicy  # noqa: E402
from hydra import compose, initialize_config_module  # noqa: E402
from hydra.core.global_hydra import GlobalHydra  # noqa: E402
from omegaconf import OmegaConf, open_dict  # noqa: E402

register_configs()

SPEC = fake_sim.fake_spec()
OBS_DIM = SPEC.observation.dim
ACTION_DIM = SPEC.action.dim
RUN_SEED = 7
TRAIN_NUM_ENVS = 2
# Differs from the training num_envs and from the number of test scenes, so each default is told apart.
NUM_EVAL_ENVS = 3
TOTAL_STEPS = 48            # 3 iterations of 2 envs x 8 steps: final.pt holds iteration 3, best.pt iteration 1
TRAINING_SUCCESS_STEP = 3
EVAL_SUCCESS_STEP = 2
SUCCESS_SPREAD = 4          # an episode succeeds at step 2 + scene seed % 5; 6 is past the horizon of 5
HEAD = "0123456789abcdef0123456789abcdef01234567"
OTHER_HEAD = "76543210fedcba9876543210fedcba9876543210"
SIMULATOR_HEAD = "aaaabbbbccccddddeeeeffff0000111122223333"
OTHER_SIMULATOR_HEAD = "3333222211110000ffffeeeeddddccccbbbbaaaa"
CHECKOUT = {"head": HEAD, "simulator_head": SIMULATOR_HEAD, "simulator_pinned": SIMULATOR_HEAD, "uncommitted": [],
            "simulator_has_exactly_our_patches": True, "problems": []}
TRAINED_PROBLEM = "uncommitted change:  M trained_only.py"
EVALUATED_PROBLEM = "uncommitted change:  M evaluated_only.py"
# Test scenes (upstream's are 10,000,000+), not in seed order, so a sorted or reordered evaluation shows. Ends:
# horizon at 5, success at 2, success at 4, success at 3.
TEST_SCENES = (EvalScene(10_000_004, 11), EvalScene(10_000_000, 12), EvalScene(10_000_002, 13),
               EvalScene(10_000_001, 14))
TEST_STEPS = (5, 2, 4, 3)
TEST_SUCCESS = (False, True, True, True)
VALIDATION_SEED_START = 20_000_000
TRAIN_STOP = fake_sim.FAKE_TRAIN_START + fake_sim.FAKE_TRAIN_WIDTH
Z_95 = 1.959964


def _cfg(*overrides, run_dir):
    GlobalHydra.instance().clear()
    with initialize_config_module(config_module="dexhand_ppo.configs", version_base="1.3"):
        cfg = compose(config_name="config", overrides=["env=dexjoco", f"env.dexjoco.worker_python={sys.executable}",
                                                       "device=cpu", *overrides])
    with open_dict(cfg):
        cfg.run_dir = str(run_dir)
    return cfg


def _validation_scenes(task, count):
    return tuple(EvalScene(VALIDATION_SEED_START + i, i) for i in range(count))


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory):
    """A run dir written by train() on the fake simulation (as in test_dexhand_ppo_dexjoco.py)."""
    run_dir = tmp_path_factory.mktemp("trained") / "run"

    def fake_pool(dexjoco_cfg, num_envs, run_seed, device, record_poses=False):
        factory = fake_sim.FakeFactory(SPEC, success_step=TRAINING_SUCCESS_STEP, success_step_spread=SUCCESS_SPREAD)
        return DexJocoVecEnv(factory, sys.executable, num_envs, run_seed, str(device), record_poses=record_poses)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dexjoco, "build_pool", fake_pool)
        mp.setattr(dexjoco, "dexjoco_checkout", lambda worker_python: dict(CHECKOUT))
        mp.setattr("dexjoco_env.eval_protocol.validation_scenes", _validation_scenes)
        cfg = _cfg(f"seed={RUN_SEED}", f"env.num_envs={TRAIN_NUM_ENVS}", "ppo.num_steps=8",
                   f"total_steps={TOTAL_STEPS}", "ppo.num_minibatches=2", "eval.interval_steps=16",
                   f"env.dexjoco.num_eval_envs={NUM_EVAL_ENVS}", "env.dexjoco.num_eval_scenes=2", run_dir=run_dir)
        train_module.train(cfg)
    return run_dir


@pytest.fixture
def copy_run(trained_run, tmp_path):
    """A fresh copy of the trained run per call, so each evaluation starts without result files."""
    count = [0]

    def copy() -> Path:
        count[0] += 1
        return Path(shutil.copytree(trained_run, tmp_path / f"run{count[0]}"))

    return copy


@pytest.fixture
def run(copy_run):
    return copy_run()


class EvalFakes:
    """The pool, checkout, scenes and the episode loop as eval_dexjoco looks them up, faked and recorded."""

    def __init__(self, monkeypatch):
        self.factory = fake_sim.FakeFactory(SPEC, success_step=EVAL_SUCCESS_STEP, success_step_spread=SUCCESS_SPREAD)
        self.checkout = dict(CHECKOUT)
        self.scenes = TEST_SCENES
        self.pools = []               # (pool, worker_python of its config, num_envs, run_seed, device)
        self.checkout_calls = []      # worker_python arguments
        self.evaluate_calls = []      # dicts: scenes, seen scene seeds, policy
        self.edit_spec = None         # applied to the built pool's spec, for specs the worker cannot carry
        self.build_error = None       # raised instead of building the pool
        self.evaluate_error = None    # raised by the episode loop
        monkeypatch.setattr(dexjoco, "build_pool", self.build_pool)
        monkeypatch.setattr(dexjoco, "dexjoco_checkout", self.dexjoco_checkout)
        # save_poses reads the commits itself; CI has no simulator checkout
        monkeypatch.setattr("dexjoco_env.pose_file.checkout_state", lambda: SimpleNamespace(**self.checkout))
        monkeypatch.setattr("dexjoco_env.eval_protocol.eval_scenes", lambda task: self.scenes)
        monkeypatch.setattr("dexjoco_env.eval_protocol.validation_scenes", _validation_scenes)
        # both loops, so that an evaluation through either one is seen
        for name in ("evaluate", "evaluate_with_poses"):
            monkeypatch.setattr(dexjoco_evaluation, name, self.spied(getattr(dexjoco_evaluation, name)))

    def build_pool(self, dexjoco_cfg, num_envs, run_seed, device, record_poses=False):
        if self.build_error is not None:
            raise self.build_error
        pool = DexJocoVecEnv(self.factory, sys.executable, num_envs, run_seed, str(device), record_poses=record_poses)
        self.pools.append((pool, dexjoco_cfg.worker_python, num_envs, run_seed, device))
        if self.edit_spec is not None:
            pool.spec = self.edit_spec(pool.spec)
        return pool

    def dexjoco_checkout(self, worker_python):
        self.checkout_calls.append(worker_python)
        return dict(self.checkout)

    def spied(self, real_evaluate):
        def evaluate(pool, policy, scenes):
            if self.evaluate_error is not None:
                raise self.evaluate_error
            call = {"scenes": tuple(scenes), "seen": set(), "policy": policy}
            self.evaluate_calls.append(call)

            def spy(obs, rows):
                call["seen"].update(int(seed) for seed in obs[:, fake_sim.SCENE_SEED_ENTRY].tolist())
                return policy(obs, rows)

            return real_evaluate(pool, spy, scenes)

        return evaluate


@pytest.fixture
def fakes(monkeypatch):
    return EvalFakes(monkeypatch)


def _module():
    # imported here, not skipped: a missing module must fail every test
    return importlib.import_module("dexhand_ppo.eval_dexjoco")


def _main(*argv):
    _module().main([str(a) for a in argv])


def _final(run):
    return run / "checkpoints" / "final.pt"


def _best(run):
    return run / "checkpoints" / "best.pt"


def _reject_constant(name):
    raise ValueError(f"result file is not strict JSON: it contains {name}")


def _load_strict(path):
    return json.loads(path.read_text(), parse_constant=_reject_constant)


def _result_files(run):
    return sorted(p.name for p in run.rglob("*") if p.name.startswith(("benchmark_", "diagnostic_")))


def _poses_name(result_name):
    """benchmark_final_<sha>.json -> benchmark_poses_final_<sha>.npz"""
    kind, rest = result_name.removesuffix(".json").split("_", 1)
    return f"{kind}_poses_{rest}.npz"


def _the_result(run, name):
    """The record of the run's only evaluation, whose poses file shows every state of the record's episodes."""
    assert _result_files(run) == sorted([name, _poses_name(name)])
    record = _load_strict(run / "checkpoints" / name)
    saved = load_poses(run / "checkpoints" / _poses_name(name))
    assert (saved.task, saved.hand) == (SPEC.task, SPEC.hand)
    evaluated = record["provenance"]["evaluated_dexjoco_env"]
    assert (saved.dexjoco_env_head, saved.simulator_head) == (evaluated["head"], evaluated["simulator_head"])
    assert list(saved.scene_seeds) == [episode["scene"]["scene_seed"] for episode in record["episodes"]]
    # the fake's pose is [scene seed, episode step]: the reset pose, then one row per finite step
    assert [poses.tolist() for poses in saved.poses] == [
        [[episode["scene"]["scene_seed"], step] for step in range(episode["steps"] + 1)]
        for episode in record["episodes"]]
    return record


def _files(run):
    return {p.relative_to(run): p.read_bytes() for p in run.rglob("*") if p.is_file()}


def _edit_json(path, edit):
    data = json.loads(path.read_text())
    edit(data)
    path.write_text(json.dumps(data, indent=1))


def _edit_checkpoint(path, edit):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    edit(ckpt)
    torch.save(ckpt, path)


def _wilson(successes, n):
    rate = successes / n
    scale = 1.0 + Z_95 ** 2 / n
    centre = (rate + Z_95 ** 2 / (2 * n)) / scale
    half = Z_95 * math.sqrt(rate * (1.0 - rate) / n + Z_95 ** 2 / (4 * n ** 2)) / scale
    return centre - half, centre + half


def _fake_progress(steps):
    """The fake's progress after `steps` steps; every measure is monotone in the step, so the episode's aggregate
    (MIN of the distance, MAX of the rest) is its value at the last step."""
    return {fake_sim.WRIST_FOOD_DISTANCE: fake_sim.FAKE_START_DISTANCE - steps,
            fake_sim.FOOD_RISE: fake_sim.FAKE_RISE_PER_STEP * steps,
            fake_sim.HAND_FOOD_CONTACT: float(steps >= fake_sim.HAND_FOOD_CONTACT_STEP),
            fake_sim.FOOD_IN_BUCKET: float(steps >= fake_sim.FOOD_IN_BUCKET_STEP),
            fake_sim.BUCKET_LIFT: fake_sim.FAKE_LIFT_PER_STEP * steps}


def _leaves(tree, path=""):
    """(dotted path, value) of every node of a JSON tree, so a record can be searched without fixing its layout."""
    yield path, tree
    if isinstance(tree, dict):
        for key, value in tree.items():
            yield from _leaves(value, f"{path}.{key}" if path else key)
    elif isinstance(tree, list):
        for value in tree:
            yield from _leaves(value, path)


def _has(tree, key_part, value):
    """Some node whose last key contains `key_part` holds `value` (bools are not numbers here)."""
    for path, node in _leaves(tree):
        last = path.rsplit(".", 1)[-1]
        if key_part in last and type(node) is type(value) and node == value:
            return True
    return False


def _assert_refused_before_any_episode(fakes, run, files_before, *, writes_nothing=True):
    """Nothing played and every pool closed; the checks before the pool (spec 2a-f) also write nothing at all, the
    later ones only no result file."""
    assert fakes.evaluate_calls == []
    assert all(pool.total_env_steps == 0 and pool._closed for pool, *_ in fakes.pools)
    if writes_nothing:
        assert _files(run) == files_before
    else:
        assert _result_files(run) == []


# --- scenes and policy ---------------------------------------------------------------------------------------------

def test_every_test_scene_is_played_once_in_order_and_the_policy_never_sees_a_validation_scene(run, fakes):
    # catches: playing the validation scenes, a subset, sorted scenes, or a scene twice
    _main("--checkpoint", _final(run))
    assert len(fakes.evaluate_calls) == 1
    call = fakes.evaluate_calls[0]
    assert call["scenes"] == TEST_SCENES
    assert call["seen"] == {scene.scene_seed for scene in TEST_SCENES}
    record = _the_result(run, f"benchmark_final_{HEAD[:12]}.json")
    assert [(e["scene"]["scene_seed"], e["scene"]["policy_seed"]) for e in record["episodes"]] == [
        (s.scene_seed, s.policy_seed) for s in TEST_SCENES]


def test_the_policy_is_the_checkpoints_deterministic_policy_with_its_frozen_observation_normaliser(run, fakes):
    # catches: a fresh (unloaded) normaliser, a missing clip, a sampled action, untrained weights, and a normaliser
    # updated during the evaluation (the captured policy is applied after the evaluation has run)
    clip_mean = torch.tensor([500_000.0, 2.0, 0.1, -0.2], dtype=torch.float64)
    clip_var = torch.tensor([1e10, 2.0, 0.25, 4.0], dtype=torch.float64)

    def edit(ckpt):
        ckpt["obs_norm"] = {"mean": clip_mean, "var": clip_var, "count": torch.tensor(100.0, dtype=torch.float64)}
        # the action head is initialised with gain 0.01; larger outputs make every wrong variant clearly different
        ckpt["model"]["mu_head.weight"] = ckpt["model"]["mu_head.weight"] * 100.0

    _edit_checkpoint(_final(run), edit)
    _main("--checkpoint", _final(run))
    captured = fakes.evaluate_calls[0]["policy"]

    ckpt = torch.load(_final(run), map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(ckpt["config"])
    model = ActorCritic(OBS_DIM, ACTION_DIM, cfg.net)
    model.load_state_dict(ckpt["model"])
    model.eval()
    obs_norm = observation_normalizer(cfg.ppo, OBS_DIM)
    obs_norm.load_state_dict(ckpt["obs_norm"])
    obs_clip = cfg.ppo.obs_clip
    assert obs_clip > 0 and float(obs_norm.count) > 0
    # rows 2 and 3 normalise beyond the clip
    obs = torch.tensor([[600_000.0, 1.0, 0.3, 0.0], [10_000_000.0, 4.0, 5.0, -3.0], [0.0, 0.0, -9.0, 30.0]])
    expected = deterministic_policy(model, obs_norm, obs_clip)(obs)
    with torch.no_grad():
        unclipped = model.act_mean(obs_norm.normalize(obs))
        unnormalised = model.act_mean(obs.clamp(-obs_clip, obs_clip))
    assert not torch.allclose(expected, unclipped) and not torch.allclose(expected, unnormalised)

    actions = captured(obs, [TEST_SCENES[0]] * len(obs))
    torch.testing.assert_close(actions, expected)
    torch.testing.assert_close(captured(obs, [TEST_SCENES[1]] * len(obs)), expected)  # deterministic


def test_an_evaluation_leaves_the_global_random_streams_alone(run, fakes):
    # catches: seeding the global streams, or drawing from them (e.g. the network's random initialisation before the
    # checkpoint's weights are loaded)
    before = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    _main("--checkpoint", _final(run))
    after = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    assert before[0] == after[0]
    assert all(np.array_equal(a, b) for a, b in zip(before[1][1:3], after[1][1:3]))
    assert torch.equal(before[2], after[2])


# --- the result file -----------------------------------------------------------------------------------------------

def test_a_reportable_result_holds_the_final_metrics_and_every_episode_in_scene_order(run, fakes):
    # catches: unrenamed in-training keys, metrics of other scenes, missing per-episode records, a non-strict file,
    # the head's full or 7-character form in the name
    record = _module().evaluate(_final(run), torch.device("cpu"), num_envs=NUM_EVAL_ENVS,
                                worker_python=sys.executable)
    on_disk = _the_result(run, f"benchmark_final_{HEAD[:12]}.json")
    assert json.loads(json.dumps(record)) == on_disk
    assert on_disk["reportable"] is True and on_disk["not_reportable_because"] == []

    ckpt = torch.load(_final(run), map_location="cpu", weights_only=False)
    assert (ckpt["iteration"], ckpt["global_step"]) == (3, TOTAL_STEPS)
    n, successes = len(TEST_SCENES), sum(TEST_SUCCESS)
    ci_low, ci_high = _wilson(successes, n)
    success_steps = [s for s, ok in zip(TEST_STEPS, TEST_SUCCESS) if ok]
    progress = [_fake_progress(s) for s in TEST_STEPS]
    expected = {
        "eval/dexjoco_success_final": successes / n,
        "eval/dexjoco_success_ci_low_final": ci_low,
        "eval/dexjoco_success_ci_high_final": ci_high,
        "eval/return_final": successes / n,                    # the success reward is 1 on the success step
        "eval/ep_length_final": sum(TEST_STEPS) / n,
        "eval/diverged_final": 0.0,
        "eval/episodes_final": float(n),
        "eval/time_to_success_s_final": SPEC.control_dt * sum(success_steps) / len(success_steps),
        **{f"eval/progress/{name}_final": sum(p[name] for p in progress) / n for name in progress[0]},
        "eval/checkpoint_iteration_final": ckpt["iteration"],
        "eval/env_step_final": ckpt["global_step"],
    }
    metrics = on_disk["metrics"]
    assert set(metrics) == set(expected)
    for key, value in expected.items():
        assert metrics[key] == pytest.approx(value, rel=1e-6), key

    episodes = on_disk["episodes"]
    assert len(episodes) == n
    episode_fields = {field.name for field in fields(dexjoco_evaluation.EpisodeResult)}
    assert all(set(episode) == episode_fields for episode in episodes), "the poses are in their own file only"
    for episode, scene, steps, success in zip(episodes, TEST_SCENES, TEST_STEPS, TEST_SUCCESS):
        assert episode["scene"] == {"scene_seed": scene.scene_seed, "policy_seed": scene.policy_seed}
        assert (episode["success"], episode["steps"]) == (success, steps)
        assert episode["end_cause"] == ("SUCCESS" if success else "HORIZON")
        assert episode["episode_return"] == (1.0 if success else 0.0)
        if success:
            assert episode["time_to_success_s"] == pytest.approx(steps * SPEC.control_dt)
        else:
            assert episode["time_to_success_s"] is None
        assert episode["progress"] == pytest.approx(_fake_progress(steps), rel=1e-6)


def test_the_result_records_the_runs_provenance_and_the_evaluation_setup(run, fakes):
    # catches: missing provenance (method, run, task, checkouts, specs, worker interpreter and its mujoco) or an
    # evaluation block without the device, threads, matmul precision and the process record
    import mujoco

    _main("--checkpoint", _final(run))
    record = _the_result(run, f"benchmark_final_{HEAD[:12]}.json")
    provenance, evaluation = record["provenance"], record["evaluation"]
    trained = json.loads((run / "provenance.json").read_text())
    assert provenance["method"] == "dexhand-ppo"
    assert any(isinstance(v, str) and v.endswith("checkpoints/final.pt") for _, v in _leaves(provenance))
    for key_part, value in (("seed", RUN_SEED), ("preset_name", "default"), ("task", SPEC.task),
                            ("hand", SPEC.hand), ("env_steps", TOTAL_STEPS), ("num_envs", TRAIN_NUM_ENVS),
                            ("num_envs", NUM_EVAL_ENVS), ("scene", len(TEST_SCENES)),
                            ("worker_python", sys.executable), ("mujoco", mujoco.__version__)):
        assert _has(provenance, key_part, value), (key_part, value)
    nodes = [node for _, node in _leaves(provenance)]
    assert trained["env"]["dexjoco_env"] in nodes          # the trained checkout, as recorded
    assert sum(node == CHECKOUT for node in nodes) >= 2       # trained and evaluated checkout (equal here)
    assert trained["env"]["spec"] in nodes

    assert _has(evaluation, "device", "cpu")
    assert _has(evaluation, "thread", torch.get_num_threads())
    assert _has(evaluation, "precision", torch.get_float32_matmul_precision())
    keys = {path.rsplit(".", 1)[-1] for path, _ in _leaves(evaluation)}
    assert {"repos", "packages", "hardware"} <= keys


def test_zero_successes_give_no_time_to_success_a_wilson_interval_above_zero_and_null_progress(run, fakes):
    # every episode diverges on its first step: no success and no progress sample (NaN for every episode)
    # catches: NaN written into the file, a zero-width interval at 0 successes, a time to success of 0
    fakes.factory = fake_sim.FakeFactory(SPEC, nan_step=1)
    _main("--checkpoint", _final(run))
    record = _the_result(run, f"benchmark_final_{HEAD[:12]}.json")
    metrics, n = record["metrics"], len(TEST_SCENES)
    assert "eval/time_to_success_s_final" not in metrics
    assert metrics["eval/dexjoco_success_final"] == 0.0
    ci_low, ci_high = _wilson(0, n)
    assert metrics["eval/dexjoco_success_ci_low_final"] == pytest.approx(ci_low, abs=1e-12)
    assert metrics["eval/dexjoco_success_ci_high_final"] == pytest.approx(ci_high)
    assert ci_high > 0.2
    assert (metrics["eval/diverged_final"], metrics["eval/episodes_final"], metrics["eval/return_final"]) == (
        float(n), float(n), 0.0)
    for measure in SPEC.progress:
        assert metrics[f"eval/progress/{measure.name}_final"] is None
    for episode in record["episodes"]:
        assert episode["end_cause"] == "NAN" and episode["success"] is False
        assert episode["time_to_success_s"] is None
        assert all(value is None for value in episode["progress"].values())


def test_a_task_that_differs_only_in_gamma_and_seeds_is_evaluated_and_both_specs_are_recorded(run, fakes):
    # catches: refusing allowed differences, or recording only one of the two specs
    other_seeds = SeedPolicy(fake_sim.FAKE_EXCLUDED, 3_000_000, 1_000)
    fakes.factory = fake_sim.FakeFactory(replace(SPEC, gamma=0.9, seeds=other_seeds),
                                         success_step=EVAL_SUCCESS_STEP, success_step_spread=SUCCESS_SPREAD)
    _main("--checkpoint", _final(run))
    record = _the_result(run, f"benchmark_final_{HEAD[:12]}.json")
    specs = [node for _, node in _leaves(record["provenance"]) if isinstance(node, dict) and "end_semantics" in node]
    assert sorted(spec["gamma"] for spec in specs) == [0.9, SPEC.gamma]


# --- options and defaults ------------------------------------------------------------------------------------------

def test_without_options_the_device_comes_from_config_json_and_the_pool_size_from_num_eval_envs(run, fakes):
    # catches: a hard-coded cuda device, the training num_envs or one env per scene as the pool size, another run
    # seed, a pool reused from elsewhere
    _main("--checkpoint", _final(run))
    assert len(fakes.pools) == 1
    pool, worker_python, num_envs, run_seed, device = fakes.pools[0]
    assert str(device) == "cpu"
    assert (num_envs, run_seed, worker_python) == (NUM_EVAL_ENVS, RUN_SEED, sys.executable)
    assert fakes.checkout_calls == [sys.executable]
    assert pool._closed
    _the_result(run, f"benchmark_final_{HEAD[:12]}.json")


def test_worker_python_reaches_the_pool_the_checkout_check_and_the_record(run, fakes, tmp_path):
    # catches: the checkpoint's worker_python used for the pool or the checkout while another is given
    wrapper = tmp_path / "other-python"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    wrapper.chmod(0o755)
    _main("--checkpoint", _final(run), "--worker-python", wrapper)
    assert [worker_python for _, worker_python, *_ in fakes.pools] == [str(wrapper)]
    assert fakes.checkout_calls == [str(wrapper)]
    record = _the_result(run, f"benchmark_final_{HEAD[:12]}.json")
    assert _has(record["provenance"], "worker_python", str(wrapper))


def test_num_envs_changes_only_the_pool_size(copy_run, fakes):
    # a pool size other than num_eval_envs is a diagnostic number; the episodes are the same on the fake simulation
    # catches: --num-envs ignored, or changing which scenes are played
    reference_run, other_run = copy_run(), copy_run()
    _main("--checkpoint", _final(reference_run))
    _main("--checkpoint", _final(other_run), "--num-envs", 2, "--diagnostic")
    assert [num_envs for _, _, num_envs, *_ in fakes.pools] == [NUM_EVAL_ENVS, 2]
    reference = _the_result(reference_run, f"benchmark_final_{HEAD[:12]}.json")
    other = _the_result(other_run, f"diagnostic_final_{HEAD[:12]}.json")
    assert other["reportable"] is False and len(other["not_reportable_because"]) == 1
    assert other["episodes"] == reference["episodes"]


# --- diagnostic ----------------------------------------------------------------------------------------------------

def test_diagnostic_on_best_pt_runs_and_writes_an_unreportable_diagnostic_file(run, fakes):
    # best.pt fails two conditions: not the final checkpoint, and its global_step (16) is not the planned 48
    # catches: scoring final.pt instead, a benchmark_* name, or reportable true
    _main("--checkpoint", _best(run), "--diagnostic")
    record = _the_result(run, f"diagnostic_best_{HEAD[:12]}.json")
    assert record["reportable"] is False and len(record["not_reportable_because"]) == 2
    ckpt = torch.load(_best(run), map_location="cpu", weights_only=False)
    assert (ckpt["iteration"], ckpt["global_step"]) == (1, 16)
    assert record["metrics"]["eval/checkpoint_iteration_final"] == 1
    assert record["metrics"]["eval/env_step_final"] == 16


def test_diagnostic_on_a_run_that_meets_every_condition_still_writes_the_reportable_benchmark_file(run, fakes):
    # catches: --diagnostic alone marking a number unreportable
    _main("--checkpoint", _final(run), "--diagnostic")
    record = _the_result(run, f"benchmark_final_{HEAD[:12]}.json")
    assert record["reportable"] is True and record["not_reportable_because"] == []


def _trained_problems(run):
    def edit(provenance):
        provenance["env"]["dexjoco_env"]["uncommitted"] = [" M trained_only.py"]
        provenance["env"]["dexjoco_env"]["problems"] = [TRAINED_PROBLEM]
    _edit_json(run / "provenance.json", edit)


def test_diagnostic_lists_every_failed_condition_and_names_the_file_after_the_evaluated_head(run, fakes):
    # trained problems, evaluated problems and another head: three reasons
    # catches: stopping at the first failed condition, or naming the file after the trained head
    _trained_problems(run)
    fakes.checkout = {**CHECKOUT, "head": OTHER_HEAD, "uncommitted": [" M evaluated_only.py"],
                      "problems": [EVALUATED_PROBLEM]}
    _main("--checkpoint", _final(run), "--diagnostic")
    record = _the_result(run, f"diagnostic_final_{OTHER_HEAD[:12]}.json")
    assert record["reportable"] is False and len(record["not_reportable_because"]) == 3
    reasons = "\n".join(record["not_reportable_because"])
    assert TRAINED_PROBLEM in reasons and EVALUATED_PROBLEM in reasons
    nodes = [node for _, node in _leaves(record["provenance"])]
    assert fakes.checkout in nodes                                          # the evaluated checkout
    assert json.loads((run / "provenance.json").read_text())["env"]["dexjoco_env"] in nodes


def test_without_diagnostic_the_refusal_lists_every_failed_condition_and_names_diagnostic(run, fakes):
    # catches: an error that names only the first failed condition
    _trained_problems(run)
    fakes.checkout = {**CHECKOUT, "uncommitted": [" M evaluated_only.py"], "problems": [EVALUATED_PROBLEM]}
    files_before = _files(run)
    with pytest.raises(RuntimeError, match="--diagnostic") as error:
        _main("--checkpoint", _final(run))
    assert TRAINED_PROBLEM in str(error.value) and EVALUATED_PROBLEM in str(error.value)
    _assert_refused_before_any_episode(fakes, run, files_before)


# --- refusals ------------------------------------------------------------------------------------------------------

def _non_final_checkpoint(run, fakes):
    return _best(run), []


def _problems_in_the_trained_checkout(run, fakes):
    _trained_problems(run)
    return _final(run), []


def _problems_in_the_evaluated_checkout(run, fakes):
    fakes.checkout = {**CHECKOUT, "uncommitted": [" M evaluated_only.py"], "problems": [EVALUATED_PROBLEM]}
    return _final(run), []


def _another_evaluated_head(run, fakes):
    fakes.checkout = {**CHECKOUT, "head": OTHER_HEAD}
    return _final(run), []


def _another_evaluated_simulator_head(run, fakes):
    # pinned moves with it, so the evaluated checkout itself has no problems
    fakes.checkout = {**CHECKOUT, "simulator_head": OTHER_SIMULATOR_HEAD, "simulator_pinned": OTHER_SIMULATOR_HEAD}
    return _final(run), []


def _another_pool_size(run, fakes):
    return _final(run), ["--num-envs", NUM_EVAL_ENVS - 1]


def _another_device(run, fakes):
    # a run trained on the GPU, scored on the CPU
    _edit_json(run / "config.json", lambda cfg: cfg.update(device="cuda"))
    for checkpoint in (_final(run), _best(run)):
        _edit_checkpoint(checkpoint, lambda ckpt: ckpt["config"].update(device="cuda"))
    return _final(run), ["--device", "cpu"]


def _less_than_the_planned_steps(run, fakes):
    _edit_json(run / "provenance.json", lambda p: p["derived"].update(env_steps=2 * TOTAL_STEPS))
    return _final(run), []


@pytest.mark.parametrize("setup", [
    _non_final_checkpoint, _problems_in_the_trained_checkout, _problems_in_the_evaluated_checkout,
    _another_evaluated_head, _another_evaluated_simulator_head, _another_pool_size, _another_device,
    _less_than_the_planned_steps,
], ids=lambda setup: setup.__name__.strip("_"))
def test_an_unreportable_score_is_refused_without_diagnostic_before_any_episode(run, fakes, setup):
    # catches: a missing reportability condition (the number would be written as benchmark_*)
    checkpoint, args = setup(run, fakes)
    files_before = _files(run)
    with pytest.raises(RuntimeError, match="--diagnostic"):
        _main("--checkpoint", checkpoint, *args)
    _assert_refused_before_any_episode(fakes, run, files_before)


def test_a_checkpoint_of_a_dexmachina_run_is_refused_with_a_pointer_to_eval_dexmachina(run, fakes):
    # catches: evaluating any run kind on DexJoCo test scenes
    _edit_json(run / "config.json", lambda cfg: cfg["env"].update(kind="dexmachina"))
    _edit_checkpoint(_final(run), lambda ckpt: ckpt["config"]["env"].update(kind="dexmachina"))
    files_before = _files(run)
    with pytest.raises(ValueError, match="eval_dexmachina"):
        _main("--checkpoint", _final(run))
    _assert_refused_before_any_episode(fakes, run, files_before)


def test_a_checkpoint_whose_config_differs_from_the_runs_only_in_gae_lambda_is_refused(run, fakes):
    # catches: comparing only some sections (env, seed) of the two configs
    trained_lambda = json.loads((run / "config.json").read_text())["ppo"]["gae_lambda"]
    _edit_json(run / "config.json", lambda cfg: cfg["ppo"].update(gae_lambda=trained_lambda / 2))
    files_before = _files(run)
    with pytest.raises(ValueError, match=r"ppo\.gae_lambda"):
        _main("--checkpoint", _final(run))
    _assert_refused_before_any_episode(fakes, run, files_before)


def _w_and_b_run(run, monkeypatch):
    """A run that trained with W&B; wandb.init is replaced so that no test reaches W&B."""
    import wandb

    (run / "wandb_run.json").write_text(json.dumps({"id": "abc123", "project": "test", "entity": None}) + "\n")
    calls = []

    def init(*args, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("fake W&B outage")

    monkeypatch.setattr(wandb, "init", init)
    return calls


def test_wandb_together_with_diagnostic_is_refused(run, fakes, monkeypatch):
    # catches: a diagnostic number reaching the run's W&B summary
    init_calls = _w_and_b_run(run, monkeypatch)
    files_before = _files(run)
    with pytest.raises(ValueError):
        _main("--checkpoint", _final(run), "--wandb", "--diagnostic")
    assert init_calls == []
    _assert_refused_before_any_episode(fakes, run, files_before)


def test_wandb_for_a_run_trained_without_wandb_is_refused(run, fakes):
    # catches: --wandb ignored or a new W&B run started for an evaluation
    files_before = _files(run)
    with pytest.raises(FileNotFoundError, match="trained without W&B"):
        _main("--checkpoint", _final(run), "--wandb")
    _assert_refused_before_any_episode(fakes, run, files_before)


def test_a_wandb_failure_stops_the_evaluation_before_any_pool_or_file(run, fakes, monkeypatch):
    # catches: resuming the W&B run only after the evaluation, when the scores are already written
    init_calls = _w_and_b_run(run, monkeypatch)
    files_before = _files(run)
    main = _module().main  # outside the raises block: a missing module is not the expected failure
    with pytest.raises(Exception) as error:
        main(["--checkpoint", str(_final(run)), "--wandb"])
    chain, cause = [], error.value
    while cause is not None:
        chain.append(str(cause))
        cause = cause.__cause__ or cause.__context__
    assert any("fake W&B outage" in message for message in chain)
    assert len(init_calls) == 1
    assert fakes.pools == []
    _assert_refused_before_any_episode(fakes, run, files_before)


@pytest.mark.parametrize("existing_name, args", [
    (f"benchmark_final_{HEAD[:12]}.json", ["final.pt"]),
    (f"benchmark_poses_final_{HEAD[:12]}.npz", ["final.pt"]),
    (f"diagnostic_poses_best_{HEAD[:12]}.npz", ["best.pt", "--diagnostic"]),
], ids=["result", "poses", "diagnostic_poses"])
def test_an_existing_result_or_poses_file_is_not_overwritten(run, fakes, existing_name, args):
    # catches: silently replacing a reported number, or noticing the poses file only after the episodes were played
    existing = run / "checkpoints" / existing_name
    existing.write_text("{}\n")
    files_before = _files(run)
    checkpoint, *options = args
    with pytest.raises(FileExistsError, match=existing_name):
        _main("--checkpoint", run / "checkpoints" / checkpoint, *options)
    _assert_refused_before_any_episode(fakes, run, files_before)
    assert existing.read_text() == "{}\n"


def test_the_pool_records_poses_only_when_asked(monkeypatch):
    # the real build_pool, which every other test replaces, on the fake simulation
    # catches: record_poses accepted but not passed on (the evaluation would fail after its last episode), or always on
    monkeypatch.setattr("dexjoco_env.simulation.UpstreamFactory", lambda task, hand: fake_sim.FakeFactory(SPEC))
    dexjoco_cfg = _cfg(run_dir="unused").env.dexjoco
    with dexjoco.build_pool(dexjoco_cfg, 1, RUN_SEED, torch.device("cpu"), record_poses=True) as pool:
        obs, _ = pool.reset()
        assert [pose.tolist() for pose in pool.poses] == [[obs[0, fake_sim.SCENE_SEED_ENTRY].item(), 0.0]]
    with dexjoco.build_pool(dexjoco_cfg, 1, RUN_SEED, torch.device("cpu")) as pool:
        pool.reset()
        with pytest.raises(RuntimeError, match="record_poses"):
            _ = pool.poses


@pytest.mark.parametrize("diagnostic", [False, True], ids=["reportable", "diagnostic"])
def test_a_test_scene_inside_the_trained_training_seed_range_is_refused(run, fakes, diagnostic):
    # the evaluating pool's spec has another training range, which does not contain the scene: the range that
    # counts is the one the run trained on (provenance.json)
    # catches: no check, the pool's range instead of the trained one, or the check skipped with --diagnostic
    inside = fake_sim.FAKE_TRAIN_START
    fakes.scenes = (EvalScene(10_000_000, 1), EvalScene(inside, 2))
    fakes.factory = fake_sim.FakeFactory(replace(SPEC, seeds=SeedPolicy(fake_sim.FAKE_EXCLUDED, 3_000_000, 1_000)),
                                         success_step=EVAL_SUCCESS_STEP)
    files_before = _files(run)
    with pytest.raises(ValueError, match=f"test scene {inside} lies in the training seed range of the run"):
        _main("--checkpoint", _final(run), *(["--diagnostic"] if diagnostic else []))
    _assert_refused_before_any_episode(fakes, run, files_before, writes_nothing=False)


def test_test_scenes_just_outside_the_half_open_training_range_are_evaluated(run, fakes):
    # catches: a closed range [train_start, train_start + train_width] or an off-by-one at either end
    fakes.scenes = (EvalScene(fake_sim.FAKE_TRAIN_START - 1, 1), EvalScene(TRAIN_STOP, 2))
    _main("--checkpoint", _final(run))
    record = _the_result(run, f"benchmark_final_{HEAD[:12]}.json")
    assert [e["scene"]["scene_seed"] for e in record["episodes"]] == [fake_sim.FAKE_TRAIN_START - 1, TRAIN_STOP]


def test_a_task_with_another_horizon_is_refused_also_with_diagnostic(run, fakes):
    # the horizon reaches the worker here (not only the pool's spec)
    # catches: the task check skipped with --diagnostic, or the pool's workers left running after the refusal
    fakes.factory = fake_sim.FakeFactory(replace(SPEC, horizon=SPEC.horizon + 1), success_step=EVAL_SUCCESS_STEP)
    files_before = _files(run)
    with pytest.raises(ValueError, match="horizon"):
        _main("--checkpoint", _final(run), "--diagnostic")
    assert len(fakes.pools) == 1
    _assert_refused_before_any_episode(fakes, run, files_before, writes_nothing=False)


class OtherEndRule(Enum):
    EVERY_END_TERMINATES = "every_end_terminates"


# One change per field of the task interface (spec 5); each leaves the observation and action dims as they are, so
# the policy could run and only the check stops it.
INTERFACE_CHANGES = {
    "task": lambda spec: replace(spec, task="other_task"),
    "hand": lambda spec: replace(spec, hand="other_hand"),
    "horizon": lambda spec: replace(spec, horizon=spec.horizon + 1),
    "control_dt": lambda spec: replace(spec, control_dt=2 * spec.control_dt),
    "end_semantics": lambda spec: replace(spec, end_semantics=OtherEndRule.EVERY_END_TERMINATES),
    "action": lambda spec: replace(spec, action=replace(spec.action, max_translation=2 * spec.action.max_translation)),
    "observation": lambda spec: replace(spec, observation=replace(
        spec.observation, blocks=(ObsBlock("state", OBS_DIM, privileged=True),))),
}


@pytest.mark.parametrize("field", list(INTERFACE_CHANGES))
def test_a_change_in_any_task_interface_field_is_refused_naming_the_field(run, fakes, field):
    # catches: comparing a subset of the interface (e.g. only names and dims), or a refusal that does not say what
    # differs
    fakes.edit_spec = INTERFACE_CHANGES[field]
    with pytest.raises(ValueError, match=field):
        _main("--checkpoint", _final(run))
    assert len(fakes.pools) == 1
    _assert_refused_before_any_episode(fakes, run, files_before=None, writes_nothing=False)


# --- W&B -----------------------------------------------------------------------------------------------------------

class FakeWandbRun:
    def __init__(self):
        self.logged = []
        self.summary = {}
        self.finish_calls = 0

    def log(self, data, *args, **kwargs):
        self.logged.append(dict(data))

    def finish(self, *args, **kwargs):
        self.finish_calls += 1


def _resumable_w_and_b_run(run, monkeypatch):
    """A run that trained with W&B, and a wandb.init that resumes it as a fake run (no test reaches W&B)."""
    import wandb

    (run / "wandb_run.json").write_text(json.dumps({"id": "abc123", "project": "test", "entity": None}) + "\n")
    calls, fake_run = [], FakeWandbRun()

    def init(*args, **kwargs):
        calls.append(kwargs)
        return fake_run

    monkeypatch.setattr(wandb, "init", init)
    return calls, fake_run


def _as_json_tree(value):
    return json.loads(value) if isinstance(value, str) else json.loads(json.dumps(value, default=str))


def test_with_wandb_the_metrics_are_logged_and_the_metrics_and_provenance_written_into_the_resumed_runs_summary(
        run, fakes, monkeypatch):
    # catches: a new W&B run instead of resuming, metrics only logged or only in the summary, no provenance, an
    # unfinished run
    calls, fake_run = _resumable_w_and_b_run(run, monkeypatch)
    _main("--checkpoint", _final(run), "--wandb")
    record = _the_result(run, f"benchmark_final_{HEAD[:12]}.json")
    assert len(calls) == 1
    assert (calls[0].get("id"), calls[0].get("project"), calls[0].get("resume")) == ("abc123", "test", "must")
    logged = {}
    for data in fake_run.logged:
        logged.update(data)
    for key, value in record["metrics"].items():
        assert logged[key] == pytest.approx(value), key
        assert fake_run.summary[key] == pytest.approx(value), key
    assert _as_json_tree(fake_run.summary["eval/provenance_final"]) == record["provenance"]
    assert fake_run.finish_calls == 1


@pytest.mark.parametrize("failure", ["pool", "episodes"])
def test_a_failure_after_the_wandb_resume_still_finishes_the_run_and_writes_no_result(run, fakes, monkeypatch, failure):
    # catches: finish() only on success, which leaves the resumed W&B run open (and crashed) after an error
    calls, fake_run = _resumable_w_and_b_run(run, monkeypatch)
    error = RuntimeError("fake failure after the resume")
    if failure == "pool":
        fakes.build_error = error
    else:
        fakes.evaluate_error = error
    main = _module().main
    with pytest.raises(RuntimeError, match="fake failure after the resume"):
        main(["--checkpoint", str(_final(run)), "--wandb"])
    assert len(calls) == 1 and fake_run.finish_calls == 1
    assert _result_files(run) == []
    assert all(pool._closed for pool, *_ in fakes.pools)


def _failing_mujoco_probe(tmp_path):
    """An interpreter that fails when asked for mujoco and is the real one for everything else."""
    wrapper = tmp_path / "python-failing-probe"
    wrapper.write_text(f'#!/bin/sh\ncase "$*" in *mujoco*) echo "probe crashed" >&2; exit 3;; esac\n'
                       f'exec "{sys.executable}" "$@"\n')
    wrapper.chmod(0o755)
    return wrapper


def _refuse_non_final(run, fakes, tmp_path):
    return _best(run), [], RuntimeError


def _refuse_existing_result(run, fakes, tmp_path):
    (run / "checkpoints" / f"benchmark_final_{HEAD[:12]}.json").write_text("{}\n")
    return _final(run), [], FileExistsError


def _refuse_existing_poses(run, fakes, tmp_path):
    (run / "checkpoints" / f"benchmark_poses_final_{HEAD[:12]}.npz").write_text("{}\n")
    return _final(run), [], FileExistsError


def _refuse_scene_in_training_range(run, fakes, tmp_path):
    fakes.scenes = (EvalScene(fake_sim.FAKE_TRAIN_START, 1),)
    return _final(run), [], ValueError


def _refuse_failing_mujoco_probe(run, fakes, tmp_path):
    return _final(run), ["--worker-python", _failing_mujoco_probe(tmp_path)], Exception


@pytest.mark.parametrize("setup", [_refuse_non_final, _refuse_existing_result, _refuse_existing_poses,
                                   _refuse_scene_in_training_range, _refuse_failing_mujoco_probe],
                         ids=lambda setup: setup.__name__.strip("_"))
def test_a_refused_evaluation_never_resumes_the_wandb_run(run, fakes, monkeypatch, tmp_path, setup):
    # catches: resuming W&B as soon as --wandb is read, before the checks that need no pool
    calls, fake_run = _resumable_w_and_b_run(run, monkeypatch)
    checkpoint, args, error = setup(run, fakes, tmp_path)
    main = _module().main
    with pytest.raises(error):
        main(["--checkpoint", str(checkpoint), "--wandb", *map(str, args)])
    assert calls == [] and fake_run.finish_calls == 0
    assert fakes.pools == []


# --- the workers' mujoco -------------------------------------------------------------------------------------------

def test_a_worker_interpreter_that_fails_the_mujoco_probe_stops_before_any_pool(run, fakes, tmp_path):
    # catches: a failing interpreter recorded as "no mujoco" (null), or noticed only once the pool is built
    wrapper = _failing_mujoco_probe(tmp_path)
    main = _module().main
    with pytest.raises(Exception) as error:
        main(["--checkpoint", str(_final(run)), "--worker-python", str(wrapper)])
    assert str(wrapper) in str(error.value) or "probe crashed" in str(error.value)
    assert fakes.pools == [] and fakes.evaluate_calls == []
    assert _result_files(run) == []


def test_a_worker_interpreter_without_mujoco_is_recorded_as_null(run, fakes, tmp_path):
    # the real interpreter without site-packages: it runs, but has no mujoco (this process has one)
    # catches: this process's mujoco version recorded instead of the workers', or a missing mujoco treated as an error
    wrapper = tmp_path / "python-without-mujoco"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" -S "$@"\n')
    wrapper.chmod(0o755)
    _main("--checkpoint", _final(run), "--worker-python", wrapper)
    result_file, = (run / "checkpoints").glob("*_final_*.json")
    provenance = _load_strict(result_file)["provenance"]
    assert _has(provenance, "mujoco", None)
    assert not any("mujoco" in path.rsplit(".", 1)[-1] and isinstance(node, str) for path, node in _leaves(provenance))


# --- devices -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("device, trained_device, expected_reasons", [
    (torch.device("cuda"), "cuda:0", 0),
    (torch.device("cuda:0"), "cuda", 0),
    (torch.device("cpu"), "cpu", 0),
    (torch.device("cpu"), "cuda", 1),
    (torch.device("cuda"), "cpu", 1),
])
def test_cuda_and_cuda_0_are_the_same_device_and_another_device_is_one_reason(device, trained_device,
                                                                            expected_reasons):
    # catches: comparing device strings, which would make a run trained on "cuda" unreportable on "cuda:0"
    reasons = _module().not_reportable_because(
        checkpoint=Path("run") / "checkpoints" / "final.pt", env_step=TOTAL_STEPS, planned_env_steps=TOTAL_STEPS,
        num_envs=NUM_EVAL_ENVS, num_eval_envs=NUM_EVAL_ENVS, device=device, trained_device=trained_device,
        trained=dict(CHECKOUT), evaluated=dict(CHECKOUT))
    assert len(reasons) == expected_reasons, reasons
