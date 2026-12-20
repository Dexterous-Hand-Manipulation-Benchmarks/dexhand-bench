"""When dexhand-ppo's DexMachina checkpoint evaluation (`dexhand_ppo.eval_dexmachina`) reports a score, without a
simulator.

The reportability rule is a pure function of what the run saved and what this process runs on; it is tested on a
provenance.json written by `write_provenance` and read back, against a live `process_record()`. The script's order
(refuse before Genesis, W&B or any file; read the precision after the env build) is tested on a run dir written by
the functions training uses, with Genesis, the eval env build, the zero-action floor and the policy's episode replaced
by recording fakes. The end-to-end cases on the real env are in test_dexhand_ppo_dexmachina.py.
"""
import copy
import importlib
import json
import re
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fakes import FakeWandb

ev = pytest.importorskip("dexhand_ppo.eval_dexmachina", reason="needs the dexhand-ppo extra")
pytest.importorskip("dexmachina.envs.run_spec", reason="needs dexmachina")
import torch  # noqa: E402
from dexhand_ppo.checkpoint import CHECKPOINT_DIRNAME, save_checkpoint  # noqa: E402
from dexhand_ppo.config import Config  # noqa: E402
from dexhand_ppo.envs import dexmachina as dex  # noqa: E402
from dexhand_ppo.networks import ActorCritic  # noqa: E402
from dexhand_ppo.normalizers import RunningMeanStd, observation_normalizer  # noqa: E402
from dexhand_ppo.provenance import process_record, write_provenance  # noqa: E402
from dexmachina.envs import benchmark_task  # noqa: E402
from dexmachina.envs.add_metric import ADD_PARTS  # noqa: E402
from dexmachina.envs.benchmark_task import RunChoices, benchmark_spec  # noqa: E402
from dexmachina.envs.evaluation import EVAL_SEED, NEVER_NAN, Trajectory, score  # noqa: E402
from dexmachina.envs.run_spec import DexmachinaState, RunSpec, current_dexmachina_state, save_run_spec  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

BENCHMARK_ENV = Path(dex.__file__).parents[1] / "configs" / "env" / "dexmachina.yaml"
HAND, CLIP, RUN_SEED = "allegro_hand", "box-30-230", 0
BUDGET = benchmark_task.BENCHMARK_BUDGET_ENV_STEPS
# Pure-function run: 3 envs x 8 steps, so the budget is no multiple of the batch and the run's last iteration passes
# it; the protocol's end of training is the rounded-up iteration count (spec 2b).
PURE_NUM_ENVS, PURE_NUM_STEPS = 3, 8
PURE_BATCH = PURE_NUM_ENVS * PURE_NUM_STEPS
BUDGET_END = -(-BUDGET // PURE_BATCH) * PURE_BATCH        # 50,000,016 for a budget of 50M
OTHER_COMMIT = "0123456789abcdef0123456789abcdef01234567"   # in no repo
DIFF_SHA256 = "ab" * 32
# Script run: 2 iterations of 2 envs x 8 steps, so final.pt holds 32 env steps (best.pt 16), far below the budget.
RUN_NUM_ENVS, RUN_NUM_STEPS, RUN_TOTAL_STEPS = 2, 8, 32
OBS_DIM, ACTION_DIM, EPISODE_STEPS = 6, 2, 3
PRECISION_FIELDS = ("float32_matmul_precision", "cuda_matmul_allow_tf32", "cudnn_allow_tf32")
SCORED_REPOS = ("dexmachina", "genesis", "dexhand_ppo")
WANDB_RUN = {"id": "abc123", "project": "test", "entity": None}


def _cfg(*overrides):
    return OmegaConf.merge(OmegaConf.structured(Config), OmegaConf.load(BENCHMARK_ENV), *overrides)


def _set_precision(precision: dict) -> None:
    torch.set_float32_matmul_precision(precision["float32_matmul_precision"])
    torch.backends.cuda.matmul.allow_tf32 = precision["cuda_matmul_allow_tf32"]
    torch.backends.cudnn.allow_tf32 = precision["cudnn_allow_tf32"]


def _precision() -> dict:
    return {"float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32}


@pytest.fixture(autouse=True)
def restore_precision():
    """Tests (and fakes) that change torch's global matmul precision get it back, whatever happens."""
    before = _precision()
    yield
    _set_precision(before)


# --- the pure rule: not_reportable_because -------------------------------------------------------------------------

@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """trained: provenance.json as training writes it, read back from disk; now: this process's live record."""
    run_dir = tmp_path_factory.mktemp("pure") / "run"
    resolved = OmegaConf.to_container(_pure_cfg(), resolve=True)
    write_provenance(str(run_dir), resolved, extra={"derived": {"env_steps": BUDGET_END}})
    trained = json.loads((run_dir / "provenance.json").read_text())
    now = process_record(tmp_path_factory.mktemp("now"))
    return trained, now


def _pure_cfg():
    return _cfg({"device": "cpu", "seed": RUN_SEED, "total_steps": BUDGET, "env": {"num_envs": PURE_NUM_ENVS},
                 "ppo": {"num_steps": PURE_NUM_STEPS}})


class Case:
    """The arguments of not_reportable_because for a run that meets every condition; setups break one each."""

    def __init__(self, trained, now):
        self.trained, self.now = copy.deepcopy(trained), copy.deepcopy(now)
        # The scored checkouts clean on both sides, whatever this machine's are (dirt is a case of its own).
        for record in (self.trained, self.now):
            for name in SCORED_REPOS:
                record["repos"][name]["dirty"] = False
        sha = self.now["repos"]["dexmachina"]["commit"]
        self.trained["repos"]["dexmachina"]["commit"] = sha
        self.now["dexmachina_state"] = DexmachinaState(sha, False, None)
        self.now["dexhand_ppo_code_changed"] = False
        self.checkpoint = Path("run") / CHECKPOINT_DIRNAME / "final.pt"
        self.cfg = _pure_cfg()
        self.env_step = BUDGET_END
        self.device = torch.device("cpu")
        self.eval_seed = EVAL_SEED

    @property
    def saved_spec(self):
        return benchmark_spec(RunChoices(hand=HAND, clip=CLIP, seed=RUN_SEED, num_envs=PURE_NUM_ENVS))

    def init_saved_run(self):
        self.saved_run = RunSpec(spec=self.saved_spec, reward_overrides={},
                                 dexmachina_sha=self.now["dexmachina_state"].sha, dexmachina_dirty=False,
                                 dexmachina_diff_sha256=None)
        return self

    def reasons(self):
        return ev.not_reportable_because(
            checkpoint=self.checkpoint, cfg=self.cfg, env_step=self.env_step, saved_run=self.saved_run,
            trained=self.trained, now=self.now, device=self.device, eval_seed=self.eval_seed)


@pytest.fixture
def case(recorded):
    return Case(*recorded).init_saved_run()


def test_the_process_that_wrote_a_runs_provenance_finds_no_reason_although_json_made_taichis_version_a_list(
        recorded, case):
    # spec "Round trip": i, j and l compare JSON round-tripped values of both sides
    # catches: comparing the live record with the one read from disk as they are (tuple (1, 7, 3) != list [1, 7, 3])
    trained, now = recorded
    assert isinstance(now["packages"]["taichi"], tuple) and isinstance(trained["packages"]["taichi"], list), (
        "precondition: the live taichi version is a tuple and JSON stores it as a list")
    assert case.reasons() == [], "a run that meets every condition is reportable"
    assert ev.precision_reasons(case.trained, case.now["torch_precision"]) == [], (
        "the precision this process recorded and the one read back from its provenance.json are equal")


def _non_final_checkpoint(c, mp):
    c.checkpoint = c.checkpoint.with_name("best.pt")
    return r"best\.pt"


def _no_budget_in_the_saved_spec(c, mp):
    # the evaluated commit's task has no budget either, so only rule b can fire
    mp.setattr(benchmark_task, "BENCHMARK_TASK", replace(benchmark_task.BENCHMARK_TASK, budget_env_steps=None))
    c.init_saved_run()
    return r"(?i)budget"


def _stopped_at_the_raw_budget(c, mp):
    # catches: comparing with the budget itself instead of the rounded-up iteration count, or env_step >= budget
    c.env_step = BUDGET
    return "stopped short of the budget"


def _the_runs_own_total_steps_end_before_the_budget(c, mp):
    # a 32-step run that trained all it planned: config, provenance and checkpoint agree on 32
    # catches: comparing with the run's own planned steps (total_steps, derived.env_steps) instead of the budget
    c.cfg = OmegaConf.merge(c.cfg, {"total_steps": RUN_TOTAL_STEPS})
    c.trained["derived"]["env_steps"] = RUN_TOTAL_STEPS
    c.env_step = RUN_TOTAL_STEPS
    return "stopped short of the budget"


def _one_iteration_past_the_budget(c, mp):
    # catches: env_step >= the budget's step count
    c.env_step = BUDGET_END + PURE_BATCH
    return "trained past the budget"


def _another_dexmachina_commit_now(c, mp):
    c.now["dexmachina_state"] = c.now["dexmachina_state"]._replace(sha=OTHER_COMMIT)
    c.now["repos"]["dexmachina"]["commit"] = OTHER_COMMIT
    return r"(?i)dexmachina"


def _dexmachina_dirty_at_training(c, mp):
    c.saved_run = replace(c.saved_run, dexmachina_dirty=True, dexmachina_diff_sha256=DIFF_SHA256)
    c.trained["repos"]["dexmachina"]["dirty"] = True
    return r"(?i)dexmachina"


def _dexmachina_dirty_now(c, mp):
    c.now["dexmachina_state"] = c.now["dexmachina_state"]._replace(dirty=True, diff_sha256=DIFF_SHA256)
    c.now["repos"]["dexmachina"]["dirty"] = True
    return r"(?i)dexmachina"


def _hand_edited_task_in_env_spec(c, mp):
    # same commit, both clean: only a hand edit of env_spec.json gets here
    c.saved_run = replace(c.saved_run, spec=replace(c.saved_run.spec, rand_init_ratio=0.0))
    return r"(?i)spec|task"


def _reward_overrides(c, mp):
    c.saved_run = replace(c.saved_run, reward_overrides={"imi_rew_weight": 0.5})
    return r"(?i)reward"


def _another_eval_seed(c, mp):
    c.eval_seed = EVAL_SEED + 1
    return r"(?i)seed"


def _trained_on_the_gpu_evaluated_on_the_cpu(c, mp):
    c.cfg = OmegaConf.merge(c.cfg, {"device": "cuda"})
    return r"(?i)cuda|device"


def _another_gpu_model(c, mp):
    c.cfg = OmegaConf.merge(c.cfg, {"device": "cuda"})
    c.device = torch.device("cuda:0")
    c.trained["hardware"]["gpu"] = "NVIDIA A100-SXM4-80GB"
    c.now["hardware"]["gpu"] = "NVIDIA H100"
    return r"A100|H100"


def _a_resumed_run(c, mp):
    c.cfg = OmegaConf.merge(c.cfg, {"checkpoint": {"resume": "runs/earlier/checkpoints/step_16.pt"}})
    return r"(?i)resum"


def _another_genesis_commit_now(c, mp):
    c.now["repos"]["genesis"]["commit"] = OTHER_COMMIT
    return r"(?i)genesis"


def _genesis_dirty_at_training(c, mp):
    c.trained["repos"]["genesis"]["dirty"] = True
    return r"(?i)genesis"


def _genesis_dirty_now(c, mp):
    c.now["repos"]["genesis"]["dirty"] = True
    return r"(?i)genesis"


def _another_torch_now(c, mp):
    c.now["packages"]["torch"] = "2.99.0"
    return r"(?i)torch"


def _another_taichi_now(c, mp):
    c.now["packages"]["taichi"] = (1, 7, 4)
    return r"(?i)taichi"


def _dexhand_ppo_dirty_at_training(c, mp):
    c.trained["repos"]["dexhand_ppo"]["dirty"] = True
    return r"(?i)dexhand.ppo"


def _dexhand_ppo_dirty_now(c, mp):
    c.now["repos"]["dexhand_ppo"]["dirty"] = True
    return r"(?i)dexhand.ppo"


def _dexhand_ppo_code_changed_since_training(c, mp):
    c.trained["repos"]["dexhand_ppo"]["commit"] = OTHER_COMMIT
    c.now["dexhand_ppo_code_changed"] = True
    return r"(?i)dexhand.ppo"


def _dexhand_ppo_training_commit_unknown_here(c, mp):
    # spec: git diff exit code other than 0/1 gives None, which is a reason, never "unchanged"
    c.trained["repos"]["dexhand_ppo"]["commit"] = OTHER_COMMIT
    c.now["dexhand_ppo_code_changed"] = None
    return "not in this checkout"


SINGLE_RULES = [
    _non_final_checkpoint,                                                                              # a
    _no_budget_in_the_saved_spec, _stopped_at_the_raw_budget, _the_runs_own_total_steps_end_before_the_budget,
    _one_iteration_past_the_budget,                                                                     # b
    _another_dexmachina_commit_now,                                                                     # c
    _dexmachina_dirty_at_training, _dexmachina_dirty_now,                                               # d
    _hand_edited_task_in_env_spec, _reward_overrides,                                                   # e
    _another_eval_seed,                                                                                 # f
    _trained_on_the_gpu_evaluated_on_the_cpu, _another_gpu_model,                                       # g
    _a_resumed_run,                                                                                     # h
    _another_genesis_commit_now, _genesis_dirty_at_training, _genesis_dirty_now,                        # i
    _another_torch_now, _another_taichi_now,                                                            # j
    _dexhand_ppo_dirty_at_training, _dexhand_ppo_dirty_now, _dexhand_ppo_code_changed_since_training,
    _dexhand_ppo_training_commit_unknown_here,                                                          # k
]


@pytest.mark.parametrize("setup", SINGLE_RULES, ids=lambda setup: setup.__name__.strip("_"))
def test_each_unmet_condition_alone_gives_exactly_one_reason_that_says_which(case, monkeypatch, setup):
    # spec 2a-k
    # catches: a missing condition (no reason), a condition that also trips another one, a reason that names nothing
    pattern = setup(case, monkeypatch)
    reasons = case.reasons()
    assert len(reasons) == 1, f"one unmet condition, one reason: {reasons}"
    assert re.search(pattern, reasons[0]), (
        f"the reason says what is wrong ({pattern!r}): {reasons}")


def _cuda_and_cuda_0_on_the_same_gpu_model(c, mp):
    # catches: comparing device strings ("cuda" != "cuda:0")
    c.cfg = OmegaConf.merge(c.cfg, {"device": "cuda"})
    c.device = torch.device("cuda:0")
    c.trained["hardware"]["gpu"] = c.now["hardware"]["gpu"] = "NVIDIA H100"


def _dexhand_ppo_commit_changed_only_outside_the_package(c, mp):
    # catches: refusing any other dexhand-ppo commit, although docs/tests commits leave the code as it was
    c.trained["repos"]["dexhand_ppo"]["commit"] = OTHER_COMMIT
    c.now["dexhand_ppo_code_changed"] = False


def _another_numpy_version(c, mp):
    # catches: comparing every package instead of torch and taichi
    c.now["packages"]["numpy"] = "9.9.9"


def _another_host(c, mp):
    # catches: comparing the whole hardware record instead of the device and GPU model
    c.now["hardware"]["hostname"] = "another-host"
    c.now["hardware"]["cpu_count"] = c.now["hardware"]["cpu_count"] + 1


@pytest.mark.parametrize("setup", [_cuda_and_cuda_0_on_the_same_gpu_model,
                                   _dexhand_ppo_commit_changed_only_outside_the_package, _another_numpy_version,
                                   _another_host], ids=lambda setup: setup.__name__.strip("_"))
def test_a_difference_the_rule_does_not_cover_gives_no_reason(case, monkeypatch, setup):
    # spec 2g, 2j, 2k
    setup(case, monkeypatch)
    assert case.reasons() == []


def _no_genesis_record(c):
    del c.trained["repos"]["genesis"]


def _no_dexhand_ppo_record(c):
    del c.trained["repos"]["dexhand_ppo"]


def _no_package_versions(c):
    del c.trained["packages"]


def _no_gpu_model_of_a_gpu_run(c):
    c.cfg = OmegaConf.merge(c.cfg, {"device": "cuda"})
    c.device = torch.device("cuda")
    c.now["hardware"]["gpu"] = "NVIDIA H100"
    c.trained["hardware"].pop("gpu", None)


@pytest.mark.parametrize("setup", [_no_genesis_record, _no_dexhand_ppo_record, _no_package_versions,
                                   _no_gpu_model_of_a_gpu_run], ids=lambda setup: setup.__name__.strip("_"))
def test_a_training_record_the_run_predates_is_a_reason_that_it_cannot_be_checked_not_an_error(case, setup):
    # spec 2 "A missing training field needed by i-l -> reason, not an error"
    # catches: a KeyError, or a missing record read as "same as now"
    setup(case)
    reasons = case.reasons()
    assert reasons, "a record the run lacks is a reason"
    assert all("cannot be checked" in reason for reason in reasons), reasons


def test_every_unmet_condition_is_listed_when_all_fail_at_once(case, monkeypatch):
    # spec "all at once -> all listed": one reason per unmet condition, each still saying which
    # catches: returning at the first unmet condition, or merging the reasons of several conditions into one
    setups = [_non_final_checkpoint, _stopped_at_the_raw_budget, _another_dexmachina_commit_now,
              _dexmachina_dirty_now, _reward_overrides, _another_eval_seed, _trained_on_the_gpu_evaluated_on_the_cpu,
              _a_resumed_run, _another_genesis_commit_now, _another_torch_now,
              _dexhand_ppo_code_changed_since_training]
    patterns = [setup(case, monkeypatch) for setup in setups]
    reasons = case.reasons()
    assert len(reasons) == len(setups), reasons
    for pattern in patterns:
        assert any(re.search(pattern, reason) for reason in reasons), (pattern, reasons)


# --- the precision rule: precision_reasons -------------------------------------------------------------------------

def _changed(precision: dict, field: str) -> dict:
    other = dict(precision)
    other[field] = ("high" if precision[field] != "high" else "medium") if isinstance(precision[field], str) \
        else not precision[field]
    return other


@pytest.mark.parametrize("field", PRECISION_FIELDS)
def test_each_matmul_precision_field_that_differs_from_training_is_one_reason(case, field):
    # spec 2l: all three fields are compared
    # catches: comparing only float32_matmul_precision (the TF32 flags change GPU scores too)
    reasons = ev.precision_reasons(case.trained, _changed(case.now["torch_precision"], field))
    assert len(reasons) == 1, reasons


def test_a_run_without_a_recorded_precision_is_a_reason_that_it_cannot_be_checked(case):
    # spec 2: a missing training field is a reason, not an error
    del case.trained["torch_precision"]
    reasons = ev.precision_reasons(case.trained, case.now["torch_precision"])
    assert len(reasons) == 1 and "cannot be checked" in reasons[0], reasons


# --- the script, on a written run dir with fakes for Genesis, the env and the episodes -----------------------------

def _write_run(run_dir: Path) -> None:
    """config.json, provenance.json, env_spec.json, final.pt and best.pt, as train() writes them (training at the
    default matmul precision "highest")."""
    cfg = _cfg({"device": "cpu", "seed": RUN_SEED, "total_steps": RUN_TOTAL_STEPS, "run_dir": str(run_dir),
                "env": {"num_envs": RUN_NUM_ENVS}, "ppo": {"num_steps": RUN_NUM_STEPS, "num_minibatches": 2}})
    resolved = OmegaConf.to_container(cfg, resolve=True)
    checkpoints = run_dir / CHECKPOINT_DIRNAME
    _set_precision({"float32_matmul_precision": "highest", "cuda_matmul_allow_tf32": False,
                    "cudnn_allow_tf32": True})
    save_run_spec(checkpoints, dex.run_spec(cfg), dex.NO_REWARD_OVERRIDES)
    write_provenance(str(run_dir), resolved, extra={"derived": {"env_steps": RUN_TOTAL_STEPS}})
    with torch.random.fork_rng(devices=[]):
        model = ActorCritic(OBS_DIM, ACTION_DIM, cfg.net)
    obs_norm = observation_normalizer(cfg.ppo, OBS_DIM)
    optimizer = torch.optim.Adam(model.parameters())
    for name, iteration in (("final.pt", 2), ("best.pt", 1)):
        save_checkpoint(checkpoints / name, model=model, optimizer=optimizer, obs_norm=obs_norm,
                        value_norm=RunningMeanStd(()), iteration=iteration,
                        global_step=iteration * RUN_NUM_ENVS * RUN_NUM_STEPS, learning_rate=3e-4, num_updates=0,
                        env_state={}, resolved_cfg=resolved)
    (run_dir / "wandb_run.json").write_text(json.dumps(WANDB_RUN) + "\n")


@pytest.fixture(scope="module")
def written_run(tmp_path_factory):
    run_dir = tmp_path_factory.mktemp("written") / "run"
    before = _precision()
    try:
        _write_run(run_dir)
    finally:
        _set_precision(before)
    return run_dir


@pytest.fixture
def run(written_run, tmp_path):
    """A fresh copy of a 32-step run (the budget is 50M, so it is never reportable) per test."""
    return Path(shutil.copytree(written_run, tmp_path / "run"))


@pytest.fixture
def reportable_run(clean_checkouts, monkeypatch, tmp_path):
    """A 32-step run with the benchmark budget patched to 32 for writing and evaluating it: reportable when the
    scored checkouts are clean."""
    monkeypatch.setattr(benchmark_task, "BENCHMARK_TASK",
                        replace(benchmark_task.BENCHMARK_TASK, budget_env_steps=RUN_TOTAL_STEPS))
    run_dir = tmp_path / "reportable"
    _write_run(run_dir)
    return run_dir


class ReachedGenesis(Exception):
    """Raised by the fake Genesis initialisation and env build when a test expects neither."""


def _trajectory(hand, clip, spec_hash, dexmachina_sha):
    steps, envs = EPISODE_STEPS, 1
    return Trajectory(
        hand=hand, clip=clip, spec_hash=spec_hash, dexmachina_sha=dexmachina_sha,
        object_root_pos=np.zeros((steps, envs, 3)), object_root_quat=np.tile([1.0, 0.0, 0.0, 0.0], (steps, envs, 1)),
        object_joint_pos=np.zeros((steps, envs, 1)), left_hand_dof_pos=np.zeros((steps, envs, 2)),
        right_hand_dof_pos=np.zeros((steps, envs, 2)), add=np.full((steps, envs, len(ADD_PARTS)), 0.01),
        dropped=np.zeros((steps, envs), dtype=bool), demo_frame=np.arange(1, steps + 1)[:, None],
        nan_from=np.full(envs, NEVER_NAN))


class EvalFakes:
    """Genesis's initialisation, the eval env build, the zero-action floor, the policy's episode and wandb as
    eval_dexmachina reaches them, replaced; each appends its name to ``events``."""

    def __init__(self, monkeypatch):
        self.events = []
        self.allow_genesis = True
        self.on_env_build = None          # called inside the env build, e.g. to change the matmul precision
        self.wandb = FakeWandb(self.events)
        monkeypatch.setitem(sys.modules, "wandb", self.wandb)
        for target in (dex, ev):
            monkeypatch.setattr(target, "init_genesis", self.init_genesis, raising=False)
        monkeypatch.setattr("genesis.init", self.init_genesis)
        for target in (importlib.import_module("dexmachina.envs.factory"), ev):
            monkeypatch.setattr(target, "make_eval_env", self.make_eval_env, raising=False)
        evaluation = importlib.import_module("dexmachina.envs.evaluation")
        for target in (evaluation, ev):
            monkeypatch.setattr(target, "zero_action_floor", self.zero_action_floor, raising=False)
            monkeypatch.setattr(target, "rollout_episode", self.rollout_episode, raising=False)
            monkeypatch.setattr(target, "checked_dexmachina_state", self.checked_dexmachina_state, raising=False)

    def init_genesis(self, *args, **kwargs):
        if not self.allow_genesis:
            raise ReachedGenesis("Genesis initialised")
        self.events.append("genesis")

    def make_eval_env(self, spec, device):
        if not self.allow_genesis:
            raise ReachedGenesis("eval env built")
        self.events.append("env")
        if self.on_env_build is not None:
            self.on_env_build()
        return SimpleNamespace(obs_dim=OBS_DIM, num_obs=OBS_DIM, action_dim=ACTION_DIM, num_envs=1, device="cpu",
                               max_episode_length=EPISODE_STEPS)

    def zero_action_floor(self, env, hand, clip):
        self.events.append("floor")
        return score(_trajectory(hand, clip, "", ""))

    def rollout_episode(self, env, next_actions, hand, clip, spec_hash, dexmachina_sha):
        self.events.append("rollout")
        actions = next_actions(torch.zeros(1, OBS_DIM))
        assert tuple(actions.shape) == (1, ACTION_DIM)
        return _trajectory(hand, clip, spec_hash, dexmachina_sha)

    def checked_dexmachina_state(self, *args, **kwargs):
        self.events.append("checked_dexmachina_state")
        raise AssertionError("eval_dexmachina called the shared checked_dexmachina_state (spec 8: it must not)")


@pytest.fixture
def fakes(monkeypatch):
    return EvalFakes(monkeypatch)


@pytest.fixture(scope="module")
def sha12():
    return current_dexmachina_state().sha[:12]


def _main(*argv):
    ev.main([str(a) for a in argv])


def _final(run_dir):
    return run_dir / CHECKPOINT_DIRNAME / "final.pt"


def _best(run_dir):
    return run_dir / CHECKPOINT_DIRNAME / "best.pt"


def _files(run_dir):
    return {p.relative_to(run_dir): p.read_bytes() for p in run_dir.rglob("*") if p.is_file()}


def _result_files(run_dir):
    return sorted(p.name for p in run_dir.rglob("*") if p.name.startswith(("benchmark_", "diagnostic_")))


def _edit_json(path, edit):
    data = json.loads(path.read_text())
    edit(data)
    path.write_text(json.dumps(data, indent=1))


def _assert_untouched(fakes, run_dir, files_before):
    assert fakes.events == [], f"nothing of the evaluation ran: {fakes.events}"
    assert fakes.wandb.init_calls == [], "wandb.init never called"
    assert _files(run_dir) == files_before, "nothing written"


@pytest.mark.parametrize("wandb", [False, True], ids=["plain", "wandb"])
def test_an_unreportable_checkpoint_is_refused_before_genesis_wandb_or_any_file_naming_every_reason(
        run, fakes, wandb):
    # spec 1, 3: best.pt of a 32-step run fails rules a and b
    # catches: refusing after the env build or W&B resume, writing provenance diffs or files first, naming only the
    # first reason, or an error that does not say how to score it anyway
    fakes.allow_genesis = False
    files_before = _files(run)
    with pytest.raises(RuntimeError) as error:
        _main("--checkpoint", _best(run), *(["--wandb"] if wandb else []))
    message = str(error.value)
    assert "best.pt" in message and "stopped short of the budget" in message, message
    assert "--diagnostic" in message and "--wandb" in message, "says: rerun with --diagnostic and without --wandb"
    _assert_untouched(fakes, run, files_before)


def test_diagnostic_together_with_wandb_is_refused_by_main_before_genesis(run, fakes):
    # spec 4
    # catches: a diagnostic number reaching the run's W&B run, or the combination noticed only after the evaluation
    fakes.allow_genesis = False
    files_before = _files(run)
    with pytest.raises(ValueError, match="--wandb"):
        _main("--checkpoint", _final(run), "--diagnostic", "--wandb")
    _assert_untouched(fakes, run, files_before)


def test_diagnostic_together_with_a_wandb_run_is_refused_by_evaluate(run, fakes):
    # spec 4 and Interface: evaluate refuses it too, for callers other than main
    fakes.allow_genesis = False
    files_before = _files(run)
    with pytest.raises(ValueError):
        ev.evaluate(_final(run), torch.device("cpu"), eval_seed=EVAL_SEED, diagnostic=True, wandb_run=dict(WANDB_RUN))
    _assert_untouched(fakes, run, files_before)


def test_the_flag_that_let_a_dirty_dexmachina_through_is_gone(run, fakes):
    # spec 8
    fakes.allow_genesis = False
    with pytest.raises(SystemExit):
        _main("--checkpoint", _final(run), "--allow-dirty-dexmachina")
    assert fakes.events == []


@pytest.mark.parametrize("missing", ["config.json", "provenance.json", f"{CHECKPOINT_DIRNAME}/env_spec.json"])
def test_a_missing_run_file_is_an_error_also_with_diagnostic_before_genesis(run, fakes, missing):
    # spec 2 "Hard errors stay errors (not reasons)", spec 1 (read before Genesis)
    # catches: a missing provenance.json scored as a diagnostic, or read only after the env build
    fakes.allow_genesis = False
    (run / missing).unlink()
    files_before = _files(run)
    with pytest.raises(Exception) as error:  # noqa: PT011 - the spec fixes no type; the message must name the file
        _main("--checkpoint", _final(run), "--diagnostic")
    assert Path(missing).name in str(error.value), str(error.value)
    _assert_untouched(fakes, run, files_before)


def test_a_checkpoint_whose_config_differs_from_config_json_only_in_gae_lambda_is_an_error_also_with_diagnostic(
        run, fakes):
    # spec 2 "checkpoint from another run -- the FULL checkpoint config vs the run's config.json"
    # catches: comparing only hand, clip, seed and num_envs
    fakes.allow_genesis = False
    _edit_json(run / "config.json", lambda cfg: cfg["ppo"].update(gae_lambda=cfg["ppo"]["gae_lambda"] / 2))
    files_before = _files(run)
    with pytest.raises(ValueError, match=r"ppo\.gae_lambda"):
        _main("--checkpoint", _final(run), "--diagnostic")
    _assert_untouched(fakes, run, files_before)


def test_with_diagnostic_an_unreportable_checkpoint_is_scored_into_diagnostic_files_only_and_never_reaches_wandb(
        run, fakes, sha12, capsys):
    # spec 4, 5, 6, 8, 9 and "Writer"; the run has a W&B record, which a diagnostic evaluation must leave alone
    # catches: benchmark_* names for an unreportable score, a W&B resume because wandb_run.json exists, no reasons
    # in the record, the shared dirty check still called, the NOT reportable line missing or after the metrics
    _main("--checkpoint", _best(run), "--diagnostic")
    result_name = ev.DIAGNOSTIC_FILENAME.format(checkpoint="best", sha=sha12)
    trajectory_name = ev.DIAGNOSTIC_TRAJECTORY_FILENAME.format(checkpoint="best", sha=sha12)
    assert (result_name, trajectory_name) == (f"diagnostic_best_{sha12}.json",
                                              f"diagnostic_trajectory_best_{sha12}.npz")
    assert _result_files(run) == sorted([result_name, trajectory_name])
    record = json.loads((run / CHECKPOINT_DIRNAME / result_name).read_text())
    assert record["reportable"] is False
    reasons = record["not_reportable_because"]
    assert any("best.pt" in r for r in reasons) and any("stopped short of the budget" in r for r in reasons), reasons
    assert (record["metrics"]["benchmark/checkpoint_step"], record["metrics"]["benchmark/env_step"]) == (1, 16)
    assert record["evaluation"]["device"] == "cpu"
    assert set(record["evaluation"]["torch_precision"]) == set(PRECISION_FIELDS)
    assert "hardware" in record["evaluation"]
    assert fakes.wandb.init_calls == []
    assert "checked_dexmachina_state" not in fakes.events
    lines = capsys.readouterr().out.splitlines()
    info = [i for i, line in enumerate(lines) if line.startswith("[INFO] NOT reportable: ")]
    metric = [i for i, line in enumerate(lines) if line.startswith("benchmark/auc_add")]
    assert info and metric and info[0] < metric[0], lines


def test_the_recorded_precision_is_the_one_after_the_eval_env_build_and_a_change_from_training_is_one_more_reason(
        written_run, fakes, sha12, tmp_path):
    # spec 2l, 6 (replaces dexhand-ppo's write_result precision test): the run trained at "highest"; the env build
    # sets "high"
    # catches: reading the precision before the env build (the record says "highest", no reason), or not comparing it
    records = {}
    for label, on_env_build in (("unchanged", None),
                                ("high", lambda: torch.set_float32_matmul_precision("high"))):
        run_dir = Path(shutil.copytree(written_run, tmp_path / label))
        torch.set_float32_matmul_precision("highest")
        fakes.on_env_build = on_env_build
        _main("--checkpoint", _final(run_dir), "--diagnostic")
        result, = (run_dir / CHECKPOINT_DIRNAME).glob(f"diagnostic_final_{sha12}.json")
        records[label] = json.loads(result.read_text())
    assert records["unchanged"]["evaluation"]["torch_precision"]["float32_matmul_precision"] == "highest"
    assert records["high"]["evaluation"]["torch_precision"]["float32_matmul_precision"] == "high"
    unchanged, high = records["unchanged"]["not_reportable_because"], records["high"]["not_reportable_because"]
    assert len(high) == len(unchanged) + 1 and all(reason in high for reason in unchanged), (unchanged, high)


@pytest.mark.parametrize("existing, refused", [("benchmark", False), ("diagnostic", True)])
def test_an_existing_result_blocks_only_the_pair_being_written(run, fakes, sha12, existing, refused):
    # spec 5 "Exists already applies to the pair being written"
    # catches: checking today's benchmark_* name for a diagnostic evaluation, or overwriting a diagnostic result
    existing_file = run / CHECKPOINT_DIRNAME / f"{existing}_best_{sha12}.json"
    existing_file.write_text("{}\n")
    if refused:
        with pytest.raises(FileExistsError):
            _main("--checkpoint", _best(run), "--diagnostic")
        assert _result_files(run) == [existing_file.name]
    else:
        _main("--checkpoint", _best(run), "--diagnostic")
        assert _result_files(run) == sorted([existing_file.name, f"diagnostic_best_{sha12}.json",
                                             f"diagnostic_trajectory_best_{sha12}.npz"])
    assert existing_file.read_text() == "{}\n"


def test_a_dexhand_ppo_training_commit_unknown_to_this_checkout_is_the_not_in_this_checkout_reason(run, fakes, sha12):
    # spec 2k with the real git diff: exit code 128 is None, a reason, never "unchanged"
    # catches: treating any non-zero exit code as "changed" or a failed git diff as "unchanged"
    _edit_json(run / "provenance.json", lambda p: p["repos"]["dexhand_ppo"].update(commit=OTHER_COMMIT))
    _main("--checkpoint", _final(run), "--diagnostic")
    record = json.loads((run / CHECKPOINT_DIRNAME / f"diagnostic_final_{sha12}.json").read_text())
    assert any("not in this checkout" in reason for reason in record["not_reportable_because"]), (
        record["not_reportable_because"])


def test_a_reportable_checkpoint_resumes_the_wandb_run_after_the_checks_and_env_build_and_before_the_episode(
        reportable_run, fakes, sha12):
    # spec 5, 6, 7
    # catches: resuming W&B before the env build (so before rule l), after the episode, a new W&B run, no
    # benchmark/reportable in the summary, metrics only in the file
    _main("--checkpoint", _final(reportable_run), "--wandb")
    assert _result_files(reportable_run) == sorted([f"benchmark_final_{sha12}.json",
                                                    f"benchmark_trajectory_final_{sha12}.npz"])
    record = json.loads((reportable_run / CHECKPOINT_DIRNAME / f"benchmark_final_{sha12}.json").read_text())
    assert record["reportable"] is True and record["not_reportable_because"] == []
    events = fakes.events
    assert events.count("wandb.init") == 1 and events.index("env") < events.index("wandb.init") \
        < events.index("rollout"), events
    call = fakes.wandb.init_calls[0]
    assert (call.get("id"), call.get("project"), call.get("resume")) == ("abc123", "test", "must")
    logged = {}
    for data in fakes.wandb.run.logged:
        logged.update(data)
    for key, value in record["metrics"].items():
        assert logged[key] == pytest.approx(value), key
    assert fakes.wandb.run.summary == {**record["provenance"], "benchmark/reportable": True}
    assert fakes.wandb.run.finish_calls == 1


def test_diagnostic_on_a_reportable_checkpoint_writes_the_benchmark_files(reportable_run, fakes, sha12, capsys):
    # spec 4: --diagnostic scores a reportable checkpoint as reportable, like eval_dexjoco
    _main("--checkpoint", _final(reportable_run), "--diagnostic")
    assert _result_files(reportable_run) == sorted([f"benchmark_final_{sha12}.json",
                                                    f"benchmark_trajectory_final_{sha12}.npz"])
    record = json.loads((reportable_run / CHECKPOINT_DIRNAME / f"benchmark_final_{sha12}.json").read_text())
    assert record["reportable"] is True and record["not_reportable_because"] == []
    assert "NOT reportable" not in capsys.readouterr().out


def test_a_precision_changed_by_the_eval_env_build_is_refused_after_the_build_and_before_wandb_episode_or_file(
        reportable_run, fakes):
    # spec 2l, 3, 7: rules a-k pass, so only the precision read after the env build stops it
    # catches: checking the precision before the env build, after the W&B resume or the episode, or not at all
    fakes.on_env_build = lambda: torch.set_float32_matmul_precision("high")
    files_before = _files(reportable_run)
    with pytest.raises(RuntimeError, match="--diagnostic"):
        _main("--checkpoint", _final(reportable_run), "--wandb")
    assert "env" in fakes.events, "rules a-k passed, so the env was built before the precision was read"
    assert "wandb.init" not in fakes.events and "rollout" not in fakes.events, fakes.events
    assert _files(reportable_run) == files_before
