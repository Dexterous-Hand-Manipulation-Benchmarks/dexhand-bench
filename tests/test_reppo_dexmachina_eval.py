"""What a REPPO DexMachina run records about itself (`src.jaxrl.provenance`) and how its checkpoints are scored with the
shared evaluation (`src.jaxrl.eval_dexmachina`).

The checkpoints are real: the trainer runs a few iterations on a pure-JAX fake env and its states are saved the way
`reppo.py` saves them. Genesis, the eval env and the episodes are recording fakes; the episode's ADD is a function of
the policy's action, so a score belongs to exactly one checkpoint. One sim test scores a run on the real eval env
against the trainer's own policy path.
"""

import dataclasses
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from fakes import FakeWandb, FakeWandbRun

# Skip only where the reppo extra is not installed; any other import error (e.g. a broken jaxlib) must fail loudly.
reppo = pytest.importorskip("src.jaxrl.reppo", reason="needs the reppo extra", exc_type=ModuleNotFoundError)
import dexmachina.envs.evaluation as shared_evaluation  # noqa: E402  (after the skip: needs the reppo extra)
import dexmachina.envs.run_spec as run_spec_module  # noqa: E402
import genesis  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import orbax.checkpoint as ocp  # noqa: E402  # pyright: ignore[reportMissingImports]
import src.env_utils.dexmachina_env as reppo_env  # noqa: E402  # pyright: ignore[reportMissingImports]
import src.jaxrl.eval_dexmachina as ev  # noqa: E402  # pyright: ignore[reportMissingImports]
import src.jaxrl.provenance as provenance  # noqa: E402  # pyright: ignore[reportMissingImports]
import torch  # noqa: E402
from dexmachina.envs import benchmark_task  # noqa: E402
from dexmachina.envs.add_metric import ADD_PARTS  # noqa: E402
from dexmachina.envs.benchmark_task import RunChoices, benchmark_spec  # noqa: E402
from dexmachina.envs.evaluation import EVAL_SEED, NEVER_NAN, Trajectory, load_trajectory, score  # noqa: E402
from dexmachina.envs.factory import make_eval_env, task_hash  # noqa: E402
from dexmachina.envs.run_spec import (  # noqa: E402
    DexmachinaState,
    current_dexmachina_state,
    load_run_spec,
    save_run_spec,
)
from flax import struct  # noqa: E402
from gymnax.environments import spaces  # noqa: E402  # pyright: ignore[reportMissingImports]
from src.env_utils import jax_wrappers  # noqa: E402  # pyright: ignore[reportMissingImports]

HAND, CLIP = "allegro_hand", "box-30-230"
RUN_SEED = 3  # not EVAL_SEED, so that using the run's seed for the evaluation shows
NUM_ENVS, NUM_STEPS, EPISODE_LENGTH = 2, 4, 3
STEPS_PER_ITERATION = NUM_ENVS * NUM_STEPS
FINAL_STEPS = 4 * STEPS_PER_ITERATION
# No multiple of an iteration: 30 env steps take 4 whole iterations, 32 env steps.
BUDGET = 30
OBS_DIM, ACTION_DIM = 4, 3
REAL_OBS_DIM, REAL_ACTION_DIM = 510, 44  # allegro box on the benchmark task
FINAL = f"checkpoint_seed_{RUN_SEED}_final"
CURVE_STEPS = (8, 16, 24)  # in this order; sorted as names, step_16 comes before step_8
WANDB_RUN = {"id": "abc123", "project": "test", "entity": "team"}
OTHER_COMMIT = "0123456789abcdef0123456789abcdef01234567"
CPU = "cpu"
REPPO_CONFIG = Path(reppo.__file__).resolve().parents[2] / "config"
RESULT_PREFIXES = ("benchmark_", "curve_", "diagnostic_", "midrun_")


def step_name(steps: int) -> str:
    return f"checkpoint_seed_{RUN_SEED}_step_{steps}"


# --- a real, tiny training run on a pure-JAX env -------------------------------------------------------------------


@struct.dataclass
class FakeState:
    t: jax.Array
    truncated: jax.Array
    info: dict


class FakeTrainEnv:
    """Batched like the DexMachina wrapper. Every observation dimension has its own mean and variance (dimension 3 has
    none, where only the 0.01 under the root keeps the scale finite), and the critic sees other values than the actor,
    so the critic's statistics are not the actor's."""

    num_envs = NUM_ENVS
    max_episode_steps = EPISODE_LENGTH
    extra_log_keys = ()

    def __init__(self, obs_dim: int = OBS_DIM, action_dim: int = ACTION_DIM) -> None:
        self.obs_dim, self.action_dim = obs_dim, action_dim
        self.offset = jnp.resize(jnp.array([0.0, 2.0, -3.0, 0.5]), (obs_dim,))
        self.scale = jnp.resize(jnp.array([1.0, 0.5, 2.0, 0.0]), (obs_dim,))

    def observation_space(self, params=None):
        box = spaces.Box(-jnp.inf, jnp.inf, (self.obs_dim,))
        return box, box

    def action_space(self, params=None):
        return spaces.Box(-1.0, 1.0, (self.action_dim,))

    def _observations(self, t):
        phase = t[:, None] + 0.5 * jnp.arange(self.num_envs)[:, None]
        obs = self.offset + self.scale * phase
        return obs, 7.0 - 3.0 * obs

    def _state(self, t):
        truncated = jnp.zeros(self.num_envs)
        return FakeState(t=t, truncated=truncated, info={"steps": t, "truncation": truncated})

    def reset(self, key, params=None):
        t = jnp.zeros(self.num_envs)
        return *self._observations(t), self._state(t)

    def step(self, key, state, action, params=None):
        t = state.t + 1
        done = t >= EPISODE_LENGTH
        t = jnp.asarray(jnp.where(done, 0.0, t))
        reward = 1.0 - jnp.square(action[:, 0] - 0.3)
        return *self._observations(t), self._state(t), reward, done, {}


def reppo_config(**overrides: Any):
    values: dict[str, Any] = dict(
        lr=3e-2, gamma=0.99, total_time_steps=FINAL_STEPS, num_steps=NUM_STEPS, lmbda=0.95, lmbda_min=0.5,
        num_mini_batches=2, num_envs=NUM_ENVS, num_epochs=2, max_grad_norm=0.5, normalize_env=True, polyak=1.0,
        exploration_noise_min=1.0, exploration_noise_max=1.0, exploration_base_envs=0, ent_start=0.01,
        ent_target_mult=0.5, kl_start=0.01, num_eval=4, max_episode_steps=EPISODE_LENGTH,
        critic_hidden_dim=24, actor_hidden_dim=16, num_actor_layers=3, num_bins=11, vmin=0, vmax=50, hl_gauss=True,
    )  # fmt: skip
    return reppo.ReppoConfig(**{**values, **overrides})


def _saturate_two_actions(state):
    """Action 0 beyond +0.999 and action 1 beyond -0.999 for every observation, so that a missing clip shows; the last
    one (the only one the fake episodes score) stays as trained."""

    def shift(path, leaf):
        name = jax.tree_util.keystr(path)
        if "output_layer" in name and "bias" in name:
            return jnp.asarray(leaf).at[..., 0].add(20.0).at[..., 1].add(-20.0)
        return leaf

    params = jax.tree_util.tree_map_with_path(shift, state.actor.params)
    return state.replace(actor=state.actor.replace(params=params))


def train(cfg, env: FakeTrainEnv | None = None) -> dict[str, Any]:
    """The states the trainer hands to its log callback and returns, by checkpoint name."""
    states: dict[str, Any] = {}

    def log_callback(state, metrics):
        states[step_name(int(state.time_steps[0]))] = state

    train_fn = reppo.make_train_fn(cfg, env or FakeTrainEnv(), log_callback=log_callback, evaluate=False)
    final, metrics = jax.jit(train_fn, static_argnums=(1,))(jax.random.PRNGKey(RUN_SEED), cfg)
    jax.block_until_ready(metrics)
    jax.effects_barrier()
    states[FINAL] = final
    return {name: _saturate_two_actions(state) for name, state in states.items()}


def save_checkpoints(directory: Path, states: dict[str, Any]) -> None:
    """As reppo.py's log_callback; its jax.monitoring patch for orbax is undone, so that a reader needs its own."""
    with pytest.MonkeyPatch.context() as patch:
        for name in ("record_scalar", "record_event_duration_secs"):
            if not hasattr(jax.monitoring, name):
                patch.setattr(jax.monitoring, name, lambda *args, **kwargs: None, raising=False)
        checkpointer = ocp.StandardCheckpointer()
        for name, state in states.items():
            checkpointer.save(directory.resolve() / name, state, force=True)
        checkpointer.wait_until_finished()


def one_seed(state):
    """The state without its leading num_seeds=1 axis."""
    return jax.tree.map(lambda leaf: leaf[0], state)


class ProbeEnv(FakeTrainEnv):
    """Returns the given raw observations on reset and reports the action that reached the env."""

    def __init__(self, raw_obs) -> None:
        super().__init__(raw_obs.shape[-1])
        self.raw_obs = jnp.asarray(raw_obs)
        self.num_envs = raw_obs.shape[0]

    def reset(self, key, params=None):
        return self.raw_obs, self.raw_obs, self._state(jnp.zeros(self.num_envs))

    def step(self, key, state, action, params=None):
        zeros = jnp.zeros(self.num_envs)
        return self.raw_obs, self.raw_obs, state, zeros, zeros > 0, {"received_action": action}


def training_path_actions(state, raw_obs, normalize_env: bool = True, eps: float = 0.01) -> np.ndarray:
    """What reaches the env in the trainer's own evaluation (make_eval_fn on make_train_fn's wrapper stack) for these
    raw observations: normalised with the training statistics on reset, make_policy's action, clipped by ClipAction."""
    state = one_seed(state)
    env = jax_wrappers.ClipAction(jax_wrappers.LogWrapper(ProbeEnv(raw_obs), len(raw_obs)))
    key = jax.random.PRNGKey(0)
    if normalize_env:
        env = jax_wrappers.NormalizeVec(env, eps)
        obs, _, env_state = env.reset(key, state.last_env_state)
    else:
        obs, _, env_state = env.reset(key)
    action, _ = reppo.make_policy(state)(key, obs)
    *_, info = env.step(key, env_state, action)
    return np.asarray(info["received_action"])


@pytest.fixture(scope="module")
def trained():
    return train(reppo_config())


# --- the run directory ----------------------------------------------------------------------------------------------


def run_config(hyperparameters) -> dict[str, Any]:
    return {
        "name": "reppo", "seed": RUN_SEED, "num_trials": 1, "num_seeds": 1, "diagnostic": False,
        "checkpoint_dir": None, "tags": [], "wandb": {"mode": "disabled", "project": None, "entity": None},
        "env": {"type": "dexmachina", "name": "dexmachina", "device": CPU, "hand": HAND, "clip": CLIP,
                "online_eval": False, "reward_scaling": 1.0, "vmin": 0, "vmax": 50},
        "hyperparameters": dataclasses.asdict(hyperparameters),
    }  # fmt: skip


def saved_spec():
    return benchmark_spec(RunChoices(hand=HAND, clip=CLIP, seed=RUN_SEED, num_envs=NUM_ENVS))


def set_task_budget(patch: pytest.MonkeyPatch, budget: int) -> None:
    task = dataclasses.replace(benchmark_task.BENCHMARK_TASK, budget_env_steps=budget)
    patch.setattr(benchmark_task, "BENCHMARK_TASK", task)


def set_dexmachina_state(patch: pytest.MonkeyPatch, state: DexmachinaState) -> None:
    for module in (run_spec_module, shared_evaluation, ev):
        patch.setattr(module, "current_dexmachina_state", lambda: state, raising=False)


def write_run(run_dir: Path, states: dict[str, Any], hyperparameters) -> None:
    """A finished run as training leaves it."""
    checkpoints = run_dir / "checkpoints"
    checkpoints.mkdir(parents=True)
    provenance.write_provenance(run_dir, run_config(hyperparameters))
    save_run_spec(checkpoints, saved_spec(), {})
    save_checkpoints(checkpoints, states)
    (run_dir / "wandb_run.json").write_text(json.dumps(WANDB_RUN))


REPO_DIRECTORIES = {
    "reppo": Path(provenance.__file__).parent,
    "dexmachina": Path(run_spec_module.__file__).parent,
    "genesis": Path(genesis.__file__).parent,
    "dexhand_bench": Path(__file__).parent,
}
REAL_GIT = str(shutil.which("git"))
# In front of the real git: whether a checkout has uncommitted changes, and whether a commit differs from it, are the
# test's choice (the checkouts the tests run in may be dirty); everything else, such as HEAD, is the real answer.
GIT_STAND_IN = f"""#!{sys.executable} -IS
import json, os, subprocess, sys
args, git = sys.argv[1:], {REAL_GIT!r}
where = args[: args.index("-C") + 2] if "-C" in args else []
def real(*command):
    return subprocess.run([git, *where, *command], capture_output=True, text=True).stdout.strip()
def answer(text):
    sys.stdout.write(text)
    sys.exit(int(bool(text) and bool({{"--quiet", "--exit-code"}} & set(args))))
rules = json.load(open(os.environ["GIT_STAND_IN_RULES"]))
named = [commit for commit in rules["commits"] if any(commit in arg for arg in args)]
if named:
    answer("diff --git a/src/f b/src/f\\n+a later line\\n" if rules["commits"][named[0]] and "diff" in args else "")
commits = [arg[:40] for arg in args if len(arg) >= 40 and not set(arg[:40]) - set("0123456789abcdef")]
if "diff" in args and commits and set(commits) == {{real("rev-parse", "HEAD")}}:
    answer("")
if not commits and {{"diff", "status", "ls-files"}} & set(args):
    line = rules["dirty"] and rules["dirty"].get(real("rev-parse", "--show-toplevel"), "")
    dirty = {{"diff": f"diff --git a/f b/f\\n+{{line}}\\n", "status": " M f\\n", "ls-files": ""}}
    answer(next(dirty[command] for command in dirty if command in args) if line else "")
os.execv(git, ["git", *args])
"""


class GitStandIn:
    """Every checkout is clean unless ``set_dirty``; ``commits`` maps a commit that is not HEAD to whether the sources
    changed since. A commit that is not in there is unknown to the checkout."""

    def __init__(self, directory: Path, patch: pytest.MonkeyPatch) -> None:
        script = directory / "git"
        script.write_text(GIT_STAND_IN)
        script.chmod(0o755)
        self._rules = directory / "rules.json"
        self.dirty: dict[str, str] = {}
        self.commits: dict[str, bool] = {}
        self.write()
        patch.setenv("PATH", f"{directory}{os.pathsep}{os.environ['PATH']}")
        patch.setenv("GIT_STAND_IN_RULES", str(self._rules))

    def write(self) -> None:
        self._rules.write_text(json.dumps({"dirty": self.dirty, "commits": self.commits}))

    def set_dirty(self, *repos: str, line: str = "an uncommitted line") -> None:
        for repo in repos:
            command = [REAL_GIT, "-C", str(REPO_DIRECTORIES[repo]), "rev-parse", "--show-toplevel"]
            self.dirty[subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()] = line
        self.write()

    def set_commit(self, commit: str, changed: bool) -> None:
        self.commits[commit] = changed
        self.write()


@pytest.fixture(scope="module")
def clean_state():
    """The tests may run in a checkout of dexmachina with uncommitted changes."""
    return DexmachinaState(current_dexmachina_state().sha, False, None)


@pytest.fixture(autouse=True)
def git(monkeypatch, tmp_path_factory):
    return GitStandIn(tmp_path_factory.mktemp("git"), monkeypatch)


@pytest.fixture(autouse=True)
def restored_precision():
    before = (
        jax.config.jax_default_matmul_precision,
        torch.get_float32_matmul_precision(),
        torch.backends.cudnn.allow_tf32,
    )
    yield
    jax.config.update("jax_default_matmul_precision", before[0])
    torch.set_float32_matmul_precision(before[1])
    torch.backends.cudnn.allow_tf32 = before[2]


@pytest.fixture(scope="module")
def written_run(tmp_path_factory, trained, clean_state):
    run_dir = tmp_path_factory.mktemp("written") / "run"
    with pytest.MonkeyPatch.context() as patch:
        GitStandIn(tmp_path_factory.mktemp("git"), patch)
        set_dexmachina_state(patch, clean_state)
        set_task_budget(patch, BUDGET)
        write_run(run_dir, trained, reppo_config())
    return run_dir


@pytest.fixture(autouse=True)
def benchmark_with_a_small_budget(monkeypatch, clean_state):
    set_dexmachina_state(monkeypatch, clean_state)
    set_task_budget(monkeypatch, BUDGET)


@pytest.fixture
def run(written_run, tmp_path):
    """As training leaves it, with the last logged checkpoint at the final one's env steps: the same state, which the
    evaluation of the run skips."""
    return Path(shutil.copytree(written_run, tmp_path / "run"))


def checkpoints_of(run_dir: Path) -> Path:
    return run_dir / "checkpoints"


def edit_json(path: Path, edit) -> None:
    data = json.loads(path.read_text())
    edit(data)
    path.write_text(json.dumps(data))


def set_run_budget(monkeypatch, run_dir: Path, budget: int) -> None:
    set_task_budget(monkeypatch, budget)
    edit_json(checkpoints_of(run_dir) / "env_spec.json", lambda saved: saved["spec"].update(budget_env_steps=budget))


# --- fakes for Genesis, the env, the episodes and W&B ---------------------------------------------------------------

PROBE = np.array([[0.7, 2.6, -1.0, 0.45]], np.float32)  # the observation of every fake episode step
FLOOR_ADD = 0.055


def trajectory_with_add(add: float, hand=HAND, clip=CLIP, spec_hash="", dexmachina_sha="") -> Trajectory:
    steps = EPISODE_LENGTH
    return Trajectory(
        hand=hand, clip=clip, spec_hash=spec_hash, dexmachina_sha=dexmachina_sha,
        object_root_pos=np.zeros((steps, 1, 3)), object_root_quat=np.tile([1.0, 0.0, 0.0, 0.0], (steps, 1, 1)),
        object_joint_pos=np.zeros((steps, 1, 1)), left_hand_dof_pos=np.zeros((steps, 1, 2)),
        right_hand_dof_pos=np.zeros((steps, 1, 2)), add=np.full((steps, 1, len(ADD_PARTS)), add),
        dropped=np.zeros((steps, 1), dtype=bool), demo_frame=np.arange(1, steps + 1)[:, None],
        nan_from=np.full(1, NEVER_NAN),
    )  # fmt: skip


def add_of_action(action) -> float:
    return 0.05 + 0.04 * float(action[0, -1])


class EvalFakes:
    """The module-level names the script reaches Genesis, the env, the episodes and W&B through; each appends to
    ``events``. ``files_at_rollout`` holds the result files that existed when each policy episode started."""

    def __init__(self, monkeypatch, run_dir: Path | None = None) -> None:
        self.events: list[str] = []
        self.run_dir = run_dir
        self.built: list[tuple[Any, str]] = []
        self.envs: list[Any] = []
        self.files_at_rollout: list[list[str]] = []
        self.fail_at_rollout: int | None = None
        self.on_env_build: Any = None
        self.draws: list[tuple[float, float, float]] = []
        self.wandb = FakeWandb(self.events)
        log = self.wandb.run.log
        self.wandb.run.log = lambda *args, **kwargs: (self.events.append("log"), log(*args, **kwargs))[1]
        monkeypatch.setitem(sys.modules, "wandb", self.wandb)
        monkeypatch.setattr(ev, "wandb", self.wandb, raising=False)
        monkeypatch.setattr(ev, "init_genesis", lambda *args, **kwargs: self.events.append("genesis"))
        monkeypatch.setattr("genesis.init", lambda *args, **kwargs: pytest.fail("Genesis initialised a second way"))
        for name in ("make_eval_env", "zero_action_floor", "rollout_episode"):
            monkeypatch.setattr(ev, name, getattr(self, name))

    def make_eval_env(self, spec, device):
        self.events.append("env")
        self.built.append((spec, str(device)))
        for seed_global in (random.seed, np.random.seed, torch.manual_seed):
            seed_global(999)  # the build leaves the global streams somewhere
        if self.on_env_build is not None:
            self.on_env_build()
        return SimpleNamespace(
            obs_dim=OBS_DIM, num_obs=OBS_DIM, action_dim=ACTION_DIM, num_actions=ACTION_DIM, num_envs=1, device=CPU,
            max_episode_length=EPISODE_LENGTH,
        )  # fmt: skip

    def zero_action_floor(self, env, hand, clip):
        self.events.append("floor")
        self.envs.append(env)
        self.draws.append((random.random(), float(np.random.rand()), float(torch.rand(1))))
        return score(trajectory_with_add(FLOOR_ADD))

    def rollout_episode(self, env, next_actions, hand, clip, spec_hash, dexmachina_sha):
        if self.run_dir is not None:
            self.files_at_rollout.append(result_files(self.run_dir))
        if self.fail_at_rollout == self.events.count("rollout"):
            raise RuntimeError("the simulator died")
        self.events.append("rollout")
        self.envs.append(env)
        actions = next_actions(torch.from_numpy(PROBE.copy()))
        assert isinstance(actions, torch.Tensor) and actions.dtype == torch.float32
        assert tuple(actions.shape) == (1, ACTION_DIM)
        return trajectory_with_add(add_of_action(actions), hand, clip, spec_hash, dexmachina_sha)


@pytest.fixture
def fakes(monkeypatch, tmp_path):
    return EvalFakes(monkeypatch, tmp_path / "run")


def result_files(run_dir: Path) -> list[str]:
    return sorted(path.name for path in run_dir.rglob("*") if path.name.startswith(RESULT_PREFIXES))


def file_pair(prefix: str, checkpoint: str, sha: str) -> list[str]:
    return [f"{prefix}_{checkpoint}_{sha[:12]}.json", f"{prefix}_trajectory_{checkpoint}_{sha[:12]}.npz"]


def files(run_dir: Path) -> dict[str, bytes]:
    return {str(path.relative_to(run_dir)): path.read_bytes() for path in run_dir.rglob("*") if path.is_file()}


def assert_nothing_happened(fakes: EvalFakes, run_dir: Path, files_before: dict[str, bytes]) -> None:
    assert fakes.events == [], f"refused only after {fakes.events}"
    assert files(run_dir) == files_before, "the refused evaluation wrote or changed files"


# --- section 5: the policy -------------------------------------------------------------------------------------------


def test_normalize_is_the_function_the_training_wrapper_normalises_with():
    # catches: a fixed epsilon (0.01, 1e-8), epsilon outside the root, dividing by the variance, epsilon ignored in
    # reset, in step or for the critic, a default that hides a caller without the run's epsilon
    eps = 0.25
    obs = jnp.array([[3.0, 0.7], [-1.0, 0.5]])
    mean, var = jnp.array([1.0, 0.5]), jnp.array([3.75, 0.0])
    normalised = jax_wrappers.normalize(obs, mean, var, eps)
    np.testing.assert_allclose(normalised, [[1.0, 0.4], [-1.0, 0.0]], rtol=1e-5, atol=1e-6)

    statistics = SimpleNamespace(mean=mean, var=var, critic_mean=mean + 1, critic_var=var + 1, count=8)
    raw_env = jax_wrappers.LogWrapper(ProbeEnv(obs), 2)
    env = jax_wrappers.NormalizeVec(raw_env, eps)
    key = jax.random.PRNGKey(0)
    from_wrapper, critic_reset, state = env.reset(key, statistics)
    np.testing.assert_array_equal(normalised, from_wrapper, err_msg="NormalizeVec normalises differently")
    stepped, critic_stepped, next_state, *_ = env.step(key, state, jnp.zeros((2, ACTION_DIM)))
    for what, actual, used_mean, used_var in (
        ("reset, critic", critic_reset, state.critic_mean, state.critic_var),
        ("step, actor", stepped, next_state.mean, next_state.var),
        ("step, critic", critic_stepped, next_state.critic_mean, next_state.critic_var),
    ):
        expected = (obs - used_mean) / np.sqrt(used_var + eps)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6, err_msg=what)

    with pytest.raises(TypeError):
        jax_wrappers.normalize(obs, mean, var)
    with pytest.raises(TypeError):
        jax_wrappers.NormalizeVec(raw_env)


@pytest.mark.parametrize("name", [step_name(8), FINAL])
def test_a_loaded_checkpoint_holds_the_saved_step_count_and_actor_statistics_without_the_seed_axis(
    written_run, trained, name
):
    # catches: the critic's statistics, the num_seeds axis left on, the step count taken from the name, a silent 0.01
    # for a run config without the normaliser's constant
    hyperparameters = dataclasses.asdict(reppo_config(obs_norm_eps=1e-4))
    checkpoint = ev.load_checkpoint(checkpoints_of(written_run) / name, hyperparameters)
    state = trained[name]
    env_steps = {step_name(8): 8, FINAL: FINAL_STEPS}[name]
    assert (checkpoint.env_steps, checkpoint.iteration) == (env_steps, env_steps // STEPS_PER_ITERATION)
    np.testing.assert_array_equal(checkpoint.obs_mean, state.last_env_state.mean[0])
    np.testing.assert_array_equal(checkpoint.obs_var, state.last_env_state.var[0])
    assert checkpoint.obs_norm_eps == 1e-4, "the constant of the run's config"
    del hyperparameters["obs_norm_eps"]
    with pytest.raises(KeyError, match="obs_norm_eps"):
        ev.load_checkpoint(checkpoints_of(written_run) / name, hyperparameters)


@pytest.mark.parametrize(
    ("normalize_env", "eps"), [(True, 0.01), (True, 1e-4), (False, 0.01)], ids=["normalised", "normalised-1e-4", "raw"]
)
def test_a_loaded_checkpoint_acts_like_the_trainers_own_evaluation(trained, tmp_path, normalize_env, eps):
    # catches: statistics updated with the evaluated observations, no clip, the critic's statistics, no normalisation
    # (or one where the run had none), actor_target or another network size, sampled actions, another constant under the
    # root than the run's
    cfg = reppo_config(normalize_env=normalize_env, obs_norm_eps=eps)
    final = trained[FINAL]
    if not normalize_env:
        # The env state of a run without NormalizeVec around the env, which the trainer cannot produce today: its reset
        # call fails on the ClipAction wrapper alone.
        final = final.replace(last_env_state=final.last_env_state.env_state)
    save_checkpoints(tmp_path, {FINAL: final})
    raw_obs = np.random.default_rng(0).normal([0.0, 2.0, -3.0, 0.5], [2.0, 1.0, 4.0, 0.2], (64, OBS_DIM))
    raw_obs = raw_obs.astype(np.float32)
    expected = training_path_actions(final, raw_obs, normalize_env, eps)

    checkpoint = ev.load_checkpoint(tmp_path / FINAL, dataclasses.asdict(cfg))
    actions = ev.deterministic_policy(checkpoint)(torch.from_numpy(raw_obs.copy()))

    assert isinstance(actions, torch.Tensor) and actions.dtype == torch.float32
    np.testing.assert_allclose(actions.numpy(), expected, atol=1e-6)

    # The inputs tell the wrong variants apart.
    np.testing.assert_allclose(actions.numpy()[:, :2], np.tile([0.999, -0.999], (64, 1)), atol=1e-6)
    state = one_seed(final)

    def unclipped(obs):
        return np.asarray(reppo.make_policy(state)(jax.random.PRNGKey(0), jnp.asarray(obs))[0])

    if not normalize_env:
        assert checkpoint.obs_mean is None and checkpoint.obs_var is None
        assert np.abs(unclipped(raw_obs) - expected)[:, 0].min() > 5e-4, "the clip changes nothing here"
        return
    stats = state.last_env_state
    count = float(stats.count)
    total = count + len(raw_obs)
    mean = np.asarray(stats.mean) + (raw_obs.mean(0) - np.asarray(stats.mean)) * len(raw_obs) / total
    spread = np.square(raw_obs.mean(0) - np.asarray(stats.mean)) * count * len(raw_obs) / total
    var = (np.asarray(stats.var) * count + raw_obs.var(0) * len(raw_obs) + spread) / total
    other_eps = {0.01: 1e-4, 1e-4: 0.01}[eps]
    wrong = {
        "no clip": unclipped((raw_obs - stats.mean) / np.sqrt(stats.var + eps)),
        "updated statistics": unclipped((raw_obs - mean) / np.sqrt(var + eps)).clip(-0.999, 0.999),
        "critic statistics": unclipped((raw_obs - stats.critic_mean) / np.sqrt(stats.critic_var + eps)),
        "another constant": unclipped((raw_obs - stats.mean) / np.sqrt(stats.var + other_eps)).clip(-0.999, 0.999),
        "outside the root": unclipped((raw_obs - stats.mean) / (np.sqrt(stats.var) + eps)).clip(-0.999, 0.999),
        "raw observations": unclipped(raw_obs).clip(-0.999, 0.999),
    }
    for variant, wrong_actions in wrong.items():
        assert np.abs(wrong_actions - expected).max() > 5e-4, f"{variant} would pass this test"


def test_the_policy_never_updates_its_statistics(written_run):
    # catches: a running mean kept across the calls of an episode (each call alone looks right)
    checkpoint = ev.load_checkpoint(checkpoints_of(written_run) / FINAL, dataclasses.asdict(reppo_config()))
    mean, var = np.array(checkpoint.obs_mean), np.array(checkpoint.obs_var)
    policy = ev.deterministic_policy(checkpoint)
    first = policy(torch.from_numpy(PROBE.copy())).clone()
    for _ in range(3):
        policy(torch.full((16, OBS_DIM), 50.0))
    assert torch.equal(policy(torch.from_numpy(PROBE.copy())), first)
    np.testing.assert_array_equal(checkpoint.obs_mean, mean)
    np.testing.assert_array_equal(checkpoint.obs_var, var)


# --- section 5: the whole run ---------------------------------------------------------------------------------------


def expected_mean_add(trained, name: str) -> float:
    return add_of_action(training_path_actions(trained[name], PROBE))


def test_a_finished_run_is_scored_on_one_env_final_checkpoint_first(run, fakes, trained, clean_state):
    # catches: the final state scored a second time from the last logged checkpoint, one env per checkpoint,
    # checkpoints in name order (step_16 before step_8), the floor after the policy, a curve point named or marked
    # reportable, one checkpoint's score or steps written under another's name, a record that differs from the file,
    # W&B resumed without --wandb because wandb_run.json exists
    records = ev.evaluate_run(run)

    assert fakes.events == ["genesis", "env", "floor", *["rollout"] * 4]
    assert len({id(env) for env in fakes.envs}) == 1, "the floor and the checkpoints share one env"
    assert fakes.built == [(saved_spec(), CPU)], "the eval env is built from the run's env_spec.json"

    scored = [(FINAL, FINAL_STEPS), *((step_name(steps), steps) for steps in CURVE_STEPS)]
    assert [record["metrics"]["benchmark/env_step"] for record in records] == [steps for _, steps in scored]
    expected_files = []
    adds = [expected_mean_add(trained, name) for name, _ in scored]
    assert min(abs(a - b) for i, a in enumerate(adds) for b in adds[:i]) > 1e-5, "the checkpoints act alike"
    for (name, steps), record, add in zip(scored, records, adds, strict=True):
        is_final = name == FINAL
        json_name, trajectory_name = file_pair("benchmark" if is_final else "curve", name, clean_state.sha)
        expected_files += [json_name, trajectory_name]
        assert json.loads((checkpoints_of(run) / json_name).read_text()) == record, name
        assert record["reportable"] is is_final, name
        assert bool(record["not_reportable_because"]) is not is_final, f"{name}: a reason exactly if not reportable"
        assert record["metrics"]["benchmark/mean_add"] == pytest.approx(add, abs=1e-7), f"{name}: another policy"
        assert record["metrics"]["benchmark/checkpoint_step"] == steps / STEPS_PER_ITERATION
        assert record["metrics"]["benchmark/floor/auc_add"] == score(trajectory_with_add(FLOOR_ADD)).auc_add
        assert record["provenance"]["benchmark/task_hash"] == task_hash(saved_spec())
        assert record["provenance"]["benchmark/eval_seed"] == EVAL_SEED
        assert record["provenance"]["benchmark/dexmachina_sha/evaluated"] == clean_state.sha
        assert {"repos", "packages", "hardware", "precision"} <= record["evaluation"].keys()
        trajectory = load_trajectory(checkpoints_of(run) / trajectory_name)
        assert trajectory.add[0, 0, 0] == pytest.approx(add, abs=1e-7), f"{name}: another trajectory"
        assert trajectory.spec_hash == task_hash(saved_spec())
    assert result_files(run) == sorted(expected_files)
    assert fakes.wandb.init_calls == []


def test_the_evaluation_seeds_genesis_and_the_streams_after_the_build_with_the_eval_seed(run, fakes, monkeypatch):
    # catches: the run's seed, or seeding before the env build (which moves the global streams)
    genesis_calls = []

    def init_genesis(*args, **kwargs):
        genesis_calls.append([value for value in (*args, *kwargs.values()) if type(value) is int])

    monkeypatch.setattr(ev, "init_genesis", init_genesis)
    ev.evaluate_run(run)
    assert genesis_calls == [[EVAL_SEED]]
    random.seed(EVAL_SEED)
    np.random.seed(EVAL_SEED)
    torch.manual_seed(EVAL_SEED)
    assert fakes.draws == [(random.random(), float(np.random.rand()), float(torch.rand(1)))]


@pytest.mark.parametrize("budget", [25, FINAL_STEPS])
def test_the_final_checkpoint_is_reportable_at_the_budget_rounded_up_to_whole_iterations(
    run, fakes, monkeypatch, budget
):
    # catches: comparing the env steps with the budget itself (25), or always one iteration more (32)
    set_run_budget(monkeypatch, run, budget)
    assert ev.evaluate_run(run)[0]["reportable"] is True


def edit_trained(run_dir: Path, section: str, **values: Any) -> None:
    edit_json(run_dir / "provenance.json", lambda trained: trained[section].update(values))


def edit_trained_repo(run_dir: Path, repo: str, **values: Any) -> None:
    edit_json(run_dir / "provenance.json", lambda trained: trained["repos"][repo].update(values))


# Each makes a reportable run unreportable for one reason and returns what the reason has to name.


def _stopped_short_of_the_budget(run_dir, monkeypatch, git, clean):
    set_run_budget(monkeypatch, run_dir, FINAL_STEPS + 1)
    return "budget"


def _trained_past_the_budget(run_dir, monkeypatch, git, clean):
    set_run_budget(monkeypatch, run_dir, FINAL_STEPS - STEPS_PER_ITERATION)
    return "budget"


def _final_checkpoint_of_fewer_steps_than_its_config(run_dir, monkeypatch, git, clean):
    # catches: reading the steps from config.json's total_time_steps instead of the checkpoint
    shutil.rmtree(checkpoints_of(run_dir) / FINAL)
    shutil.copytree(checkpoints_of(run_dir) / step_name(24), checkpoints_of(run_dir) / FINAL)
    return "budget"


def _no_final_checkpoint(run_dir, monkeypatch, git, clean):
    # catches: taking the last step checkpoint of an unfinished run for the final one
    shutil.rmtree(checkpoints_of(run_dir) / FINAL)
    return "final"


def _dexmachina_dirty_at_training(run_dir, monkeypatch, git, clean):
    dirty = {"dexmachina_dirty": True, "dexmachina_diff_sha256": "ab" * 32}
    edit_json(checkpoints_of(run_dir) / "env_spec.json", lambda saved: saved.update(dirty))
    return "dexmachina"


def _dexmachina_dirty_now(run_dir, monkeypatch, git, clean):
    set_dexmachina_state(monkeypatch, DexmachinaState(clean.sha, True, "ab" * 32))
    return "dexmachina"


def _reppo_dirty_at_training(run_dir, monkeypatch, git, clean):
    edit_trained_repo(run_dir, "reppo", dirty=True)
    return "reppo"


def _reppo_dirty_now(run_dir, monkeypatch, git, clean):
    git.set_dirty("reppo")
    return "reppo"


def _genesis_dirty_at_training(run_dir, monkeypatch, git, clean):
    edit_trained_repo(run_dir, "genesis", dirty=True)
    return "genesis"


def _genesis_dirty_now(run_dir, monkeypatch, git, clean):
    git.set_dirty("genesis")
    return "genesis"


def _reppo_sources_changed_since_training(run_dir, monkeypatch, git, clean):
    edit_trained_repo(run_dir, "reppo", commit=OTHER_COMMIT)
    git.set_commit(OTHER_COMMIT, changed=True)
    return "reppo"


def _reppo_training_commit_unknown_here(run_dir, monkeypatch, git, clean):
    # The real git fails on it. catches: reading that failure as "no difference"
    edit_trained_repo(run_dir, "reppo", commit=OTHER_COMMIT)
    return "reppo"


def _another_gpu(run_dir, monkeypatch, git, clean):
    edit_trained(run_dir, "hardware", gpu="NVIDIA H100")
    return "gpu"


def _another_jaxlib(run_dir, monkeypatch, git, clean):
    edit_trained(run_dir, "packages", jaxlib="0.4.0")
    return "jaxlib"


def _another_taichi(run_dir, monkeypatch, git, clean):
    edit_trained(run_dir, "packages", taichi="1.0.0")
    return "taichi"


def _another_precision(run_dir, monkeypatch, git, clean):
    # The setting that no other one implies. catches: comparing the float32 matmul precision only
    _cudnn_tf32()
    return "precision|tf32"


NOT_REPORTABLE = [
    _stopped_short_of_the_budget,
    _trained_past_the_budget,
    _final_checkpoint_of_fewer_steps_than_its_config,
    _no_final_checkpoint,
    _dexmachina_dirty_at_training,
    _dexmachina_dirty_now,
    _reppo_dirty_at_training,
    _reppo_dirty_now,
    _genesis_dirty_at_training,
    _genesis_dirty_now,
    _reppo_sources_changed_since_training,
    _reppo_training_commit_unknown_here,
    _another_gpu,
    _another_jaxlib,
    _another_taichi,
    _another_precision,
]


@pytest.mark.parametrize("setup", NOT_REPORTABLE, ids=lambda setup: setup.__name__.strip("_"))
def test_a_run_that_is_not_reportable_is_refused_before_genesis_and_before_any_file(
    run, fakes, monkeypatch, git, clean_state, setup
):
    # catches: a missing condition, a check after the env build, provenance diffs or curve files written first
    named = setup(run, monkeypatch, git, clean_state)
    files_before = files(run)
    with pytest.raises((ValueError, RuntimeError, FileNotFoundError), match=f"(?i){named}"):
        ev.main(["--run-dir", str(run)])
    assert_nothing_happened(fakes, run, files_before)


def test_a_precision_that_the_env_build_changes_is_refused_before_wandb_an_episode_or_a_file(run, fakes):
    # catches: comparing the precision only before the build, where it still is training's
    fakes.on_env_build = _cudnn_tf32
    files_before = files(run)
    with pytest.raises((ValueError, RuntimeError), match="(?i)precision|tf32"):
        ev.main(["--run-dir", str(run), "--wandb"])
    assert fakes.events == ["genesis", "env"]
    assert files(run) == files_before


def test_differences_that_cannot_change_a_score_or_are_no_reason_leave_the_run_reportable(run, fakes, git, monkeypatch):
    # catches: refusing another simulator commit, a run trained with diagnostic=true that reached the budget, a reppo
    # commit that left src/ alone, another host or a package outside the list; a dirty umbrella
    edit_json(run / "config.json", lambda cfg: cfg.update(diagnostic=True))
    edit_trained_repo(run, "genesis", commit=OTHER_COMMIT)
    edit_trained_repo(run, "dexmachina", commit=OTHER_COMMIT)
    edit_json(checkpoints_of(run) / "env_spec.json", lambda saved: saved.update(dexmachina_sha=OTHER_COMMIT))
    reppo_commit = OTHER_COMMIT[::-1]
    edit_trained_repo(run, "reppo", commit=reppo_commit)
    git.set_commit(reppo_commit, changed=False)
    git.set_dirty("dexhand_bench")
    edit_trained(run, "hardware", hostname="another-host", cpu_count=1)
    edit_trained(run, "packages", wandb="0.0.1")
    final = ev.evaluate_run(run)[0]
    assert (final["reportable"], final["not_reportable_because"]) == (True, [])


def _reportable(run_dir, monkeypatch, git, clean):
    return ""


def _several_reasons_at_once(run_dir, monkeypatch, git, clean):
    reasons = (_stopped_short_of_the_budget, _dexmachina_dirty_now, _reppo_dirty_now, _genesis_dirty_at_training,
               _another_gpu, _another_jaxlib)  # fmt: skip
    return " ".join(reason(run_dir, monkeypatch, git, clean) for reason in reasons)


@pytest.mark.parametrize(
    "setup",
    [_reportable, _final_checkpoint_of_fewer_steps_than_its_config, _several_reasons_at_once],
    ids=lambda setup: setup.__name__.strip("_"),
)
def test_diagnostic_scores_every_checkpoint_into_diagnostic_files_only(
    run, fakes, monkeypatch, git, clean_state, setup
):
    # catches: a benchmark_* or curve_* file, or reportable: true, for a run that happens to meet every condition;
    # --diagnostic refusing what it exists for; only the first of several reasons recorded
    named = setup(run, monkeypatch, git, clean_state)
    ev.main(["--run-dir", str(run), "--diagnostic"])

    final_steps = 24 if setup is _final_checkpoint_of_fewer_steps_than_its_config else FINAL_STEPS
    names = [FINAL, *(step_name(steps) for steps in CURVE_STEPS if steps < final_steps)]
    expected_files = [file for name in names for file in file_pair("diagnostic", name, clean_state.sha)]
    assert result_files(run) == sorted(expected_files)
    for name in names:
        record = json.loads((checkpoints_of(run) / file_pair("diagnostic", name, clean_state.sha)[0]).read_text())
        assert record["reportable"] is False and record["not_reportable_because"], name
    final = json.loads((checkpoints_of(run) / file_pair("diagnostic", FINAL, clean_state.sha)[0]).read_text())
    reasons = " ".join(map(str, final["not_reportable_because"])).lower()
    assert [word for word in named.split() if word not in reasons] == [], reasons
    assert fakes.wandb.init_calls == []


def test_the_diffs_of_two_evaluations_are_both_kept(run, fakes, git, clean_state):
    # catches: one file name per repo, so that the second evaluation replaces the diff the first record points at
    for line in ("the first change", "the second change"):
        git.set_dirty("reppo", line=line)
        ev.evaluate_run(run, diagnostic=True)
        record = json.loads((checkpoints_of(run) / file_pair("diagnostic", FINAL, clean_state.sha)[0]).read_text())
        named = [value for value in record["evaluation"]["repos"]["reppo"].values() if str(value).endswith(".patch")]
        assert len(named) == 1 and re.fullmatch(r"git_diff_reppo_[0-9a-f]{12}\.patch", named[0]), named
        (patch,) = run.rglob(named[0])
        assert line in patch.read_text()
        for name in result_files(run):
            (checkpoints_of(run) / name).unlink()
    assert len(list(run.rglob("git_diff_reppo_*.patch"))) == 2


# --- section 5: result files ----------------------------------------------------------------------------------------


def test_each_score_is_on_disk_before_the_next_episode_starts(run, fakes, clean_state):
    # catches: writing all files at the end, so that a crash in the third episode loses the final checkpoint's score
    fakes.fail_at_rollout = 2
    with pytest.raises(RuntimeError, match="the simulator died"):
        ev.evaluate_run(run)
    final = file_pair("benchmark", FINAL, clean_state.sha)
    first = file_pair("curve", step_name(8), clean_state.sha)
    assert fakes.files_at_rollout == [[], sorted(final), sorted(final + first)]
    assert json.loads((checkpoints_of(run) / final[0]).read_text())["reportable"] is True


@pytest.mark.parametrize(
    ("prefix", "checkpoint", "kind", "diagnostic"),
    [
        ("benchmark", FINAL, 0, False),
        ("benchmark", FINAL, 1, False),
        ("curve", step_name(24), 0, False),
        ("diagnostic", step_name(24), 0, True),
    ],
    ids=["final-json", "final-trajectory", "last-curve-json", "last-diagnostic-json"],
)
def test_a_result_that_exists_is_refused_at_the_start_and_kept(
    run, fakes, clean_state, prefix, checkpoint, kind, diagnostic
):
    # catches: overwriting, checking only the final json, noticing the last file after the other episodes ran
    existing = checkpoints_of(run) / file_pair(prefix, checkpoint, clean_state.sha)[kind]
    existing.write_text("an earlier result")
    files_before = files(run)
    with pytest.raises(FileExistsError, match=existing.name):
        ev.evaluate_run(run, diagnostic=diagnostic)
    assert_nothing_happened(fakes, run, files_before)


def test_a_diagnostic_result_does_not_block_the_reportable_evaluation(run, fakes, clean_state):
    # catches: refusing on any result file of the checkpoint instead of the ones being written
    ev.evaluate_run(run, diagnostic=True)
    assert ev.evaluate_run(run)[0]["reportable"] is True
    assert set(file_pair("benchmark", FINAL, clean_state.sha)) < set(result_files(run))


# --- section 5: one checkpoint of a running training ----------------------------------------------------------------


def test_one_checkpoint_of_a_running_training_is_scored_without_getting_in_the_way_of_the_later_evaluation(
    run, fakes, trained, clean_state
):
    # catches: needing the final checkpoint, reading the unfinished checkpoint orbax is writing, a curve_* name that
    # makes the later evaluation refuse, a later evaluation that takes midrun_* files for checkpoints
    checkpoints = checkpoints_of(run)
    not_yet_written = (FINAL, step_name(FINAL_STEPS))
    for name in not_yet_written:
        (checkpoints / name).rename(run.parent / name)
    unfinished = checkpoints / f"{step_name(FINAL_STEPS)}.orbax-checkpoint-tmp-7"
    unfinished.mkdir()

    ev.main(["--run-dir", str(run), "--checkpoint", step_name(16)])

    assert fakes.events == ["genesis", "env", "floor", "rollout"]
    assert result_files(run) == sorted(file_pair("midrun", step_name(16), clean_state.sha))
    record = json.loads((checkpoints / file_pair("midrun", step_name(16), clean_state.sha)[0]).read_text())
    assert record["reportable"] is False and record["not_reportable_because"]
    assert record["metrics"]["benchmark/env_step"] == 16
    assert record["metrics"]["benchmark/mean_add"] == pytest.approx(expected_mean_add(trained, step_name(16)), abs=1e-7)
    assert fakes.wandb.init_calls == []

    unfinished.rmdir()
    for name in not_yet_written:
        (run.parent / name).rename(checkpoints / name)
    records = ev.evaluate_run(run)
    assert [record["metrics"]["benchmark/env_step"] for record in records] == [FINAL_STEPS, *CURVE_STEPS]
    assert records[0]["reportable"] is True


def test_the_final_checkpoint_scored_by_name_is_not_reportable(run, fakes, clean_state):
    # catches: deciding by the checkpoint alone, so that --checkpoint gives a second reportable score
    (record,) = ev.evaluate_run(run, only=FINAL)
    assert record["reportable"] is False and record["not_reportable_because"]
    assert result_files(run) == sorted(file_pair("midrun", FINAL, clean_state.sha))


# --- section 5: W&B ---------------------------------------------------------------------------------------------------


def assert_final_score_is_in_wandb(fakes, run: Path, sha: str) -> None:
    final = json.loads((checkpoints_of(run) / file_pair("benchmark", FINAL, sha)[0]).read_text())
    (row,) = [row for row in fakes.wandb.run.logged if any(key.startswith("benchmark/") for key in row)]
    assert {key: row.get(key) for key in final["metrics"]} == final["metrics"]
    assert fakes.wandb.run.summary == {**final["provenance"], "benchmark/reportable": True}


def test_wandb_gets_the_final_score_right_after_its_episode_and_the_curve_ascending_after_the_last_one(
    run, fakes, trained, clean_state
):
    # catches: the curve under benchmark/* (its last point would replace the final score), the curve in scoring order or
    # without the final checkpoint, all scores logged at the end, a new W&B run, W&B reached only after the episodes
    ev.main(["--run-dir", str(run), "--wandb"])

    assert fakes.events[:6] == ["genesis", "env", "wandb.init", "floor", "rollout", "log"]
    assert fakes.events[6:] == ["rollout"] * 3 + ["log"] * 4
    (init,) = fakes.wandb.init_calls
    assert {key: init.get(key) for key in ("id", "project", "entity", "resume")} == {**WANDB_RUN, "resume": "must"}
    assert_final_score_is_in_wandb(fakes, run, clean_state.sha)
    curve = fakes.wandb.run.logged[1:]
    assert {key.split("/")[0] for row in curve for key in row} == {"benchmark_curve"}
    assert [row["benchmark_curve/env_step"] for row in curve] == [*CURVE_STEPS, FINAL_STEPS]
    expected = [expected_mean_add(trained, name) for name in (*map(step_name, CURVE_STEPS), FINAL)]
    assert [row["benchmark_curve/mean_add"] for row in curve] == pytest.approx(expected, abs=1e-7)
    assert fakes.wandb.run.finish_calls == 1


def test_an_error_in_the_second_episode_leaves_the_final_score_and_its_summary_in_wandb(run, fakes, clean_state):
    # catches: the summary written only at the end, the final score logged with the curve
    fakes.fail_at_rollout = 1
    with pytest.raises(RuntimeError, match="the simulator died"):
        ev.main(["--run-dir", str(run), "--wandb"])
    assert_final_score_is_in_wandb(fakes, run, clean_state.sha)
    assert len(fakes.wandb.run.logged) == 1


def test_a_wandb_failure_stops_the_evaluation_before_an_episode_or_file(run, fakes, monkeypatch):
    # catches: scoring first, so that the files exist, W&B lacks the scores and a second try is refused
    def unreachable(*args, **kwargs):
        raise RuntimeError("W&B is unreachable")

    monkeypatch.setattr(fakes.wandb, "init", unreachable)
    with pytest.raises(RuntimeError, match="unreachable"):
        ev.main(["--run-dir", str(run), "--wandb"])
    assert "floor" not in fakes.events and "rollout" not in fakes.events
    assert result_files(run) == []


@pytest.mark.parametrize("other", [["--diagnostic"], ["--checkpoint", step_name(8)]], ids=lambda other: other[0])
def test_wandb_is_refused_for_scores_that_are_not_reported(run, fakes, other):
    # catches: a diagnostic or mid-run number in the run's W&B history
    files_before = files(run)
    with pytest.raises((SystemExit, ValueError)) as refused:
        ev.main(["--run-dir", str(run), "--wandb", *other])
    assert getattr(refused.value, "code", None) != 0
    keywords: dict[str, Any] = {"diagnostic": True} if other[0] == "--diagnostic" else {"only": step_name(8)}
    with pytest.raises(ValueError, match="(?i)wandb|W&B"):
        ev.evaluate_run(run, wandb_run=dict(WANDB_RUN), **keywords)
    assert_nothing_happened(fakes, run, files_before)


def test_wandb_for_a_run_without_a_recorded_wandb_run_is_refused_before_genesis(run, fakes):
    # catches: a new W&B run for a run that trained offline
    (run / "wandb_run.json").unlink()
    files_before = files(run)
    with pytest.raises(FileNotFoundError, match=r"wandb_run\.json"):
        ev.main(["--run-dir", str(run), "--wandb"])
    assert_nothing_happened(fakes, run, files_before)


# --- section 4: provenance --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("changes", [True, False], ids=["dirty", "clean"])
def test_the_provenance_names_the_commit_of_every_repo_and_keeps_its_uncommitted_diff(tmp_path, git, changes):
    # catches: one repo's commit under another's name, a missing repo, dirty always false, a diff that is only flagged
    if changes:
        git.set_dirty(*REPO_DIRECTORIES)
    provenance.write_provenance(tmp_path, {"seed": RUN_SEED})
    repos = json.loads((tmp_path / "provenance.json").read_text())["repos"]
    for name, directory in REPO_DIRECTORIES.items():
        command = [REAL_GIT, "-C", str(directory), "rev-parse", "HEAD"]
        head = subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
        assert (repos[name]["commit"], repos[name]["dirty"]) == (head, changes), name
        diffs = [tmp_path / value for value in repos[name].values() if str(value).endswith(".patch")]
        assert ["an uncommitted line" in path.read_text() for path in diffs] == [True] * changes, name


def test_a_run_dir_that_was_used_before_is_refused_and_left_as_it_is(tmp_path, git):
    # catches: a second run in the directory replacing the record of the first, a diff file or provenance.json written
    # before the check
    provenance.write_provenance(tmp_path, {"seed": RUN_SEED})
    files_before = files(tmp_path)
    git.set_dirty("reppo")
    with pytest.raises(FileExistsError, match=r"config\.json"):
        provenance.write_provenance(tmp_path, {"seed": RUN_SEED + 1})
    assert files(tmp_path) == files_before


def test_the_config_and_the_returned_record_are_what_is_on_disk(tmp_path):
    # catches: a provenance.json that lacks what the returned record has, a config that is not written as it is
    config = {"seed": RUN_SEED, "checkpoint_dir": None, "env": {"clip": CLIP}, "hyperparameters": {"lr": 3e-4}}
    record = provenance.write_provenance(tmp_path, config)
    written = json.loads((tmp_path / "provenance.json").read_text())
    assert json.loads((tmp_path / "config.json").read_text()) == config
    assert written == json.loads(json.dumps(record, default=str))
    assert {"repos", "packages", "hardware", "precision"} <= written.keys()
    assert any("time" in key for key in written) and any("command" in key for key in written), written.keys()
    assert written["packages"]["jax"] == jax.__version__
    assert torch.__version__ in str(written["packages"]["torch"])


def _jax_highest():
    jax.config.update("jax_default_matmul_precision", "highest")


def _torch_float32_medium():
    torch.set_float32_matmul_precision("medium")


def _cudnn_tf32():
    torch.backends.cudnn.allow_tf32 = not torch.backends.cudnn.allow_tf32


@pytest.mark.parametrize(
    "change", [_jax_highest, _torch_float32_medium, _cudnn_tf32], ids=lambda change: change.__name__.strip("_")
)
def test_the_provenance_records_each_matmul_precision_setting(tmp_path, change):
    # catches: a setting left out (TF32 moved a trained policy's GPU score), or the defaults written down instead of
    # what is in effect. The CUDA matmul TF32 flag has no case: torch derives it from the float32 precision and refuses
    # to report a mix of the two.
    jax.config.update("jax_default_matmul_precision", None)
    torch.set_float32_matmul_precision("high")  # from here "medium" leaves the TF32 flag alone
    run_dirs = [tmp_path / name for name in ("default", "changed")]
    for run_dir in run_dirs:
        run_dir.mkdir()
    default = provenance.write_provenance(run_dirs[0], {})["precision"]
    change()
    assert provenance.write_provenance(run_dirs[1], {})["precision"] != default


def test_an_online_wandb_run_is_recorded_so_that_it_can_be_resumed(tmp_path):
    online = SimpleNamespace(**WANDB_RUN, name="a run", offline=False, disabled=False)
    provenance.write_wandb_run(tmp_path, online)
    assert json.loads((tmp_path / "wandb_run.json").read_text()) == WANDB_RUN
    assert provenance.read_wandb_run(tmp_path) == WANDB_RUN


@pytest.mark.parametrize("mode", ["offline", "disabled"])
def test_a_wandb_run_that_is_not_online_is_not_recorded(tmp_path, monkeypatch, mode):
    # With W&B's own run objects (neither mode reaches the network).
    # catches: recording an id that cannot be resumed, an attribute W&B's run does not have
    import wandb

    monkeypatch.chdir(tmp_path)
    wandb_run = wandb.init(mode=mode, project="test", dir=str(tmp_path))
    try:
        provenance.write_wandb_run(tmp_path, wandb_run)
    finally:
        wandb_run.finish()
    assert not (tmp_path / "wandb_run.json").exists()
    with pytest.raises(FileNotFoundError, match=r"wandb_run\.json"):
        provenance.read_wandb_run(tmp_path)


class RecordingTrainEnv(FakeTrainEnv):
    """Notes the files in the run directory when training first resets it."""

    def __init__(self) -> None:
        super().__init__()
        self.spec = saved_spec()
        self.files_at_reset: list[str] | None = None

    def reset(self, key, params=None):
        if self.files_at_reset is None:
            self.files_at_reset = [str(path.relative_to(Path.cwd())) for path in Path.cwd().rglob("*")]
        return super().reset(key, params)


def test_a_training_run_records_itself_before_training_and_its_directory_can_be_evaluated(
    tmp_path, monkeypatch, clean_state
):
    # The training command itself (hydra, the primary config) with the env and W&B replaced. The only test in which the
    # files that training writes meet the evaluation that reads them.
    # catches: config.json before the experiment overrides or the episode length are applied, provenance written after
    # training (a killed run has none, a running one cannot be evaluated), no final checkpoint, names or config keys
    # that the evaluation does not find
    env = RecordingTrainEnv()
    # Its install patches wandb for the whole process. Before wandb is replaced, because the logger
    # needs the real one to be imported.
    monkeypatch.setattr("dexhand_bench.wandb_logger.UniversalLogger.install", lambda **settings: None)
    fake_wandb = FakeWandb([])
    online: Any = FakeWandbRun()
    online.__dict__.update(WANDB_RUN, offline=False, disabled=False, name="a run")
    fake_wandb.run = online
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    monkeypatch.setattr(reppo, "wandb", fake_wandb)
    for module in (reppo, reppo_env):
        monkeypatch.setattr(module, "make_dexmachina_env", lambda *args, **kwargs: env, raising=False)
    run_dir = tmp_path / "run"
    hyperparameters = {
        "num_envs": NUM_ENVS, "num_steps": NUM_STEPS, "total_time_steps": FINAL_STEPS, "num_mini_batches": 2,
        "num_epochs": 1, "num_eval": 2, "num_bins": 11, "actor_hidden_dim": 16, "critic_hidden_dim": 16,
    }  # fmt: skip
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "reppo.py", f"--config-path={REPPO_CONFIG}", "--config-name=reppo_dexmachina",  # an import has no config path
        f"hydra.run.dir={run_dir}", "hydra.job.chdir=True",
        "hydra/job_logging=disabled", "hydra/hydra_logging=disabled", "diagnostic=true", f"seed={RUN_SEED}",
        f"env.device={CPU}", f"env.hand={HAND}", f"env.clip={CLIP}",
        "++experiment_overrides.hyperparameters.gamma=0.9",
        *(f"hyperparameters.{key}={value}" for key, value in hyperparameters.items()),
    ])  # fmt: skip

    reppo.main()

    before_training = env.files_at_reset
    assert before_training is not None
    for name in ("config.json", "provenance.json", "wandb_run.json", "checkpoints/env_spec.json"):
        assert name in before_training, f"{name} was not there when training started"
    assert "${" not in (run_dir / "config.json").read_text(), "config.json is not resolved"
    config = json.loads((run_dir / "config.json").read_text())
    used = config["hyperparameters"]
    assert used["gamma"] == 0.9, "config.json was written before the experiment overrides"
    assert used["max_episode_steps"] == EPISODE_LENGTH, "config.json was written before the episode length was synced"
    assert {key: used[key] for key in hyperparameters} == hyperparameters
    assert (config["seed"], config["diagnostic"]) == (RUN_SEED, True)
    saved = load_run_spec(checkpoints_of(run_dir))
    assert (saved.spec, saved.reward_overrides) == (saved_spec(), {})
    assert json.loads((run_dir / "wandb_run.json").read_text()) == WANDB_RUN
    names = {path.name for path in checkpoints_of(run_dir).glob("checkpoint_*")}
    assert names == {step_name(16), step_name(FINAL_STEPS), FINAL}

    final, last = (ev.load_checkpoint(checkpoints_of(run_dir) / name, used) for name in (FINAL, step_name(FINAL_STEPS)))
    assert final.env_steps == FINAL_STEPS
    np.testing.assert_array_equal(final.obs_mean, last.obs_mean)
    probe = torch.from_numpy(PROBE.copy())
    assert torch.equal(ev.deterministic_policy(final)(probe), ev.deterministic_policy(last)(probe))

    EvalFakes(monkeypatch)
    records = ev.evaluate_run(run_dir, diagnostic=True)
    assert [record["metrics"]["benchmark/env_step"] for record in records] == [FINAL_STEPS, 16]
    assert set(file_pair("diagnostic", FINAL, clean_state.sha)) < set(result_files(run_dir))


# --- on the simulator -------------------------------------------------------------------------------------------------


@pytest.mark.sim
def test_a_run_is_scored_on_the_real_eval_env_as_the_trainers_own_policy_scores(
    genesis_cpu, isolated_hand_cfgs, tmp_path, monkeypatch, clean_state
):
    # The fakes fix what an env looks like to the script; only the real one shows that the policy's observations and
    # actions fit it, that the rebuilt env is the benchmark's eval env and that Genesis is set up for it.
    # catches: another observation entry or action size, a floor or policy scored on another env or spec, scores that
    # do not belong to the saved trajectory
    monkeypatch.setattr(reppo_env, "_GENESIS_INITIALIZED", True, raising=False)  # by genesis_cpu
    cfg = reppo_config()
    states = train(cfg, FakeTrainEnv(REAL_OBS_DIM, REAL_ACTION_DIM))
    states = {name: states[name] for name in (FINAL, step_name(8))}
    run_dir = tmp_path / "run"
    write_run(run_dir, states, cfg)

    spec = saved_spec()
    reference_env: Any = make_eval_env(spec, CPU)
    assert (reference_env.obs_dim, reference_env.action_dim) == (REAL_OBS_DIM, REAL_ACTION_DIM)
    expected_floor = shared_evaluation.zero_action_floor(reference_env, spec.hand, spec.clip)

    hyperparameters = dataclasses.asdict(cfg)
    policy = ev.deterministic_policy(ev.load_checkpoint(checkpoints_of(run_dir) / FINAL, hyperparameters))
    largest_difference = 0.0

    def compared_policy(observations):
        # A rounding difference in an action grows in the contacts, so the two policies are compared on the same real
        # observations and only the script's drives the env.
        nonlocal largest_difference
        actions = policy(observations)
        trainers = training_path_actions(states[FINAL], observations.numpy())
        largest_difference = max(largest_difference, float(np.abs(actions.numpy() - trainers).max()))
        return actions

    expected = score(
        shared_evaluation.rollout_episode(
            reference_env, compared_policy, spec.hand, spec.clip, task_hash(spec), clean_state.sha
        )
    )
    assert largest_difference < 1e-5, "the script's policy is not the trainer's on the real observations"

    final, curve = ev.evaluate_run(run_dir)

    assert (final["reportable"], curve["reportable"]) == (True, False)
    assert final["metrics"]["benchmark/floor/auc_add"] == expected_floor.auc_add
    assert final["metrics"]["benchmark/auc_add"] == expected.auc_add
    assert final["metrics"]["benchmark/mean_add"] == expected.mean_add
    assert expected.mean_add != pytest.approx(expected_floor.mean_add, abs=2e-3), "the policy acts like zero actions"
    for record, name, prefix in ((final, FINAL, "benchmark"), (curve, step_name(8), "curve")):
        rescored = score(load_trajectory(checkpoints_of(run_dir) / file_pair(prefix, name, clean_state.sha)[1]))
        assert record["metrics"]["benchmark/auc_add"] == rescored.auc_add
        assert record["metrics"]["benchmark/mean_add"] == rescored.mean_add
