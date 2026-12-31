"""The replay renderer: frame states and refusals (no simulator), replay fidelity and a render smoke (sim)."""

import ctypes
import os
import subprocess
import sys
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import torch

from conftest import isolate_hand_cfgs

pytest.importorskip("dexmachina.envs.factory", reason="needs genesis and dexmachina")
# Not importorskip: a missing renderer module must fail these tests, not skip them.
import dexmachina.eval.render_trajectory as renderer  # noqa: E402  (after the skip: needs dexmachina)
from dexmachina.envs.add_metric import ADD_PARTS  # noqa: E402
from dexmachina.envs.base_env import BaseEnv  # noqa: E402
from dexmachina.envs.benchmark_task import BENCHMARK_CLIPS, RunChoices, benchmark_spec  # noqa: E402
from dexmachina.envs.evaluation import NEVER_NAN, NOT_STORED, Trajectory, rollout_episode, save_trajectory  # noqa: E402
from dexmachina.envs.factory import make_eval_env, task_hash  # noqa: E402
from dexmachina.envs.run_spec import RunSpec, current_dexmachina_state, save_run_spec  # noqa: E402
from dexmachina.envs.spec import EnvSpec  # noqa: E402

FloatArray = npt.NDArray[np.float64]

HAND = "allegro_hand"
CLIP = BENCHMARK_CLIPS[0]
CPU = "cpu"
POLICY_SEED = 7
POSE_TOLERANCE = 1e-5
TRAINING_NUM_ENVS = 2
TRAINING_RAND_INIT_RATIO = 0.3
CM = 100.0
# Two envs and different DoF counts per hand, so a swapped env index or swapped hands shows up.
STEPS, ENVS, LEFT_DOFS, RIGHT_DOFS, JOINTS = 6, 2, 4, 5, 1
SMOKE_STEPS = 4
NAN_STEP = 2
CAMERA_SIDE = 500
# Mean absolute pixel difference (of 255): the demo panel must differ from the policy panel by more than
# MIN_PANEL_DIFF, and two NaN frames (the same frozen state) by less than MAX_REPEAT_DIFF.
# Measured here (CPU, allegro box): panels 1.63, repeated NaN frames 0.025 (H.264 noise): a margin of 3x or more.
MIN_PANEL_DIFF = 0.5
MAX_REPEAT_DIFF = 1.0


def _spec(**changes: Any) -> EnvSpec:
    """The benchmark task as a training run builds it (two envs, randomised start), with the eval settings off."""
    spec = benchmark_spec(RunChoices(hand=HAND, clip=CLIP, seed=0, num_envs=TRAINING_NUM_ENVS))
    return replace(spec, use_rand=True, rand_init_ratio=TRAINING_RAND_INIT_RATIO, **changes)


def _run_spec(spec: EnvSpec | None = None) -> RunSpec:
    state = current_dexmachina_state()
    return RunSpec(spec or _spec(), {}, state.sha, state.dirty, state.diff_sha256)


def _values(shape: tuple[int, ...], base: float) -> FloatArray:
    """Distinct per step, env and entry: no two cells of the array are equal."""
    steps, envs, *entries = shape
    per_axis = (1,) * len(entries)
    step = np.arange(steps).reshape(steps, 1, *per_axis)
    env = np.arange(envs).reshape(1, envs, *per_axis)
    entry = np.arange(int(np.prod(entries))).reshape(1, 1, *entries)
    return base + step + 100.0 * env + entry / 100


def _trajectory(nan_from: tuple[int, ...] = (NEVER_NAN, NEVER_NAN), **changes: Any) -> Trajectory:
    """A hand-made 2-env trajectory of the spec's hand and clip, with a matching task hash."""
    spec = _spec()
    add = _values((STEPS, ENVS, len(ADD_PARTS)), 0.0) / 1000.0
    for env, first in enumerate(nan_from):
        if first != NEVER_NAN:
            add[first:, env] = np.nan
    trajectory = Trajectory(
        hand=spec.hand, clip=spec.clip, spec_hash=task_hash(spec), dexmachina_sha=current_dexmachina_state().sha,
        object_root_pos=_values((STEPS, ENVS, 3), 1.0), object_root_quat=_values((STEPS, ENVS, 4), 2.0),
        object_joint_pos=_values((STEPS, ENVS, JOINTS), 3.0), left_hand_dof_pos=_values((STEPS, ENVS, LEFT_DOFS), 4.0),
        right_hand_dof_pos=_values((STEPS, ENVS, RIGHT_DOFS), -5.0), add=add,
        dropped=np.zeros((STEPS, ENVS), dtype=bool),
        demo_frame=(np.arange(STEPS)[:, None] * 3 + 10 * np.arange(ENVS)[None, :]).astype(np.int64),
        nan_from=np.array(nan_from, dtype=np.int64),
    )  # fmt: skip
    for env, first in enumerate(nan_from):
        if first != NEVER_NAN:
            for name in (
                "object_root_pos",
                "object_root_quat",
                "object_joint_pos",
                "left_hand_dof_pos",
                "right_hand_dof_pos",
            ):
                getattr(trajectory, name)[first:, env] = np.nan
    return replace(trajectory, **changes)


# --- frame_states (no simulator) ---


def test_each_frame_state_is_the_recorded_state_of_that_step_and_of_the_chosen_env() -> None:
    trajectory = _trajectory()
    frames = renderer.frame_states(trajectory, 1)
    assert len(frames) == STEPS
    for t, frame in enumerate(frames):
        np.testing.assert_array_equal(frame.object_root_pos, trajectory.object_root_pos[t, 1], err_msg=f"pos {t}")
        np.testing.assert_array_equal(frame.object_root_quat, trajectory.object_root_quat[t, 1], err_msg=f"quat {t}")
        np.testing.assert_array_equal(frame.object_joint_pos, trajectory.object_joint_pos[t, 1], err_msg=f"joint {t}")
        np.testing.assert_array_equal(frame.left_hand_dof_pos, trajectory.left_hand_dof_pos[t, 1], err_msg=f"left {t}")
        np.testing.assert_array_equal(
            frame.right_hand_dof_pos, trajectory.right_hand_dof_pos[t, 1], err_msg=f"right {t}"
        )
        assert frame.nan_since is None
    # env 0 must not be what comes out for env 1 (an implementation that ignores env_index)
    assert not np.array_equal(frames[0].object_root_pos, trajectory.object_root_pos[0, 0])


def test_a_frame_state_carries_the_steps_demo_frame_and_dropped_flag() -> None:
    trajectory = _trajectory()
    trajectory.dropped[3, 1] = True
    frames = renderer.frame_states(trajectory, 1)
    assert [f.demo_frame for f in frames] == trajectory.demo_frame[:, 1].tolist()
    assert [f.dropped for f in frames] == [False, False, False, True, False, False]


def test_the_mean_add_of_a_frame_is_the_mean_over_the_parts_in_centimetres() -> None:
    trajectory = _trajectory()
    trajectory.add[2, 0] = [0.010, 0.030]
    trajectory.add[3, 0] = [0.010, 0.050]  # a sum or a max instead of the mean gives another number
    frames = renderer.frame_states(trajectory, 0)
    assert frames[2].add_mean_cm == pytest.approx(2.0)
    assert frames[3].add_mean_cm == pytest.approx(3.0)


def test_from_nan_from_on_the_frames_repeat_the_last_finite_state_and_name_the_nan_step() -> None:
    trajectory = _trajectory(nan_from=(NEVER_NAN, 3))
    frames = renderer.frame_states(trajectory, 1)
    assert [f.nan_since for f in frames] == [None, None, None, 3, 3, 3]
    last_finite = frames[2]
    for t in (3, 4, 5):
        for name in (
            "object_root_pos",
            "object_root_quat",
            "object_joint_pos",
            "left_hand_dof_pos",
            "right_hand_dof_pos",
        ):
            np.testing.assert_array_equal(getattr(frames[t], name), getattr(last_finite, name), err_msg=f"{name} {t}")
        assert np.isnan(frames[t].add_mean_cm), f"add in NaN frame {t}"
        assert frames[t].demo_frame == trajectory.demo_frame[t, 1], f"demo frame in NaN frame {t}"
    assert not np.isnan(frames[2].add_mean_cm)
    # the other env is untouched by env 1's NaN
    assert all(f.nan_since is None for f in renderer.frame_states(trajectory, 0))


def test_a_trajectory_that_is_nan_from_step_one_shows_step_zero_for_every_later_frame() -> None:
    trajectory = _trajectory(nan_from=(1, NEVER_NAN))
    frames = renderer.frame_states(trajectory, 0)
    assert frames[0].nan_since is None
    for t in range(1, STEPS):
        assert frames[t].nan_since == 1
        np.testing.assert_array_equal(frames[t].left_hand_dof_pos, trajectory.left_hand_dof_pos[0, 0])


def test_a_trajectory_that_is_nan_from_step_zero_is_refused_as_there_is_nothing_to_show() -> None:
    with pytest.raises(ValueError):
        renderer.frame_states(_trajectory(nan_from=(0, NEVER_NAN)), 0)
    assert len(renderer.frame_states(_trajectory(nan_from=(0, NEVER_NAN)), 1)) == STEPS  # the other env is fine


@pytest.mark.parametrize("env_index", [-1, ENVS, ENVS + 5])
def test_an_env_index_outside_the_trajectorys_envs_is_refused_by_frame_states(env_index: int) -> None:
    # -1 would silently be the last env with numpy indexing
    with pytest.raises(ValueError):
        renderer.frame_states(_trajectory(), env_index)


# --- check_replayable (no simulator) ---


@pytest.fixture
def linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")


def test_a_matching_trajectory_and_run_spec_are_replayable_without_a_warning(linux: None, tmp_path: Path) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        renderer.check_replayable(_trajectory(), _run_spec(), tmp_path / "out.mp4", env_index=1)
    assert not (tmp_path / "out.mp4").exists()


def test_a_trajectory_that_was_never_stored_with_a_spec_hash_is_refused(linux: None, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        renderer.check_replayable(_trajectory(spec_hash=NOT_STORED), _run_spec(), tmp_path / "out.mp4", env_index=0)


def test_a_run_spec_of_another_task_is_refused_even_when_hand_and_clip_agree(linux: None, tmp_path: Path) -> None:
    other = _run_spec(_spec(action_mode="kinematic"))
    assert task_hash(other.spec) != task_hash(_spec())
    with pytest.raises(ValueError):
        renderer.check_replayable(_trajectory(), other, tmp_path / "out.mp4", env_index=0)


@pytest.mark.parametrize("name", ["hand", "clip"])
def test_a_trajectory_of_another_hand_or_clip_is_refused_even_when_the_hash_agrees(
    linux: None, tmp_path: Path, name: str
) -> None:
    with pytest.raises(ValueError):
        renderer.check_replayable(_trajectory(**{name: "other"}), _run_spec(), tmp_path / "out.mp4", env_index=0)


@pytest.mark.parametrize("env_index", [-1, ENVS])
def test_an_env_index_outside_the_envs_is_refused_by_check_replayable(
    linux: None, tmp_path: Path, env_index: int
) -> None:
    with pytest.raises(ValueError):
        renderer.check_replayable(_trajectory(), _run_spec(), tmp_path / "out.mp4", env_index=env_index)


def test_an_existing_output_is_refused_and_left_untouched(linux: None, tmp_path: Path) -> None:
    output = tmp_path / "out.mp4"
    output.write_bytes(b"earlier video")
    with pytest.raises(FileExistsError):
        renderer.check_replayable(_trajectory(), _run_spec(), output, env_index=0)
    assert output.read_bytes() == b"earlier video"


def test_macos_is_refused_up_front(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(RuntimeError):
        renderer.check_replayable(_trajectory(), _run_spec(), tmp_path / "out.mp4", env_index=0)


def test_another_dexmachina_commit_is_only_a_warning(linux: None, tmp_path: Path) -> None:
    trajectory = _trajectory(dexmachina_sha="0" * 40)
    with pytest.warns(UserWarning):
        renderer.check_replayable(trajectory, _run_spec(), tmp_path / "out.mp4", env_index=0)


@pytest.mark.parametrize("name", ["out.avi", "out", "out.mp4.tmp"])
def test_an_output_that_is_not_an_mp4_path_is_refused_and_nothing_is_created(
    linux: None, tmp_path: Path, name: str
) -> None:
    with pytest.raises(ValueError):
        renderer.check_replayable(_trajectory(), _run_spec(), tmp_path / name, env_index=0)
    assert list(tmp_path.iterdir()) == []


def test_an_output_in_a_missing_directory_is_refused_and_the_directory_is_not_created(
    linux: None, tmp_path: Path
) -> None:
    with pytest.raises(ValueError):
        renderer.check_replayable(_trajectory(), _run_spec(), tmp_path / "missing" / "out.mp4", env_index=0)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("fps", [0, -1])
def test_a_non_positive_fps_is_refused_before_any_env_is_built(
    linux: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fps: int
) -> None:
    def fail_build(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("an env was built before the fps was checked")

    monkeypatch.setattr(renderer, "build_render_env", fail_build)  # the slow build: nothing may reach it
    with pytest.raises(ValueError):
        renderer.render_trajectory(_trajectory(), _run_spec(), tmp_path / "out.mp4", fps=fps)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(sys.platform == "darwin", reason="the renderer refuses macOS before it looks at the output")
def test_the_cli_writes_next_to_the_trajectory_by_default_and_refuses_an_existing_video(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    save_run_spec(run_dir, _spec(), {})
    trajectory_path = tmp_path / "eval.npz"
    save_trajectory(trajectory_path, _trajectory())
    default_output = tmp_path / "eval.mp4"
    default_output.write_bytes(b"earlier video")
    completed = subprocess.run(
        [sys.executable, "-m", "dexmachina.eval.render_trajectory", "--trajectory", str(trajectory_path),
         "--run-dir", str(run_dir)],
        capture_output=True, text=True, timeout=600,
    )  # fmt: skip
    assert completed.returncode != 0
    assert str(default_output) in completed.stdout + completed.stderr, "the default output is <trajectory stem>.mp4"
    assert default_output.read_bytes() == b"earlier video"


# --- simulator ---


@dataclass
class Recorded:
    """One eval episode and, for every step but the last (its state is overwritten by the reset), the world poses."""

    env: BaseEnv  # camera-less: the set_*_state tests replay into it, so they run where Genesis cannot render
    trajectory: Trajectory
    left_links: list[FloatArray]
    right_links: list[FloatArray]
    object_pos: list[FloatArray]
    object_quat: list[FloatArray]


def _numpy(tensor: Any) -> FloatArray:
    return tensor.detach().cpu().numpy().astype(np.float64)


@pytest.fixture(scope="module")
def isolated_cfgs(genesis_cpu: None) -> Iterator[None]:
    """Every env build of this module extends the hand configs in place, so all of them get copies."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        isolate_hand_cfgs(monkeypatch)
        yield


@pytest.fixture(scope="module")
def recorded(isolated_cfgs: None) -> Recorded:
    spec = _spec()
    env = make_eval_env(spec, CPU)
    generator = torch.Generator(device=env.device).manual_seed(POLICY_SEED)
    seen: dict[str, list[FloatArray]] = {k: [] for k in ("left", "right", "pos", "quat")}
    calls = [0]

    def actions(_observation: torch.Tensor) -> torch.Tensor:
        # Call t + 1 sees the env after step t; call 0 sees the reset state, which no frame shows.
        if calls[0] > 0:
            seen["left"].append(_numpy(env.robots["left"].entity.get_links_pos()))
            seen["right"].append(_numpy(env.robots["right"].entity.get_links_pos()))
            assert env.object is not None
            seen["pos"].append(_numpy(env.object.entity.get_pos()))
            seen["quat"].append(_numpy(env.object.entity.get_quat()))
        calls[0] += 1
        return torch.rand((env.num_envs, env.action_dim), generator=generator, device=env.device) * 2.0 - 1.0

    trajectory = rollout_episode(env, actions, spec.hand, spec.clip, task_hash(spec), current_dexmachina_state().sha)
    return Recorded(env, trajectory, seen["left"], seen["right"], seen["pos"], seen["quat"])


@pytest.fixture(scope="module")
def replay_env(recorded: Recorded) -> BaseEnv:
    return recorded.env


@pytest.fixture(scope="module")
def render_env(isolated_cfgs: None, offscreen_gl: None) -> BaseEnv:
    """Has a camera, so building it renders once (needs an offscreen GL context)."""
    return renderer.build_render_env(_run_spec())


def _assert_same_rotation(actual: FloatArray, expected: FloatArray, what: str) -> None:
    """q and -q are one rotation, and Genesis reads back either sign."""
    a, e = actual.reshape(-1), expected.reshape(-1)
    assert min(np.abs(a - e).max(), np.abs(a + e).max()) <= POSE_TOLERANCE, f"{what}: {a} vs {e}"


def _link_poses(env: BaseEnv) -> tuple[FloatArray, FloatArray]:
    return _numpy(env.robots["left"].entity.get_links_pos()), _numpy(env.robots["right"].entity.get_links_pos())


@pytest.mark.sim
def test_the_render_env_is_one_unassisted_unrandomised_env_whatever_the_training_spec_said(render_env: BaseEnv) -> None:
    assert render_env.num_envs == 1
    assert render_env.rand_init_ratio == 0.0
    assert render_env.object is not None and not render_env.object.actuated


@pytest.mark.sim
def test_replaying_the_recorded_states_reproduces_the_hand_links_and_the_object_pose_of_every_step(
    recorded: Recorded, replay_env: BaseEnv
) -> None:
    frames = renderer.frame_states(recorded.trajectory, 0)
    assert len(recorded.left_links) == len(frames) - 1
    scene_time = replay_env.scene.t
    for t, expected in enumerate(
        zip(recorded.left_links, recorded.right_links, recorded.object_pos, recorded.object_quat)
    ):
        renderer.set_frame_state(replay_env, frames[t])
        left, right = _link_poses(replay_env)
        assert replay_env.object is not None
        got = (left, right, _numpy(replay_env.object.entity.get_pos()), _numpy(replay_env.object.entity.get_quat()))
        for name, g, e in zip(("left links", "right links", "object pos"), got, expected):
            np.testing.assert_allclose(g, e, atol=POSE_TOLERANCE, err_msg=f"{name} of frame {t}")
        _assert_same_rotation(got[3], expected[3], f"object quat of frame {t}")
    assert replay_env.scene.t == scene_time, "set_frame_state must not step the physics"
    # the check has teeth only if the hands and the object actually move over the episode
    assert np.ptp(np.stack(recorded.left_links), axis=0).max() > 1e-2
    assert np.ptp(np.stack(recorded.right_links), axis=0).max() > 1e-2


@pytest.mark.sim
def test_hand_dofs_set_in_the_wrong_order_move_the_links_so_the_replay_check_would_catch_them(
    recorded: Recorded, replay_env: BaseEnv
) -> None:
    frames = renderer.frame_states(recorded.trajectory, 0)
    t = len(frames) // 2
    for side, links in (("left", recorded.left_links), ("right", recorded.right_links)):
        field = f"{side}_hand_dof_pos"
        reversed_state = replace(frames[t], **{field: getattr(frames[t], field)[::-1].copy()})
        renderer.set_frame_state(replay_env, reversed_state)
        got = _link_poses(replay_env)[0 if side == "left" else 1]
        assert np.abs(got - links[t]).max() > 10 * POSE_TOLERANCE, f"reversed {side} DoFs went unnoticed"


@pytest.mark.sim
def test_set_frame_state_zeroes_the_velocity_of_both_hands(recorded: Recorded, replay_env: BaseEnv) -> None:
    frame = renderer.frame_states(recorded.trajectory, 0)[10]
    for side in ("left", "right"):
        entity = replay_env.robots[side].entity
        entity.set_dofs_velocity(torch.ones_like(entity.get_dofs_velocity()))
    renderer.set_frame_state(replay_env, frame)
    for side in ("left", "right"):
        np.testing.assert_array_equal(_numpy(replay_env.robots[side].entity.get_dofs_velocity()), 0.0, err_msg=side)


@pytest.mark.sim
@pytest.mark.parametrize("field", ["left_hand_dof_pos", "right_hand_dof_pos"])
def test_set_frame_state_refuses_a_hand_with_another_dof_count_than_the_entity(
    recorded: Recorded, replay_env: BaseEnv, field: str
) -> None:
    frame = renderer.frame_states(recorded.trajectory, 0)[0]
    bad = replace(frame, **{field: np.append(getattr(frame, field), 0.0)})
    with pytest.raises(ValueError):
        renderer.set_frame_state(replay_env, bad)


@pytest.mark.sim
@pytest.mark.parametrize("demo_frame", [0, 57, 150])
def test_the_demo_state_is_the_demo_object_and_the_retargeted_hand_joints_of_that_frame(
    replay_env: BaseEnv, demo_frame: int
) -> None:
    assert replay_env.object is not None and replay_env.object.demo_states is not None
    renderer.set_demo_state(replay_env, demo_frame)
    demo = _numpy(replay_env.object.demo_states[demo_frame])
    np.testing.assert_allclose(_numpy(replay_env.object.entity.get_pos()).reshape(-1), demo[:3], atol=POSE_TOLERANCE)
    _assert_same_rotation(
        _numpy(replay_env.object.entity.get_quat()), demo[3:7], f"object quat at demo frame {demo_frame}"
    )
    joint = _numpy(replay_env.object.entity.get_dofs_position(replay_env.object.dof_idxs)).reshape(-1)
    np.testing.assert_allclose(joint, demo[7:8], atol=POSE_TOLERANCE)
    for side in ("left", "right"):
        robot = replay_env.robots[side]
        np.testing.assert_allclose(
            _numpy(robot.entity.get_dofs_position()).reshape(-1), _numpy(robot.residual_qpos[demo_frame]),
            atol=POSE_TOLERANCE, err_msg=f"{side} hand at demo frame {demo_frame}",
        )  # fmt: skip


@pytest.mark.sim
def test_set_demo_state_refuses_retargeted_joints_of_another_width_than_the_hand(
    replay_env: BaseEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    robot = replay_env.robots["right"]
    monkeypatch.setattr(robot, "residual_qpos", robot.residual_qpos[:, :-1])
    with pytest.raises(ValueError):
        renderer.set_demo_state(replay_env, 5)


@pytest.fixture(scope="module")
def offscreen_gl(genesis_cpu: None) -> None:
    """Skips the camera tests where Genesis' rasterizer cannot get an offscreen GL context (e.g. CI without EGL).

    Probes what `genesis/vis/rasterizer.py` does on Linux: pyrender's EGL platform on device EGL_DEVICE_ID.
    """

    def skip(error: BaseException) -> None:
        pytest.skip(
            f"Genesis cannot get an offscreen EGL context on this machine, so nothing can be rendered: {error!r}"
        )

    # Without libEGL, PyOpenGL's loader returns None on Linux instead of raising, and importing egl then fails with an
    # AttributeError on None. PyOpenGL's EGL platform (OpenGL/platform/egl.py) loads libEGL with this same call.
    from OpenGL.platform import ctypesloader

    try:
        library = ctypesloader.loadLibrary(ctypes.cdll, "EGL")
    except OSError as error:  # what the loader does on macOS
        skip(error)
    if library is None:
        skip(OSError("PyOpenGL cannot load libEGL (no libEGL.so or libEGL.so.<n> on the library path)"))
    try:
        from genesis.ext.pyrender.platforms import egl
        from OpenGL.error import Error as OpenGLError
    except (ImportError, RuntimeError) as error:  # RuntimeError: egl.py raises it when PyOpenGL has no EGL plugin
        skip(error)
    try:
        device = egl.get_device_by_index(int(os.environ.get("EGL_DEVICE_ID", "0")))
    except ValueError as error:  # an index beyond the devices EGL lists
        skip(error)
    platform = egl.EGLPlatform(CAMERA_SIDE, CAMERA_SIDE, device=device)
    try:
        platform.init_context()
    except (AssertionError, OpenGLError) as error:  # eglInitialize/eglChooseConfig asserts; EGL calls raise OpenGLError
        skip(error)
    platform.delete_context()


def _read_video(path: Path) -> tuple[list[npt.NDArray[np.uint8]], float]:
    import imageio

    reader = imageio.get_reader(str(path))
    try:
        return [np.asarray(frame) for frame in reader], float(reader.get_meta_data()["fps"])
    finally:
        reader.close()


def _sliced(trajectory: Trajectory, nan_from: int | None = None) -> Trajectory:
    """The first SMOKE_STEPS steps; with `nan_from` the states from that step on are NaN, as the recorder stores."""
    arrays = {
        name: getattr(trajectory, name)[:SMOKE_STEPS].copy()
        for name in ("object_root_pos", "object_root_quat", "object_joint_pos", "left_hand_dof_pos",
                     "right_hand_dof_pos", "add", "dropped", "demo_frame")
    }  # fmt: skip
    short = replace(trajectory, **arrays)
    if nan_from is None:
        return short
    for name in (
        "object_root_pos",
        "object_root_quat",
        "object_joint_pos",
        "left_hand_dof_pos",
        "right_hand_dof_pos",
        "add",
    ):
        getattr(short, name)[nan_from:] = np.nan
    return replace(short, nan_from=np.array([nan_from]))


@pytest.mark.sim
def test_the_video_has_one_frame_per_step_at_the_real_time_fps_and_twice_the_width_with_the_demo_panel(
    recorded: Recorded, isolated_cfgs: None, offscreen_gl: None, tmp_path: Path
) -> None:
    output = renderer.render_trajectory(_sliced(recorded.trajectory), _run_spec(), tmp_path / "demo.mp4")
    assert output == tmp_path / "demo.mp4"
    assert [p.name for p in tmp_path.iterdir()] == ["demo.mp4"], "writes only the mp4"
    frames, fps = _read_video(output)
    assert len(frames) == SMOKE_STEPS
    assert fps == pytest.approx(60.0)  # round(1 / env.dt)
    height, width = frames[0].shape[:2]
    # exact: a macro block size above renderer.MACRO_BLOCK_SIZE would pad the frames
    assert (height, width) == (CAMERA_SIDE, 2 * CAMERA_SIDE), "policy and demo panel side by side"
    # the demo panel shows another state than the policy panel
    left, right = frames[1][:, : width // 2].astype(float), frames[1][:, width // 2 :].astype(float)
    assert np.abs(left - right).mean() > MIN_PANEL_DIFF


@pytest.mark.sim
def test_without_demo_and_text_the_video_has_the_camera_width_the_given_fps_and_nan_frames_repeat_the_last_finite_one(
    recorded: Recorded, isolated_cfgs: None, offscreen_gl: None, tmp_path: Path
) -> None:
    trajectory = _sliced(recorded.trajectory, nan_from=NAN_STEP)
    output = renderer.render_trajectory(
        trajectory, _run_spec(), tmp_path / "plain.mp4", show_demo=False, show_text=False, fps=30
    )
    frames, fps = _read_video(output)
    assert len(frames) == SMOKE_STEPS
    assert fps == pytest.approx(30.0)
    assert frames[0].shape[:2] == (CAMERA_SIDE, CAMERA_SIDE)
    # NaN states reaching the scene would show as a different (or broken) picture; the marker, if any, is the same
    # in both NaN frames
    assert np.abs(frames[2].astype(float) - frames[3].astype(float)).mean() < MAX_REPEAT_DIFF
    assert frames[3].std() > 1.0, "the NaN frames are not blank"  # measured 29


@pytest.mark.sim
def test_a_render_that_fails_after_the_video_was_opened_removes_the_partial_file_and_raises_the_original_error(
    recorded: Recorded, isolated_cfgs: None, offscreen_gl: None, tmp_path: Path
) -> None:
    short = _sliced(recorded.trajectory)
    # one DoF too few: set_frame_state raises at frame 0, after the env is built and the writer is open
    broken = replace(short, left_hand_dof_pos=short.left_hand_dof_pos[..., :-1])
    output = tmp_path / "broken.mp4"
    with pytest.raises(ValueError):
        renderer.render_trajectory(broken, _run_spec(), output)
    assert not output.exists(), "a partial video was left behind"


@pytest.mark.sim
def test_a_render_that_fails_after_frames_were_written_removes_the_partial_file_and_raises_the_original_error(
    recorded: Recorded, isolated_cfgs: None, offscreen_gl: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_frame_state = renderer.set_frame_state
    calls: list[int] = []

    def fails_on_the_third_frame(env: BaseEnv, state: Any) -> None:
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("injected failure")
        set_frame_state(env, state)

    monkeypatch.setattr(renderer, "set_frame_state", fails_on_the_third_frame)  # failure after frames were written
    output = tmp_path / "interrupted.mp4"
    with pytest.raises(RuntimeError, match="injected failure"):
        renderer.render_trajectory(_sliced(recorded.trajectory), _run_spec(), output)
    assert not output.exists(), "a partial video was left behind"
