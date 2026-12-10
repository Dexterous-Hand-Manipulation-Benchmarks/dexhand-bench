"""The eval scorer (synthetic ADD values) and recorder (hand-made step records); no simulator, no env."""

from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

pytest.importorskip("dexmachina.envs.evaluation", reason="needs genesis and dexmachina")
import dexmachina.envs.evaluation as evaluation  # noqa: E402
from dexmachina.envs.add_metric import ADD_PARTS, ADDMetric  # noqa: E402  (after the skip: needs dexmachina)
from dexmachina.envs.evaluation import (  # noqa: E402
    NEVER_NAN,
    PART_AGGREGATIONS,
    BenchmarkEvaluation,
    EvalRecorder,
    EvalScore,
    StepRecord,
    Trajectory,
    checked_dexmachina_state,
    load_trajectory,
    paired_demo_frame,
    save_trajectory,
    score,
)
from dexmachina.envs.run_spec import DexmachinaState  # noqa: E402

NUM_FRAMES = 10
TOP, BOTTOM = ADD_PARTS.index("top"), ADD_PARTS.index("bottom")
NUM_THRESHOLDS = 9
# Two different DoF counts, so a recorder that pads the hands to one count or swaps them shows up.
LEFT_HAND_DOFS, RIGHT_HAND_DOFS = 3, 5
HAND_FIELDS = ("left_hand_dof_pos", "right_hand_dof_pos")


def _trajectory(add: np.ndarray, nan_from: list[int] | None = None) -> Trajectory:
    """`add` is (steps, envs, parts); other arrays are zeros."""
    steps, envs, _ = add.shape
    return Trajectory(
        hand="h", clip="c", spec_hash="s", dexmachina_sha="d",
        object_root_pos=np.zeros((steps, envs, 3)), object_root_quat=np.zeros((steps, envs, 4)),
        object_joint_pos=np.zeros((steps, envs, 1)), add=add, dropped=np.zeros((steps, envs), dtype=bool),
        demo_frame=np.zeros((steps, envs), dtype=np.int64),
        nan_from=np.array(nan_from if nan_from is not None else [NEVER_NAN] * envs),
        left_hand_dof_pos=np.zeros((steps, envs, LEFT_HAND_DOFS)),
        right_hand_dof_pos=np.zeros((steps, envs, RIGHT_HAND_DOFS)),
    )  # fmt: skip


def _constant_add(top: float, bottom: float, steps: int = NUM_FRAMES) -> np.ndarray:
    return np.broadcast_to(np.array([top, bottom]), (steps, 1, len(ADD_PARTS))).copy()


def test_all_adds_at_1_5cm_give_the_hand_computed_auc() -> None:
    # Hit at 8 of 9 thresholds (2..9 cm): accuracy 0 then 1 at x = 0, 1/8, ...: area 1/16 + 7/8.
    result = score(_trajectory(_constant_add(0.015, 0.015)))
    assert result.auc_add == pytest.approx(0.9375)
    assert result.success_2cm == 1.0


def test_an_add_exactly_on_a_threshold_is_a_miss_at_that_threshold() -> None:
    # Hit at 7 of 9 thresholds (3..9 cm): area (0 + 1) / 2 / 8 + 6 / 8.
    result = score(_trajectory(_constant_add(0.02, 0.02)))
    assert result.auc_add == pytest.approx(0.8125)
    assert result.success_2cm == 0.0


def test_the_part_aggregations_summarise_the_per_part_aucs() -> None:
    # Top at 1.5 cm gives 0.9375, bottom at 2 cm gives 0.8125 (the two tests above).
    result = score(_trajectory(_constant_add(0.015, 0.02)), part_aggregations=PART_AGGREGATIONS)
    assert result.auc_add_aggregated == pytest.approx({"median": 0.875, "min": 0.8125, "max": 0.9375, "std": 0.0625})
    assert result.auc_add == pytest.approx(0.875)


def test_the_preset_part_aggregations_on_three_parts() -> None:
    # Three values, so the median differs from the mean (with the two ADD parts they coincide).
    auc_by_part = {"a": 0.1, "b": 0.2, "c": 0.6}
    aggregated = {name: aggregate(auc_by_part) for name, aggregate in PART_AGGREGATIONS.items()}
    assert aggregated == pytest.approx({"median": 0.2, "min": 0.1, "max": 0.6, "std": (14 / 300) ** 0.5})


def test_a_custom_part_aggregation_gets_the_auc_of_each_part_by_name() -> None:
    result = score(
        _trajectory(_constant_add(0.015, 0.02)),
        part_aggregations={"top_minus_bottom": lambda auc: auc["top"] - auc["bottom"]},
    )
    assert result.auc_add_aggregated == pytest.approx({"top_minus_bottom": 0.125})


def test_without_part_aggregations_there_are_no_aggregated_values() -> None:
    assert score(_trajectory(_constant_add(0.015, 0.02))).auc_add_aggregated == {}


def test_frames_from_the_first_nan_step_are_misses() -> None:
    # 4 of 10 frames are scored (steps 0..3): the 1.5 cm AUC is scaled by 0.4.
    add = _constant_add(0.015, 0.015)
    add[4:] = 0.001  # would raise AUC and lower mean_add if the NaN frames were scored
    result = score(_trajectory(add, nan_from=[4]))
    assert result.auc_add == pytest.approx(0.4 * 0.9375)
    assert result.success_2cm == pytest.approx(0.4)
    assert result.nan_rate == 1.0
    assert result.mean_add == pytest.approx(0.015)


def test_nan_from_step_zero_scores_nothing_and_has_no_mean() -> None:
    result = score(_trajectory(np.full((NUM_FRAMES, 1, len(ADD_PARTS)), np.nan), nan_from=[0]))
    assert result.auc_add == 0.0
    assert np.isnan(result.mean_add)


def test_auc_per_part_then_mean_differs_from_auc_of_the_mean() -> None:
    # Top 1.5 cm (0.9375), bottom 9.5 cm (never below 9 cm: 0): mean 0.46875. The part mean 5.5 cm is below 6..9 cm:
    # accuracy 0 for 5 thresholds, then 1 for 4: area 0.5 / 8 + 3 / 8.
    result = score(_trajectory(_constant_add(0.015, 0.095)))
    assert result.auc_add == pytest.approx(0.46875)
    assert result.auc_add_of_mean == pytest.approx(0.4375)
    assert result.auc_add_part["top"] == pytest.approx(0.9375)
    assert result.auc_add_part["bottom"] == 0.0
    assert result.success_2cm == pytest.approx(0.5)


def test_a_drop_after_the_first_nan_step_is_not_counted() -> None:
    add = np.broadcast_to(np.array([0.015, 0.015]), (NUM_FRAMES, 2, 2)).copy()
    trajectory = _trajectory(add, nan_from=[3, NEVER_NAN])
    trajectory.dropped[5, 0] = True
    trajectory.dropped[2, 1] = True
    assert score(trajectory).drop_rate == 0.5


def test_nan_and_drop_rates_count_envs() -> None:
    add = np.broadcast_to(np.array([0.015, 0.015]), (NUM_FRAMES, 4, 2)).copy()
    trajectory = _trajectory(add, nan_from=[NEVER_NAN, 3, NEVER_NAN, NEVER_NAN])
    trajectory.dropped[5, 2] = True
    result = score(trajectory)
    assert result.nan_rate == 0.25
    assert result.drop_rate == 0.25


def _hand_dofs(step: int, num_envs: int, num_dofs: int, sign: float) -> np.ndarray:
    """Distinct per step, env and DoF: step + DoF / 100 + 1000 * env, times `sign` (+1 left, -1 right)."""
    return sign * (step + np.arange(num_dofs)[None, :] / 100 + 1000.0 * np.arange(num_envs)[:, None])


def _left_dofs(step: int, num_envs: int = 1) -> np.ndarray:
    return _hand_dofs(step, num_envs, LEFT_HAND_DOFS, 1.0)


def _right_dofs(step: int, num_envs: int = 1) -> np.ndarray:
    return _hand_dofs(step, num_envs, RIGHT_HAND_DOFS, -1.0)


def _step_values(
    step: int,
    num_envs: int = 1,
    *,
    reset: bool | list[bool] | None = None,
    nan: list[bool] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """The fields of `_step`'s record, unbuilt."""
    last = step == NUM_FRAMES - 1
    values: dict[str, Any] = dict(
        object_root_pos=np.full((num_envs, 3), float(step)), object_root_quat=np.ones((num_envs, 4)),
        object_joint_pos=np.full((num_envs, 1), float(step)), add=np.full((num_envs, len(ADD_PARTS)), step / 100),
        nan_mask=np.array(nan if nan is not None else [False] * num_envs),
        reset_mask=np.broadcast_to(np.array(last if reset is None else reset), (num_envs,)).copy(),
        dropped=np.zeros(num_envs, dtype=bool),
        demo_frame=np.full(num_envs, paired_demo_frame(step, NUM_FRAMES), dtype=np.int64),
        left_hand_dof_pos=_left_dofs(step, num_envs), right_hand_dof_pos=_right_dofs(step, num_envs),
    )  # fmt: skip
    return {**values, **overrides}


def _step(
    step: int,
    num_envs: int = 1,
    *,
    reset: bool | list[bool] | None = None,
    nan: list[bool] | None = None,
    **overrides: Any,
):
    """A record for step `step` of a NUM_FRAMES episode; ADD of every part equals step / 100."""
    return StepRecord(**_step_values(step, num_envs, reset=reset, nan=nan, **overrides))


def _recorder(num_envs: int = 1) -> EvalRecorder:
    return EvalRecorder(num_steps=NUM_FRAMES, num_envs=num_envs, num_demo_frames=NUM_FRAMES)


def test_the_reset_at_the_last_step_passes_and_keeps_the_pre_reset_add() -> None:
    recorder = _recorder()
    for step in range(NUM_FRAMES):
        recorder.record(_step(step))
    trajectory = recorder.trajectory("h", "c", "s", "d")
    np.testing.assert_allclose(trajectory.add[-1, 0], [0.09, 0.09])
    assert trajectory.nan_from.tolist() == [NEVER_NAN]


def test_a_reset_before_the_last_step_raises_with_step_and_env() -> None:
    recorder = _recorder(num_envs=2)
    recorder.record(_step(0, num_envs=2))
    with pytest.raises(ValueError, match=r"env 1 had reset=True at step 1.*early_reset_threshold"):
        recorder.record(_step(1, num_envs=2, reset=[False, True]))


def test_a_missing_reset_at_the_last_step_raises() -> None:
    recorder = _recorder()
    for step in range(NUM_FRAMES - 1):
        recorder.record(_step(step))
    with pytest.raises(ValueError, match=f"reset=False at step {NUM_FRAMES - 1}"):
        recorder.record(_step(NUM_FRAMES - 1, reset=False))


def test_a_nan_step_sets_nan_from_without_raising_even_when_the_env_resets() -> None:
    recorder = _recorder()
    for step in range(NUM_FRAMES):
        recorder.record(_step(step, nan=[step >= 3], reset=step >= 3))
    trajectory = recorder.trajectory("h", "c", "s", "d")
    assert trajectory.nan_from.tolist() == [3]
    assert not np.isnan(trajectory.add[:3]).any()
    assert np.isnan(trajectory.add[3:]).all()


def test_a_cleared_nan_flag_gives_the_same_trajectory_as_a_flag_that_stays_set() -> None:
    def run(flag_stays: bool) -> Trajectory:
        recorder = _recorder()
        for step in range(NUM_FRAMES):
            first = step == 3
            flag = step >= 3 if flag_stays else first
            reset = step >= 3 if flag_stays else first or step == NUM_FRAMES - 1
            garbage: dict[str, Any] = {} if flag_stays or step <= 3 else dict(add=np.full((1, len(ADD_PARTS)), 7.0))
            recorder.record(_step(step, nan=[flag], reset=reset, **garbage))
        return recorder.trajectory("h", "c", "s", "d")

    stays, cleared = run(True), run(False)
    for field in fields(Trajectory):
        np.testing.assert_array_equal(getattr(stays, field.name), getattr(cleared, field.name), err_msg=field.name)


def test_a_demo_frame_from_the_old_pairing_raises() -> None:
    recorder = _recorder()
    with pytest.raises(ValueError, match="paired demo frame 0 with step 0, expected 1"):
        recorder.record(_step(0, demo_frame=np.array([0])))


def test_a_trajectory_needs_every_step_and_no_step_beyond_the_episode() -> None:
    recorder = _recorder()
    recorder.record(_step(0))
    with pytest.raises(ValueError, match="1 of 10 steps"):
        recorder.trajectory("h", "c", "s", "d")
    full = _recorder()
    for step in range(NUM_FRAMES):
        full.record(_step(step))
    with pytest.raises(ValueError, match="step 10 was recorded"):
        full.record(_step(0))


class _FakePart:
    """Part pose at the origin; the demo pose of frame i is at x = i, so ADD equals the demo frame index."""

    device = torch.device("cpu")

    def sample_mesh_vertices(self, num_samples: int, part: str, seed: int) -> torch.Tensor:
        return torch.zeros(1, 3)

    def get_part_pose(self, part: str) -> torch.Tensor:
        return torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])


def test_the_paired_demo_frame_is_the_index_add_metric_uses() -> None:
    metric = ADDMetric(_FakePart())
    demo = torch.zeros(NUM_FRAMES, 7)
    demo[:, 3] = 1.0
    demo[:, 0] = torch.arange(NUM_FRAMES, dtype=torch.float32)
    metric.demo_part_pose = {part: list(demo) for part in ADD_PARTS}
    metric.finalize()
    for step in range(NUM_FRAMES):
        used_frame = metric.compute(torch.tensor([step + 1]))["add"].item()
        assert used_frame == paired_demo_frame(step, NUM_FRAMES)
    assert (
        paired_demo_frame(NUM_FRAMES - 1, NUM_FRAMES) == paired_demo_frame(NUM_FRAMES - 2, NUM_FRAMES) == NUM_FRAMES - 1
    )


def test_a_nan_env_may_restart_its_demo_frames_after_the_nan_step() -> None:
    recorder = _recorder(num_envs=2)
    for step in range(NUM_FRAMES):
        paired = paired_demo_frame(step, NUM_FRAMES)
        frames = np.array([paired if step <= 3 else 0, paired])
        record = _step(step, num_envs=2, nan=[step >= 3, False], reset=[step >= 3, step == NUM_FRAMES - 1])
        recorder.record(replace(record, demo_frame=frames))
    assert recorder.trajectory("h", "c", "s", "d").nan_from.tolist() == [3, NEVER_NAN]


def test_the_nan_step_itself_must_still_pair_the_right_frame() -> None:
    recorder = _recorder()
    with pytest.raises(ValueError, match="paired demo frame 0 with step 0"):
        recorder.record(_step(0, nan=[True], demo_frame=np.array([0])))


def test_the_recorder_stores_copies_of_the_env_buffers() -> None:
    recorder = _recorder()
    record = _step(0)
    recorder.record(record)
    record.add[:] = 5.0
    for step in range(1, NUM_FRAMES):
        recorder.record(_step(step))
    assert recorder.trajectory("h", "c", "s", "d").add[0, 0, 0] == 0.0


def test_a_record_with_the_wrong_number_of_envs_raises() -> None:
    with pytest.raises(ValueError, match=r"object_root_pos has 2 rows, expected one per env \(1\)"):
        _recorder().record(_step(0, num_envs=1, object_root_pos=np.zeros((2, 3))))


def test_a_saved_trajectory_loads_back_equal_and_scores_the_same(tmp_path: Path) -> None:
    trajectory = _trajectory(_constant_add(0.015, 0.03, steps=4), nan_from=[2])
    path = tmp_path / "trajectory.npz"
    save_trajectory(path, trajectory)
    loaded = load_trajectory(path)
    for field in fields(Trajectory):
        np.testing.assert_array_equal(getattr(loaded, field.name), getattr(trajectory, field.name), err_msg=field.name)
    assert (loaded.hand, loaded.clip, loaded.spec_hash, loaded.dexmachina_sha) == ("h", "c", "s", "d")
    assert type(loaded.hand) is str
    assert score(loaded) == score(trajectory)


def test_a_file_that_is_not_a_trajectory_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "other.npz"
    np.savez(path, add=np.zeros(3))
    with pytest.raises(ValueError, match="not a saved Trajectory"):
        load_trajectory(path)


def test_a_saved_trajectory_is_never_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "trajectory.npz"
    save_trajectory(path, _trajectory(_constant_add(0.01, 0.01, steps=2)))
    with pytest.raises(FileExistsError, match="exists already"):
        save_trajectory(path, _trajectory(_constant_add(0.05, 0.05, steps=2)))
    assert load_trajectory(path).add.max() == 0.01


@pytest.mark.parametrize("name", HAND_FIELDS)
def test_a_step_record_without_a_hand_field_cannot_be_built(name: str) -> None:
    values = _step_values(0)
    del values[name]
    with pytest.raises(TypeError, match=rf"missing .*'{name}'"):
        StepRecord(**values)


def test_the_trajectory_stacks_each_hands_dofs_per_step_with_that_hands_own_dof_count() -> None:
    recorder = _recorder(num_envs=2)
    for step in range(NUM_FRAMES):
        recorder.record(_step(step, num_envs=2))
    trajectory = recorder.trajectory("h", "c", "s", "d")
    assert trajectory.left_hand_dof_pos.shape == (NUM_FRAMES, 2, LEFT_HAND_DOFS)
    assert trajectory.right_hand_dof_pos.shape == (NUM_FRAMES, 2, RIGHT_HAND_DOFS)
    np.testing.assert_array_equal(trajectory.left_hand_dof_pos, np.stack([_left_dofs(t, 2) for t in range(NUM_FRAMES)]))
    np.testing.assert_array_equal(
        trajectory.right_hand_dof_pos, np.stack([_right_dofs(t, 2) for t in range(NUM_FRAMES)])
    )


def test_the_recorder_stores_copies_of_the_hand_dofs() -> None:
    recorder = _recorder()
    record = _step(0)
    recorder.record(record)
    record.left_hand_dof_pos[:] = 5.0
    record.right_hand_dof_pos[:] = 5.0
    for step in range(1, NUM_FRAMES):
        recorder.record(_step(step))
    trajectory = recorder.trajectory("h", "c", "s", "d")
    np.testing.assert_array_equal(trajectory.left_hand_dof_pos[0], _left_dofs(0))
    np.testing.assert_array_equal(trajectory.right_hand_dof_pos[0], _right_dofs(0))


@pytest.mark.parametrize("name", HAND_FIELDS)
def test_a_hand_record_with_the_wrong_number_of_envs_raises(name: str) -> None:
    num_dofs = LEFT_HAND_DOFS if name == "left_hand_dof_pos" else RIGHT_HAND_DOFS
    with pytest.raises(ValueError, match=rf"{name} has 2 rows, expected one per env \(1\)"):
        _recorder().record(_step(0, num_envs=1, **{name: np.zeros((2, num_dofs))}))


def test_a_nan_env_holds_nan_hand_dofs_from_its_first_nan_step_on_even_after_its_flag_clears() -> None:
    nan_step, garbage = 3, 7.0
    recorder = _recorder(num_envs=2)
    for step in range(NUM_FRAMES):
        last = step == NUM_FRAMES - 1
        left, right = _left_dofs(step, 2), _right_dofs(step, 2)
        if step > nan_step:  # the NaN env's new episode after its reset
            left[0], right[0] = garbage, garbage
        recorder.record(
            _step(
                step, num_envs=2, nan=[step == nan_step, False], reset=[step == nan_step or last, last],
                left_hand_dof_pos=left, right_hand_dof_pos=right,
            )
        )  # fmt: skip
    trajectory = recorder.trajectory("h", "c", "s", "d")
    for name, expected in (("left_hand_dof_pos", _left_dofs), ("right_hand_dof_pos", _right_dofs)):
        recorded = getattr(trajectory, name)
        expected_rows = np.stack([expected(t, 2) for t in range(NUM_FRAMES)])
        np.testing.assert_array_equal(recorded[:nan_step, 0], expected_rows[:nan_step, 0], err_msg=name)
        assert np.isnan(recorded[nan_step:, 0]).all(), name
        np.testing.assert_array_equal(recorded[:, 1], expected_rows[:, 1], err_msg=name)


def test_the_hand_dofs_do_not_enter_the_score() -> None:
    trajectory = _trajectory(_constant_add(0.015, 0.03), nan_from=[NEVER_NAN])
    other_hands = replace(
        trajectory,
        left_hand_dof_pos=np.full_like(trajectory.left_hand_dof_pos, np.nan),
        right_hand_dof_pos=np.full_like(trajectory.right_hand_dof_pos, 1e3),
    )
    assert score(other_hands) == score(trajectory)


def test_a_saved_trajectory_loads_back_both_hands_dofs(tmp_path: Path) -> None:
    steps = 4
    left = np.stack([_left_dofs(t) for t in range(steps)])
    right = np.stack([_right_dofs(t) for t in range(steps)])
    left[2:], right[2:] = np.nan, np.nan
    trajectory = replace(
        _trajectory(_constant_add(0.015, 0.03, steps=steps), nan_from=[2]),
        left_hand_dof_pos=left,
        right_hand_dof_pos=right,
    )
    path = tmp_path / "trajectory.npz"
    save_trajectory(path, trajectory)
    loaded = load_trajectory(path)
    np.testing.assert_array_equal(loaded.left_hand_dof_pos, left)
    np.testing.assert_array_equal(loaded.right_hand_dof_pos, right)
    assert loaded.left_hand_dof_pos.dtype == loaded.right_hand_dof_pos.dtype == np.float64


def test_a_trajectory_file_saved_without_the_hand_fields_is_refused_naming_them(tmp_path: Path) -> None:
    # The fields a Trajectory had before the hands were recorded.
    steps, envs = 2, 1
    path = tmp_path / "before_hands.npz"
    np.savez(
        path, hand="h", clip="c", spec_hash="s", dexmachina_sha="d",
        object_root_pos=np.zeros((steps, envs, 3)), object_root_quat=np.zeros((steps, envs, 4)),
        object_joint_pos=np.zeros((steps, envs, 1)), add=np.zeros((steps, envs, len(ADD_PARTS))),
        dropped=np.zeros((steps, envs), dtype=bool), demo_frame=np.zeros((steps, envs), dtype=np.int64),
        nan_from=np.array([NEVER_NAN]),
    )  # fmt: skip
    with pytest.raises(ValueError, match=r"lacks \['left_hand_dof_pos', 'right_hand_dof_pos'\]"):
        load_trajectory(path)


SAVED_STATE = DexmachinaState("a" * 40, False, None)
EVALUATED_STATE = DexmachinaState("b" * 40, True, "0" * 64)
# What FlashSAC logged before the record moved into dexmachina; every method logs these names.
BENCHMARK_METRIC_KEYS = {
    "benchmark/auc_add", "benchmark/auc_add_of_mean", "benchmark/mean_add", "benchmark/success_2cm",
    "benchmark/success_5cm", "benchmark/nan_rate", "benchmark/drop_rate", "benchmark/floor/auc_add",
    "benchmark/checkpoint_step", "benchmark/env_step", "benchmark/auc_add_part/top", "benchmark/auc_add_part/bottom",
}
BENCHMARK_PROVENANCE_KEYS = {
    "benchmark/task_hash", "benchmark/eval_seed",
    "benchmark/dexmachina_sha/saved", "benchmark/dexmachina_sha/evaluated",
    "benchmark/dexmachina_dirty/saved", "benchmark/dexmachina_dirty/evaluated",
    "benchmark/dexmachina_diff_sha256/saved", "benchmark/dexmachina_diff_sha256/evaluated",
}


def _benchmark_evaluation() -> BenchmarkEvaluation:
    result = EvalScore(
        auc_add=0.5, auc_add_of_mean=0.4, auc_add_part={"top": 0.6, "bottom": 0.4}, mean_add=0.01,
        success_2cm=0.3, success_5cm=0.7, nan_rate=0.0, drop_rate=0.5,
    )  # fmt: skip
    return BenchmarkEvaluation(
        eval_score=result, task_hash="t", saved_state=SAVED_STATE, evaluated_state=EVALUATED_STATE,
        floor=replace(result, auc_add=0.1), checkpoint_step=3, env_step=6, eval_seed=0,
    )  # fmt: skip


def test_the_benchmark_keys_are_the_ones_every_method_logs():
    evaluation_record = _benchmark_evaluation()
    metrics = evaluation_record.metrics()
    assert set(metrics) == BENCHMARK_METRIC_KEYS
    provenance = evaluation_record.provenance()
    assert set(provenance) == BENCHMARK_PROVENANCE_KEYS
    assert (metrics["benchmark/auc_add"], metrics["benchmark/floor/auc_add"]) == (0.5, 0.1)
    assert (metrics["benchmark/auc_add_part/top"], metrics["benchmark/env_step"]) == (0.6, 6.0)
    assert (provenance["benchmark/dexmachina_sha/saved"], provenance["benchmark/dexmachina_sha/evaluated"]) == (
        SAVED_STATE.sha, EVALUATED_STATE.sha,
    )
    assert (provenance["benchmark/dexmachina_dirty/saved"], provenance["benchmark/dexmachina_dirty/evaluated"]) == (
        False, True,
    )
    assert provenance["benchmark/dexmachina_diff_sha256/evaluated"] == EVALUATED_STATE.diff_sha256


def test_a_different_dexmachina_commit_at_evaluation_is_warned_about(monkeypatch, capsys):
    other = SAVED_STATE._replace(sha="b" * 40)
    monkeypatch.setattr(evaluation, "current_dexmachina_state", lambda: other)
    assert checked_dexmachina_state(SAVED_STATE, allow_dirty_dexmachina=False) == other
    assert f"evaluated with {'b' * 12}" in capsys.readouterr().out


@pytest.mark.parametrize("dirty_at", ["training", "evaluation"])
def test_a_dirty_dexmachina_is_refused_unless_allowed(monkeypatch, capsys, dirty_at):
    dirty = SAVED_STATE._replace(dirty=True, diff_sha256="0" * 64)
    saved, evaluated = (dirty, SAVED_STATE) if dirty_at == "training" else (SAVED_STATE, dirty)
    monkeypatch.setattr(evaluation, "current_dexmachina_state", lambda: evaluated)
    with pytest.raises(RuntimeError, match=f"{dirty_at}: True.*--allow-dirty-dexmachina"):
        checked_dexmachina_state(saved, allow_dirty_dexmachina=False)
    assert checked_dexmachina_state(saved, allow_dirty_dexmachina=True) == evaluated
    assert "Not for reported numbers" in capsys.readouterr().out
