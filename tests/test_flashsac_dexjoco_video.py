"""The DexJoCo checkpoint videos on the fake simulation: which states are rendered, and what the video file holds."""

import sys
import warnings
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pytest
import torch

pytest.importorskip("flash_rl.envs.dexjoco", reason="needs the flashsac extra")
fake_sim = pytest.importorskip("dexjoco_env.fake_sim", reason="needs the dexjoco_env package")
pool_module = pytest.importorskip("dexjoco_env.pool")
eval_protocol = pytest.importorskip("dexjoco_env.eval_protocol")
from flash_rl.envs import dexjoco_video as video  # noqa: E402  (after the skip: needs the flashsac extra)

SPEC = fake_sim.fake_spec()
SUCCESS_STEP = 3
SCENES = eval_protocol.eval_scenes("pick_bucket")[:2]
# The fake frame shows the step count and the episode ends in step SUCCESS_STEP, so the states at steps 0, 1, 2 are
# the ones the policy acts on, and every second one is rendered.
RENDERED_STEPS = [0, 2]


def zero_policy(observations: torch.Tensor, scenes: object) -> torch.Tensor:
    return torch.zeros(len(observations), SPEC.action.dim)


@pytest.fixture
def episodes() -> tuple[video.RecordedEpisode, ...]:
    pool = pool_module.DexJocoVecEnv(fake_sim.FakeFactory(SPEC, SUCCESS_STEP), sys.executable, 1, run_seed=1)
    try:
        return video.record_episodes(pool, zero_policy, SCENES)
    finally:
        pool.close()


def test_every_second_state_of_each_episode_is_rendered(episodes: tuple[video.RecordedEpisode, ...]) -> None:
    assert [[int(frame[0, 0, 0]) for frame in episode.frames] for episode in episodes] == [RENDERED_STEPS] * 2
    assert all(episode.result.success for episode in episodes)


def test_the_video_holds_every_frame_of_every_episode(
    episodes: tuple[video.RecordedEpisode, ...], tmp_path: Path
) -> None:
    path = tmp_path / "clip.mp4"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # imageio pads the tiny fake frames to a multiple of the codec's block size
        written = video.write_video(episodes, path, fps=10.0, label="step1")
        frames = iio.imread(path)
    assert written == len(RENDERED_STEPS) * len(SCENES)
    assert len(frames) == written


def test_the_caption_changes_the_frame_and_leaves_the_original_alone() -> None:
    frame = np.zeros((40, 400, 3), dtype=np.uint8)
    captioned = video.caption(frame, "step1 scene 1/3 SUCCESS return 1.00")
    assert captioned.any() and not frame.any()
