"""dexhand-ppo's DexMachina training adapter against fake envs (no simulator)."""
import math
from collections import deque
from dataclasses import replace

import pytest
import torch

from fakes import FakeDexEnv, FakeDexVecEnv

dex = pytest.importorskip("dexhand_ppo.envs.dexmachina", reason="needs the dexhand-ppo extra")
from dexhand_ppo.config import Config  # noqa: E402
from dexmachina.envs.benchmark_task import BENCHMARK_TASK  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

NUM_ENVS, EPISODE_LENGTH, NUM_STEPS, EMAX = 2, 3, 4, 100
ITERATIONS = 10
ZERO_EPOCH = 90
SPEC = replace(BENCHMARK_TASK, num_envs=NUM_ENVS, max_epochs=EMAX)


def _cfg():
    return OmegaConf.merge(OmegaConf.structured(Config), {
        "device": "cpu", "total_steps": ITERATIONS * NUM_ENVS * NUM_STEPS,
        "env": {"num_envs": NUM_ENVS}, "ppo": {"num_steps": NUM_STEPS},
    })


class StubCurriculum:
    decay_terms = ("kp", "kv", "fr")
    zero_epoch = ZERO_EPOCH

    def __init__(self, schedule="fixed"):
        self.schedule = schedule
        # like dexmachina's Curriculum: per-episode mean rewards (floats) and smoothed episode lengths (ints)
        self.rew_deques = {key: deque(maxlen=30) for key in ("task", "imi", "bc", "con")}
        self.ep_lens = deque(maxlen=30)
        self.curr_gains = {"kp": 80.0, "kv": 5.0, "fr": 50.0}
        self.curr_gains_lower = dict(self.curr_gains)
        self.gain_history = []
        self.last_decay_epoch = 0
        self.applied = None

    def reset_object_gains(self):
        self.applied = dict(self.curr_gains)


class FakeTrainEnv(FakeDexEnv):
    """FakeDexEnv plus the BaseEnv attributes the adapter reads."""

    def __init__(self, schedule="fixed"):
        super().__init__(num_envs=NUM_ENVS, episode_length=EPISODE_LENGTH)
        self.num_obs = self.obs_dim
        self.use_curriculum = True
        self.curriculum = StubCurriculum(schedule)
        self.curriculum_calls = []
        self.next_reward = torch.ones(NUM_ENVS)

    def step(self, actions):
        obs, _, terminated, time_outs, extras = super().step(actions)
        self.rew_dict["task_rew"] = torch.full((NUM_ENVS,), 0.5)
        return obs, self.next_reward.clone(), terminated, time_outs, extras

    def set_curriculum(self, epoch):
        """Scripted schedule: reductions at 10 and 20, a dialback at 30, hard stop after ZERO_EPOCH."""
        self.curriculum_calls.append(epoch)
        gains = self.curriculum.curr_gains
        if epoch in (10, 20):
            gains["kp"] *= 0.9
            gains["kv"] *= 0.9
        elif epoch == 30:
            gains["kp"] /= 0.9
        elif epoch > ZERO_EPOCH and gains["kp"] > 0:
            for key in gains:
                gains[key] = 0.0
        return False


class TruncatingVecEnv(FakeDexVecEnv):
    """Reports every episode end as truncated instead of terminated (a task with time limits, unlike the benchmark)."""

    def step(self, actions):
        obs, reward, terminated, truncated, info = super().step(actions)
        return obs, reward, truncated, terminated, info


class DecayingTrainEnv(FakeTrainEnv):
    """Every set_curriculum call decays, and a decay clears the reward and length deques (as in dexmachina)."""

    def set_curriculum(self, epoch):
        for rewards in self.curriculum.rew_deques.values():
            rewards.clear()
        self.curriculum.ep_lens.clear()
        return super().set_curriculum(epoch)


def _train_env(vec_env_class=FakeDexVecEnv, env_class=FakeTrainEnv, schedule="fixed"):
    vec_env = vec_env_class(env_class(schedule))
    vec_env.spec = replace(SPEC, curr_schedule=schedule)
    return dex.DexMachinaTrainEnv(_cfg(), vec_env=vec_env)


@pytest.fixture
def adapter():
    return _train_env()


def _step_through_episode(adapter):
    """The last step's (obs, reward, terminated, truncated, info) after one episode length of zero actions."""
    steps = [adapter.step(torch.zeros(NUM_ENVS, 2)) for _ in range(EPISODE_LENGTH)]
    return steps[-1]


def test_finished_episodes_are_reported(adapter):
    adapter.reset()
    _, _, terminated, truncated, info = _step_through_episode(adapter)
    assert terminated.all() and not truncated.any()
    episode = info["episode"]
    assert episode["return"].tolist() == [3.0, 3.0] and episode["length"].tolist() == [3.0, 3.0]
    assert episode["task_rew"].tolist() == [0.5, 0.5]


def test_a_truncation_of_the_vec_env_reaches_the_trainer_with_its_final_obs():
    adapter = _train_env(TruncatingVecEnv)
    adapter.reset()
    obs, _, terminated, truncated, info = _step_through_episode(adapter)
    assert truncated.all() and not terminated.any()
    assert info["final_obs_mask"].all()
    # obs of env i after t steps is t + 100 i (FakeDexEnv): the final obs is the pre-reset one, obs the reset one
    assert info["final_obs"][:, 0].tolist() == [3.0, 103.0] and obs[:, 0].tolist() == [0.0, 100.0]


def test_nan_rewards_are_replaced_and_counted(adapter):
    adapter.reset()
    adapter.env.next_reward = torch.tensor([float("nan"), 1.0])
    _, rew, _, _, _ = adapter.step(torch.zeros(NUM_ENVS, 2))
    assert rew.tolist() == [0.0, 1.0]
    assert adapter.on_iteration(0)["train/nan_rewards"] == 1


def test_curriculum_epochs_reductions_dialbacks_and_hard_stop(adapter):
    steps_per_iteration = NUM_ENVS * NUM_STEPS
    metrics = {}
    for iteration in range(ITERATIONS):
        metrics = adapter.on_iteration(iteration * steps_per_iteration)
        adapter.on_iteration(iteration * steps_per_iteration)  # same epoch again: no extra call
    assert adapter.env.curriculum_calls == [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    adapter.on_iteration(ITERATIONS * steps_per_iteration)     # epoch 100 > zero_epoch: hard stop
    metrics = adapter.on_iteration(ITERATIONS * steps_per_iteration)
    assert metrics["curriculum/num_reductions"] == 2
    assert metrics["curriculum/num_dialbacks"] == 1
    assert metrics["curriculum/hard_stop_applied"] == 1.0
    assert metrics["env/kp"] == 0.0 and metrics["curriculum/epoch"] == EMAX


def test_curriculum_state_round_trip(adapter):
    for epoch_step in (0, 10 * NUM_ENVS * NUM_STEPS // 10, 2 * NUM_ENVS * NUM_STEPS):
        adapter.on_iteration(epoch_step)
    state = adapter.state_dict()
    restored = _train_env()
    restored.load_state_dict(state)
    assert restored.num_reductions == adapter.num_reductions and restored.current_epoch == adapter.current_epoch
    assert restored.env.curriculum.curr_gains == adapter.env.curriculum.curr_gains
    assert restored.env.curriculum.applied == adapter.env.curriculum.curr_gains   # re-applied to the object


def test_score_metrics_logs_every_score_under_its_field_name():
    from dexmachina.envs.evaluation import EvalScore

    scored = EvalScore(auc_add=0.5, auc_add_of_mean=0.4, auc_add_part={"top": 0.6, "bottom": 0.4}, mean_add=0.03,
                       success_2cm=0.2, success_5cm=0.3, nan_rate=0.0, drop_rate=1.0)
    assert dex.score_metrics("eval/floor/", scored) == {
        "eval/floor/auc_add": 0.5, "eval/floor/auc_add_of_mean": 0.4, "eval/floor/mean_add": 0.03,
        "eval/floor/success_2cm": 0.2, "eval/floor/success_5cm": 0.3, "eval/floor/nan_rate": 0.0,
        "eval/floor/drop_rate": 1.0, "eval/floor/auc_add_part/top": 0.6, "eval/floor/auc_add_part/bottom": 0.4,
    }
    assert dex.DexMachinaEvaluator.selection_metric in dex.score_metrics("eval/", scored)


@pytest.mark.parametrize("override", [{"seed": 1}, {"env": {"dexmachina": {"clip": "mixer-0-150"}}}])
def test_a_checkpoint_from_another_run_is_refused(override):
    from dexhand_ppo.eval_dexmachina import check_checkpoint_belongs_to_run
    from dexmachina.envs.benchmark_task import RunChoices, benchmark_spec

    run = benchmark_spec(RunChoices(hand="allegro_hand", clip="box-30-230", seed=0, num_envs=NUM_ENVS))
    check_checkpoint_belongs_to_run(_cfg(), run)  # its own run: accepted
    with pytest.raises(ValueError, match="copied from another run"):
        check_checkpoint_belongs_to_run(OmegaConf.merge(_cfg(), override), run)


DEQUE_METRICS = ("curriculum/task_deque_len", "curriculum/ep_len_deque_len", "curriculum/task_rew_mean",
                 "curriculum/ep_len_mean")


def _gated_adapter(schedule, task_rewards, ep_lens):
    adapter = _train_env(env_class=DecayingTrainEnv, schedule=schedule)
    curriculum = adapter.env.curriculum
    curriculum.rew_deques["task"].extend(task_rewards)
    curriculum.rew_deques["imi"].extend([5.0, 7.0])   # another reward's deque, which must not be the one logged
    curriculum.ep_lens.extend(ep_lens)
    return adapter


@pytest.mark.parametrize("schedule", ["uniform", "exp"])
def test_a_gated_curriculum_logs_its_deques_as_they_were_before_set_curriculum(schedule):
    adapter = _gated_adapter(schedule, [0.2, 0.4, 0.9], [100, 200])
    metrics = adapter.on_iteration(0)
    assert adapter.env.curriculum_calls == [0] and len(adapter.env.curriculum.ep_lens) == 0  # the call cleared them
    assert metrics["curriculum/task_deque_len"] == 3 and metrics["curriculum/ep_len_deque_len"] == 2
    assert metrics["curriculum/task_rew_mean"] == pytest.approx(0.5)
    assert metrics["curriculum/ep_len_mean"] == pytest.approx(150.0)


def test_the_deque_metrics_are_logged_in_iterations_without_a_new_epoch_too():
    adapter = _gated_adapter("uniform", [], [])
    adapter.on_iteration(0)
    adapter.env.curriculum.rew_deques["task"].extend([0.3, 0.5])
    adapter.env.curriculum.ep_lens.extend([60])
    metrics = adapter.on_iteration(0)                  # same epoch: no set_curriculum call
    assert adapter.env.curriculum_calls == [0]
    assert metrics["curriculum/task_deque_len"] == 2 and metrics["curriculum/ep_len_deque_len"] == 1
    assert metrics["curriculum/task_rew_mean"] == pytest.approx(0.4)
    assert metrics["curriculum/ep_len_mean"] == pytest.approx(60.0)


def test_an_empty_deque_gives_a_nan_mean_and_length_zero():
    metrics = _gated_adapter("uniform", [], [120, 140]).on_iteration(0)
    assert metrics["curriculum/task_deque_len"] == 0 and math.isnan(metrics["curriculum/task_rew_mean"])
    assert metrics["curriculum/ep_len_mean"] == pytest.approx(130.0)
    metrics = _gated_adapter("uniform", [0.6], []).on_iteration(0)
    assert metrics["curriculum/ep_len_deque_len"] == 0 and math.isnan(metrics["curriculum/ep_len_mean"])
    assert metrics["curriculum/task_rew_mean"] == pytest.approx(0.6)


def test_the_fixed_schedule_logs_no_deque_metrics():
    metrics = _gated_adapter("fixed", [0.2, 0.4], [100]).on_iteration(0)
    assert "curriculum/epoch" in metrics              # the curriculum metrics are there, the deque ones are not
    assert not set(DEQUE_METRICS) & metrics.keys()
