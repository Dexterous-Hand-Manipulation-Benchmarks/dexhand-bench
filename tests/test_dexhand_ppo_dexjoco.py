"""dexhand-ppo's DexJoCo adapter on dexjoco_env's fake simulation (real worker processes, no MuJoCo).

The contract's bootstrap test: a horizon end's target is r + gamma * V(final_obs), a success or NaN end's target is r,
with the task's gamma; and a training run uses exactly these targets.
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

dexjoco = pytest.importorskip("dexhand_ppo.envs.dexjoco", reason="needs the dexhand-ppo extra")
fake_sim = pytest.importorskip("dexjoco_env.fake_sim", reason="needs the dexjoco_env package")
from dexhand_ppo import storage  # noqa: E402
from dexhand_ppo import train as train_module  # noqa: E402
from dexhand_ppo.config import register_configs  # noqa: E402
from dexhand_ppo.ppo import PPO  # noqa: E402
from dexhand_ppo.storage import compute_gae, step_targets  # noqa: E402
from dexhand_ppo.train import resolve_gamma  # noqa: E402
from dexjoco_env.eval_protocol import EvalScene  # noqa: E402
from dexjoco_env.pool import DexJocoVecEnv  # noqa: E402
from hydra import compose, initialize_config_module  # noqa: E402
from hydra.core.global_hydra import GlobalHydra  # noqa: E402
from omegaconf import open_dict  # noqa: E402

register_configs()

# Not dexhand-ppo's default 0.99, so a run that ignored the task's discount would show.
TASK_GAMMA = 0.95
SPEC = replace(fake_sim.fake_spec(), gamma=TASK_GAMMA)
HORIZON = SPEC.horizon
SUCCESS_STEP = 3
NAN_STEP = 2
CHECKOUT = {"head": "test", "problems": []}


def value_of(obs: torch.Tensor) -> torch.Tensor:
    """A fixed critic that tells the ended episode's last obs (step > 0) from the next episode's first (step 0)."""
    return 10.0 * obs[:, fake_sim.STEP_ENTRY] + 1.0


def _cfg(*overrides, run_dir="unused"):
    GlobalHydra.instance().clear()
    with initialize_config_module(config_module="dexhand_ppo.configs", version_base="1.3"):
        cfg = compose(config_name="config", overrides=["env=dexjoco", f"env.dexjoco.worker_python={sys.executable}",
                                                       "device=cpu", *overrides])
    with open_dict(cfg):
        cfg.run_dir = str(run_dir)
    return cfg


def _pool(num_envs=1, **factory_kwargs):
    return DexJocoVecEnv(fake_sim.FakeFactory(SPEC, **factory_kwargs), sys.executable, num_envs, run_seed=0)


def _episode_targets(cfg, **factory_kwargs):
    """One episode of one env with zero actions: GAE returns, the step infos and the obs after the last step."""
    env = dexjoco.DexJocoTrainEnv(cfg, _pool(**factory_kwargs), CHECKOUT)
    try:
        gamma = resolve_gamma(cfg.ppo.gamma, env.task_gamma)
        obs = env.reset()
        rewards, values, dones, infos = [], [], [], []
        while not dones or not dones[-1].any():
            values.append(value_of(obs))
            obs, rew, terminated, truncated, info = env.step(torch.zeros(1, env.action_dim))
            scaled, done, _ = step_targets(rew, terminated, truncated, info, value_of, gamma, cfg.ppo.reward_scale,
                                           cfg.ppo.bootstrap_truncation)
            rewards.append(scaled)
            dones.append(done)
            infos.append((rew, terminated, truncated, info))
        _, returns = compute_gae(torch.stack(rewards), torch.stack(values), torch.stack(dones), value_of(obs), gamma,
                                 cfg.ppo.gae_lambda)
        return returns[:, 0], infos, obs
    finally:
        env.close()


def test_a_horizon_end_is_bootstrapped_from_final_obs_with_the_tasks_gamma():
    cfg = _cfg()
    returns, infos, obs_after = _episode_targets(cfg)
    rew, terminated, truncated, info = infos[-1]
    assert len(infos) == HORIZON and truncated.item() and not terminated.item()
    final_obs = info["final_obs"]
    assert final_obs[0, fake_sim.STEP_ENTRY] == HORIZON and obs_after[0, fake_sim.STEP_ENTRY] == 0
    expected = rew[0] * cfg.ppo.reward_scale + TASK_GAMMA * value_of(final_obs)[0]   # 0 + 0.95 * 51
    torch.testing.assert_close(returns[-1], expected)


def test_a_success_end_is_terminal():
    cfg = _cfg()
    returns, infos, _ = _episode_targets(cfg, success_step=SUCCESS_STEP)
    rew, terminated, truncated, info = infos[-1]
    assert len(infos) == SUCCESS_STEP and terminated.item() and not truncated.item() and rew.item() == 1.0
    torch.testing.assert_close(returns[-1], torch.tensor(cfg.ppo.reward_scale))
    assert info["episode"]["success"].tolist() == [1.0] and info["episode"]["nan"].tolist() == [0.0]
    assert info["episode"]["length"].tolist() == [SUCCESS_STEP]



def test_a_success_on_the_horizon_step_is_terminal_not_bootstrapped():
    cfg = _cfg()
    returns, infos, _ = _episode_targets(cfg, success_step=HORIZON)
    rew, terminated, truncated, _ = infos[-1]
    assert len(infos) == HORIZON and terminated.item() and not truncated.item()
    torch.testing.assert_close(returns[-1], rew[0] * cfg.ppo.reward_scale)


def test_a_diverged_simulation_ends_as_a_kept_terminal_row_with_reward_zero():
    cfg = _cfg()
    returns, infos, _ = _episode_targets(cfg, nan_step=NAN_STEP)
    rew, terminated, truncated, info = infos[-1]
    assert len(infos) == NAN_STEP and terminated.item() and not truncated.item() and rew.item() == 0.0
    assert torch.isfinite(info["final_obs"]).all()
    torch.testing.assert_close(returns[-1], torch.tensor(0.0))
    assert info["episode"]["nan"].tolist() == [1.0]


def test_switching_off_the_truncation_bootstrap_is_refused():
    pool = _pool()
    try:
        with pytest.raises(ValueError, match="bootstrap_truncation"):
            dexjoco.DexJocoTrainEnv(_cfg("ppo.bootstrap_truncation=false"), pool, CHECKOUT)
    finally:
        pool.close()


def test_a_task_with_another_end_rule_is_refused():
    class OtherRule:
        name = "EVERY_END_TERMINATES"

    with pytest.raises(ValueError, match="SUCCESS_TERMINATES_HORIZON_TRUNCATES"):
        dexjoco.check_task(replace(SPEC, end_semantics=OtherRule()), bootstrap_truncation=True)


def test_stepping_the_training_pool_outside_the_trainer_is_caught_and_resume_is_refused():
    env = dexjoco.DexJocoTrainEnv(_cfg(), _pool(num_envs=2), CHECKOUT)
    try:
        env.reset()
        env.step(torch.zeros(2, env.action_dim))
        assert env.on_iteration(2) == {}
        with pytest.raises(RuntimeError, match="something else stepped the training pool"):
            env.on_iteration(0)
        with pytest.raises(NotImplementedError, match="resuming"):
            env.load_state_dict({})
    finally:
        env.close()


def test_the_evaluator_plays_each_scene_once_on_its_own_pool_and_saves_the_episodes(tmp_path):
    scenes = [EvalScene(scene_seed=10_000_000 + i, policy_seed=i) for i in range(3)]
    pools = []

    def make_pool():
        pools.append(_pool(num_envs=2, success_step=SUCCESS_STEP))
        return pools[-1]

    evaluator = dexjoco.DexJocoEvaluator(make_pool, scenes, tmp_path)
    metrics = evaluator.evaluate(lambda obs: torch.zeros(len(obs), SPEC.action.dim), global_step=64)
    assert metrics["eval/success"] == 1.0 and metrics["eval/episodes"] == 3.0 and metrics["eval/diverged"] == 0.0
    assert metrics["eval/length"] == SUCCESS_STEP and metrics["eval/return"] == 1.0
    saved = json.loads((tmp_path / "evaluation_step_64.json").read_text())
    assert [e["scene"]["scene_seed"] for e in saved["episodes"]] == [s.scene_seed for s in scenes]
    assert all(e["end_cause"] == "SUCCESS" for e in saved["episodes"])
    assert len(pools) == 1 and pools[0]._closed


@pytest.fixture
def fake_pools(monkeypatch):
    """build_pool on the fake simulation; yields the pools built and closes them whatever the test's outcome."""
    pools = []

    def fake_pool(dexjoco_cfg, num_envs, run_seed, device, record_poses=False):
        pools.append(DexJocoVecEnv(fake_sim.FakeFactory(SPEC, success_step=SUCCESS_STEP, success_step_spread=4),
                                   sys.executable, num_envs, run_seed, str(device), record_poses=record_poses))
        return pools[-1]

    monkeypatch.setattr(dexjoco, "build_pool", fake_pool)
    yield pools
    for pool in pools:
        pool.close()


@pytest.fixture
def fake_dexjoco_run(fake_pools, monkeypatch, tmp_path):
    """train() on the fake simulation: pools, checkout and validation scenes faked; everything else real."""
    monkeypatch.setattr(dexjoco, "dexjoco_checkout", lambda worker_python: CHECKOUT)
    monkeypatch.setattr("dexjoco_env.eval_protocol.validation_scenes",
                        lambda task, count: tuple(EvalScene(20_000_000 + i, i) for i in range(count)))

    def run(*overrides):
        cfg = _cfg("env.num_envs=2", "ppo.num_steps=8", "total_steps=48", "ppo.num_minibatches=2",
                   "eval.interval_steps=16", "env.dexjoco.num_eval_envs=2", "env.dexjoco.num_eval_scenes=2",
                   *overrides, run_dir=tmp_path / "run")
        return cfg, train_module.train(cfg)

    return run


def test_a_training_run_uses_the_tasks_gamma_and_the_final_obs_targets(fake_dexjoco_run, fake_pools, monkeypatch):
    calls = []

    def spy_step_targets(rewards, terminated, truncated, info, value_of, gamma, reward_scale, bootstrap_truncation):
        out = storage.step_targets(rewards, terminated, truncated, info, value_of, gamma, reward_scale,
                                   bootstrap_truncation)
        calls.append((rewards, terminated, truncated, value_of(info["final_obs"]), gamma, reward_scale, out))
        return out

    monkeypatch.setattr(train_module, "step_targets", spy_step_targets)
    updates = []
    real_update = PPO.update

    def spy_update(self, buffer, iteration):
        updates.append((buffer.rewards.clone(), buffer.dones.clone(), buffer.returns.clone()))
        return real_update(self, buffer, iteration)

    monkeypatch.setattr(PPO, "update", spy_update)
    cfg, result = fake_dexjoco_run()
    assert result["global_step"] == 48
    assert cfg.diagnostic is False, "a short DexJoCo run trains without diagnostic=true"

    horizon_rows = success_rows = 0
    for rewards, terminated, truncated, final_values, gamma, scale, (scaled, dones, _) in calls:
        assert gamma == TASK_GAMMA
        expected = rewards * scale + torch.where(truncated & ~terminated, gamma * final_values, 0.0)
        torch.testing.assert_close(scaled, expected)
        torch.testing.assert_close(dones, (terminated | truncated).float())
        horizon_rows += int(truncated.sum())
        success_rows += int(terminated.sum())
    assert horizon_rows > 0 and success_rows > 0   # the spread gives both kinds of end
    for rewards, dones, returns in updates:          # an ended row's GAE target is its own (bootstrapped) reward
        ended = dones.bool()
        torch.testing.assert_close(returns[ended], rewards[ended])

    run_dir = Path(cfg.run_dir)
    provenance = json.loads((run_dir / "provenance.json").read_text())
    assert provenance["derived"]["gamma"] == TASK_GAMMA
    planned = cfg.ppo.num_epochs * cfg.ppo.num_minibatches / (cfg.env.num_envs * cfg.ppo.num_steps)
    assert provenance["derived"]["max_updates_per_env_step"] == pytest.approx(planned)
    assert provenance["env"]["kind"] == "dexjoco" and provenance["env"]["spec"]["gamma"] == TASK_GAMMA
    assert provenance["env"]["spec"]["end_semantics"] == "SUCCESS_TERMINATES_HORIZON_TRUNCATES"
    assert provenance["env"]["reward"] == "SuccessReward()"
    assert provenance["env"]["dexjoco_env"]["problems"] == [], "a clean checkout trains without diagnostic=true"
    lines = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert lines[-1]["ppo/updates_per_env_step"] == pytest.approx(lines[-1]["ppo/num_updates"] / 48)
    assert "train/episode_success" in lines[-1] and "eval/success" in lines[-1]
    assert sorted(p.name for p in (run_dir / dexjoco.EVAL_DIRNAME).iterdir()) == [
        "evaluation_step_16.json", "evaluation_step_32.json", "evaluation_step_48.json"]
    assert list(run_dir.rglob("*.npz")) == [], "only the test-scene evaluation saves poses"
    assert len(fake_pools) >= 2   # training and evaluation
    for pool in fake_pools:
        with pytest.raises(RuntimeError, match="record_poses"):
            _ = pool.poses


def test_a_gamma_that_differs_from_the_tasks_stops_the_run(fake_dexjoco_run):
    with pytest.raises(ValueError, match=f"task defines gamma {TASK_GAMMA}"):
        fake_dexjoco_run("ppo.gamma=0.99")


def test_a_start_that_fails_after_the_pool_is_built_closes_the_pool(fake_pools, monkeypatch):
    # catches: simulator workers (about 1.45 GB each) that outlive a refused start
    monkeypatch.setattr(dexjoco, "dexjoco_checkout", lambda worker_python: CHECKOUT)
    with pytest.raises(ValueError, match="bootstrap_truncation"):
        # without evaluation: its scenes come from the simulator checkout, which CI does not have
        dexjoco.make_dexjoco_envs(_cfg("env.num_envs=2", "ppo.bootstrap_truncation=false", "eval.enabled=false"))
    (pool,) = fake_pools
    assert pool._closed


def test_a_checkout_with_problems_is_refused_before_any_pool_is_built(fake_pools, monkeypatch):
    problems = ["uncommitted changes in the simulator package", "the simulator is not at its pinned commit"]
    monkeypatch.setattr(dexjoco, "dexjoco_checkout", lambda worker_python: {**CHECKOUT, "problems": problems})
    with pytest.raises(RuntimeError) as refused:
        dexjoco.make_dexjoco_envs(_cfg())
    message = str(refused.value)
    assert all(problem in message for problem in problems), "the refusal names every problem of the checkout"
    assert "diagnostic=true" in message, "the refusal says how to run anyway"
    assert fake_pools == [], "the checkout is refused before any pool is built"


@pytest.mark.parametrize("problems", [["uncommitted changes in the simulator package"], []],
                         ids=["problems", "clean"])
def test_a_diagnostic_run_trains_and_records_the_checkouts_problems(fake_dexjoco_run, monkeypatch, problems):
    monkeypatch.setattr(dexjoco, "dexjoco_checkout", lambda worker_python: {**CHECKOUT, "problems": problems})
    cfg, result = fake_dexjoco_run("diagnostic=true")
    assert result["global_step"] == cfg.total_steps
    provenance = json.loads((Path(cfg.run_dir) / "provenance.json").read_text())
    assert provenance["env"]["dexjoco_env"]["problems"] == problems
