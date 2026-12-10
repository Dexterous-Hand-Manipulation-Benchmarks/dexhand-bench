"""dexhand-ppo's lab variant (env=dexmachina_lab): the benchmark task with the lab report's curriculum schedule and
random-start share, set through env.dexmachina.spec_overrides; everything else stays the benchmark task's."""
import json
from dataclasses import fields, replace
from pathlib import Path

import pytest

dex = pytest.importorskip("dexhand_ppo.envs.dexmachina", reason="needs the dexhand-ppo extra")
from dexhand_ppo.config import register_configs  # noqa: E402
from dexmachina.envs.benchmark_task import RunChoices, benchmark_spec  # noqa: E402
from dexmachina.envs.factory import task_hash  # noqa: E402
from dexmachina.envs.spec import EnvSpec  # noqa: E402
from hydra import compose, initialize_config_module  # noqa: E402
from hydra.core.global_hydra import GlobalHydra  # noqa: E402
from omegaconf import OmegaConf, open_dict  # noqa: E402

register_configs()

# Not the config defaults, so a run spec that ignored the run's own seed or env count would show.
SEED, NUM_ENVS = 3, 8
LAB_SPEC_VALUES = {"curr_schedule": "uniform", "rand_init_ratio": 0.0}  # the spec's two lab settings


def _cfg(*overrides, env="dexmachina", num_envs=NUM_ENVS, run_dir="unused"):
    GlobalHydra.instance().clear()
    with initialize_config_module(config_module="dexhand_ppo.configs", version_base="1.3"):
        cfg = compose(config_name="config", overrides=[f"env={env}", "device=cpu", f"seed={SEED}",
                                                       f"env.num_envs={num_envs}", *overrides])
    with open_dict(cfg):
        cfg.run_dir = str(run_dir)
    return cfg


def _with_overrides(overrides):
    """The default env with spec overrides, set from the command line as a run sets them."""
    return _cfg(*(f"+env.dexmachina.spec_overrides.{key}={value}" for key, value in overrides.items()))


def _benchmark(cfg):
    d = cfg.env.dexmachina
    return benchmark_spec(RunChoices(hand=d.hand, clip=d.clip, seed=cfg.seed, num_envs=cfg.env.num_envs))


def _differing_fields(a, b):
    return {f.name for f in fields(EnvSpec) if getattr(a, f.name) != getattr(b, f.name)}


def test_the_default_env_has_no_spec_overrides_and_runs_the_benchmark_task():
    cfg = _cfg()
    assert OmegaConf.to_container(cfg.env.dexmachina.spec_overrides) == {}
    assert dex.run_spec(cfg) == _benchmark(cfg)


def test_the_lab_env_changes_only_curr_schedule_and_rand_init_ratio():
    cfg = _cfg(env="dexmachina_lab")
    spec = dex.run_spec(cfg)
    assert _differing_fields(spec, _benchmark(cfg)) == set(LAB_SPEC_VALUES)
    assert spec == replace(_benchmark(cfg), **LAB_SPEC_VALUES)


def test_the_lab_env_config_is_the_benchmark_env_config_plus_the_overrides():
    lab = OmegaConf.to_container(_cfg(env="dexmachina_lab"))
    benchmark = OmegaConf.to_container(_cfg())
    assert lab["env"]["dexmachina"].pop("spec_overrides") == LAB_SPEC_VALUES
    assert benchmark["env"]["dexmachina"].pop("spec_overrides") == {}
    assert lab == benchmark


def test_the_lab_variant_is_scored_on_the_benchmark_eval_task():
    assert task_hash(dex.run_spec(_cfg(env="dexmachina_lab"))) == task_hash(dex.run_spec(_cfg()))


def test_an_override_key_that_is_not_an_envspec_field_is_refused_by_name():
    cfg = _with_overrides({"rand_init_ration": 0.0})
    with pytest.raises(ValueError, match="rand_init_ration") as error:
        dex.run_spec(cfg)
    assert "spec_overrides" in str(error.value)


@pytest.mark.parametrize("key", ["hand", "clip", "seed", "num_envs"])
def test_a_run_choice_in_the_overrides_is_refused_even_with_the_runs_own_value(key):
    cfg = _cfg()
    own_value = {"hand": cfg.env.dexmachina.hand, "clip": cfg.env.dexmachina.clip, "seed": cfg.seed,
                 "num_envs": cfg.env.num_envs}[key]
    with pytest.raises(ValueError, match=key):
        dex.run_spec(_with_overrides({key: own_value}))


def test_an_override_value_reaches_the_spec_unchanged():
    cfg = _with_overrides({"rand_init_ratio": 0.5})
    assert dex.run_spec(cfg) == replace(_benchmark(cfg), rand_init_ratio=0.5)


def test_an_override_with_the_benchmark_value_gives_the_benchmark_spec():
    cfg = _cfg()
    same = _with_overrides({"rand_init_ratio": _benchmark(cfg).rand_init_ratio})
    assert dex.run_spec(same) == _benchmark(cfg)


def test_a_lab_checkpoint_belongs_to_its_run_by_its_saved_config_and_env_spec():
    from dexhand_ppo.eval_dexmachina import check_checkpoint_belongs_to_run

    cfg = _cfg(env="dexmachina_lab")
    # what config.json and env_spec.json hold, read back the way the checkpoint evaluation reads them
    saved_cfg = OmegaConf.create(json.loads(json.dumps(OmegaConf.to_container(cfg, resolve=True))))
    saved_spec = EnvSpec.from_json(dex.run_spec(cfg).to_json())
    assert dex.run_spec(saved_cfg) == saved_spec == replace(_benchmark(cfg), **LAB_SPEC_VALUES)
    check_checkpoint_belongs_to_run(saved_cfg, saved_spec)


def _sim_cfg(tmp_path):
    return _cfg("total_steps=32", "ppo.num_steps=8", "ppo.num_minibatches=2", "eval.interval_steps=16",
                "checkpoint.interval_steps=16", env="dexmachina_lab", num_envs=2, run_dir=tmp_path / "run")


@pytest.mark.sim
def test_the_lab_training_env_runs_the_gated_curriculum_without_random_starts(genesis_cpu, isolated_hand_cfgs,
                                                                               tmp_path):
    cfg = _sim_cfg(tmp_path)
    train_env = dex.DexMachinaTrainEnv(cfg)
    try:
        spec = train_env.spec
        curriculum = train_env.env.curriculum
        assert curriculum.schedule == "uniform"
        assert curriculum.zero_epoch == spec.max_epochs - spec.num_zero_epoch == 9000
        assert train_env.env.rand_init_ratio == 0.0
    finally:
        train_env.close()


@pytest.mark.sim
def test_a_short_lab_training_run_records_the_overridden_spec_and_evaluates_as_the_benchmark_task(
        genesis_cpu, isolated_hand_cfgs, tmp_path, monkeypatch):
    from dexhand_ppo.eval_dexmachina import main as evaluate_checkpoint
    from dexhand_ppo.train import train
    from dexmachina.envs.base_env import BaseEnv
    from dexmachina.envs.run_spec import load_run_spec

    epochs = []
    set_curriculum = BaseEnv.set_curriculum

    def recording_set_curriculum(env, epoch_num):
        epochs.append(epoch_num)
        return set_curriculum(env, epoch_num)

    monkeypatch.setattr(BaseEnv, "set_curriculum", recording_set_curriculum)
    cfg = _sim_cfg(tmp_path)
    benchmark = _benchmark(cfg)
    expected = replace(benchmark, **LAB_SPEC_VALUES)
    assert train(cfg)["global_step"] == 32

    # epoch = global_step * Emax // total env steps, one call per iteration (16 env steps each)
    steps_per_iteration = cfg.env.num_envs * cfg.ppo.num_steps
    normalised = {k * steps_per_iteration * expected.max_epochs // cfg.total_steps for k in range(3)}
    assert epochs and set(epochs) <= normalised
    run_dir = Path(cfg.run_dir)
    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert metrics[-1]["curriculum/epoch"] == epochs[-1]

    provenance = json.loads((run_dir / "provenance.json").read_text())
    assert EnvSpec.from_json(json.dumps(provenance["env"]["spec"])) == expected
    assert provenance["env"]["task_hash"] == task_hash(benchmark)
    assert load_run_spec(run_dir / "checkpoints").spec == expected
    config = json.loads((run_dir / "config.json").read_text())
    assert config["env"]["dexmachina"]["spec_overrides"] == LAB_SPEC_VALUES

    # the checkpoint evaluation accepts the checkpoint as this run's and scores the benchmark's eval task
    evaluate_checkpoint(["--checkpoint", str(run_dir / "checkpoints" / "final.pt")])
    result_file, = (run_dir / "checkpoints").glob("benchmark_final_*.json")
    assert json.loads(result_file.read_text())["provenance"]["benchmark/task_hash"] == task_hash(benchmark)
