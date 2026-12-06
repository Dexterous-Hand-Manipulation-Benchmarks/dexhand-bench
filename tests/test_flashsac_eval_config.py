"""The evaluation's read-only config: one env per kind, and the env count of the run it evaluates."""
import re
from pathlib import Path

import pytest
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import ReadonlyConfigError

flash_dex = pytest.importorskip("flash_rl.envs.dexmachina", reason="needs the flashsac extra")
from dexmachina.envs.benchmark_task import BENCHMARK_BUDGET_ENV_STEPS, interaction_steps  # noqa: E402

TRAIN_SCRIPT = Path(__file__).parents[1] / "scripts/flashsac/train.sh"
CONFIG_DIR = str(Path(__file__).parents[1] / "algorithms/FlashSAC/configs")
CONFIG_NAME = "flashSAC_base"
# Overrides scripts/flashsac/train.sh passes to the evaluation; env.num_record_envs is set twice there.
TRAIN_SH_OVERRIDES = [
    "env=dexmachina",
    "env.hand=allegro_hand",
    "env.clip=box-30-230",
    "env.retarget_name=para",
    "agent=flashSAC",
    "env.num_record_envs=1",
    "env.num_record_envs=1",
]


def _compose(overrides: list[str]) -> tuple[DictConfig, int]:
    return flash_dex.compose_eval_config(CONFIG_DIR, CONFIG_NAME, overrides)


def test_train_script_overrides_compose_with_the_reported_env_count():
    cfg, train_env_scale = _compose(TRAIN_SH_OVERRIDES)
    assert train_env_scale == flash_dex.REPORTED_NUM_TRAIN_ENVS
    assert (cfg.env.num_train_envs, cfg.env.num_eval_envs, cfg.env.num_record_envs) == (1, 1, 1)


def test_train_env_scale_follows_num_train_envs():
    num_train_envs = 512
    cfg, train_env_scale = _compose([*TRAIN_SH_OVERRIDES, f"num_train_envs={num_train_envs}"])
    assert train_env_scale == num_train_envs
    assert cfg.env.num_train_envs == 1


def test_composed_config_is_read_only():
    cfg, _ = _compose(TRAIN_SH_OVERRIDES)
    with pytest.raises(ReadonlyConfigError):
        cfg.env.num_train_envs = 2


def test_env_config_reads_a_read_only_config():
    cfg, _ = _compose(TRAIN_SH_OVERRIDES)
    assert OmegaConf.is_readonly(cfg.env)
    config = flash_dex.DexmachinaEnvConfig.from_hydra(cfg.env, cfg.env.env_name)
    assert config.clip == "box-30-230"


def _train_script_value(name: str) -> int:
    match = re.search(rf"^{name}=([\d_]+)\s*$", TRAIN_SCRIPT.read_text(), re.MULTILINE)
    assert match, f"{name} is not set to a number in {TRAIN_SCRIPT}"
    return int(match.group(1).replace("_", ""))


def test_eval_resolver_computes_int_and_arithmetic_expressions():
    assert flash_dex.evaluate_expression("int(3 * 4) / 2") == 6


def test_eval_resolver_rejects_names_other_than_int():
    with pytest.raises(NameError, match="__import__"):
        flash_dex.evaluate_expression("__import__('os').getcwd()")


def test_train_script_trains_the_task_budget_rounded_up_to_whole_interaction_steps():
    num_envs = _train_script_value("NUM_TRAIN_ENVS")
    assert num_envs == flash_dex.REPORTED_NUM_TRAIN_ENVS
    assert _train_script_value("NUM_ENV_STEPS") == interaction_steps(BENCHMARK_BUDGET_ENV_STEPS, num_envs) * num_envs
