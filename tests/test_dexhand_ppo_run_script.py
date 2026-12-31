"""scripts/dexhand_ppo/train.sh marks a DIAGNOSTIC=1 run as diagnostic for the training, not only for the evaluation.

The real script runs against a temporary copy of the layout it needs, with a fake ``uv`` first on PATH that records
the arguments of every command.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parents[1]
CALLER_OVERRIDES = ["env.num_envs=2", "total_steps=128"]

FAKE_UV = r"""#!/bin/bash
if [ "$1 $2 $3 $4 $5 $6" != "run --project $FAKE_ROOT --exact --extra dexhand-ppo" ]; then
    echo "fake uv: unexpected call: $*" >&2
    exit 99
fi
shift 6
case "$1 $2 $3" in
    "dexhand-bench env ")
        echo "export WANDB_PROJECT=fake-project" ;;
    "python -m dexhand_ppo.train" | "python -m dexhand_ppo.eval_dexmachina")
        printf '%s\t' "$@" >> "$FAKE_LOG"
        echo >> "$FAKE_LOG" ;;
    *)
        echo "fake uv: unexpected command: $*" >&2
        exit 99 ;;
esac
"""


def _training_args(tmp_path: Path, diagnostic: str) -> list[str]:
    """The arguments train.sh gives `python -m dexhand_ppo.train` with DIAGNOSTIC=`diagnostic` and WANDB=0."""
    root = tmp_path / "repo"
    (root / "scripts/dexhand_ppo").mkdir(parents=True)
    shutil.copy(REPO_ROOT / "scripts/common.sh", root / "scripts/common.sh")
    shutil.copy(REPO_ROOT / "scripts/dexhand_ppo/train.sh", root / "scripts/dexhand_ppo/train.sh")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "uv").write_text(FAKE_UV)
    (bin_dir / "uv").chmod(0o755)
    log = tmp_path / "calls.log"
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path), "FAKE_ROOT": str(root), "FAKE_LOG": str(log),
           "WANDB": "0", "DIAGNOSTIC": diagnostic}
    result = subprocess.run(["bash", str(root / "scripts/dexhand_ppo/train.sh"), *CALLER_OVERRIDES], env=env,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    calls = [line.rstrip("\t").split("\t") for line in log.read_text().splitlines()]
    (training,) = [call for call in calls if call[2] == "dexhand_ppo.train"]
    return training[3:]


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_train_sh_passes_diagnostic_to_the_training_only_when_asked(tmp_path):
    for diagnostic, expected in (("1", ["diagnostic=true"]), ("0", [])):
        (tmp_path / diagnostic).mkdir()
        args = _training_args(tmp_path / diagnostic, diagnostic)
        assert [a for a in args if a.lstrip("+").startswith("diagnostic=")] == expected, (
            f"DIAGNOSTIC={diagnostic}, training got {args}")
        assert [a for a in args if a in CALLER_OVERRIDES] == CALLER_OVERRIDES, (
            f"the caller's overrides did not reach the training: {args}")
