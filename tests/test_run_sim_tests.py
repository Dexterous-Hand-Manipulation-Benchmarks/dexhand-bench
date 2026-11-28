"""scripts/run_sim_tests.sh against a fake `uv` that collects two test files and records each pytest call."""

import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_sim_tests.sh"
FIRST_FILE = "tests/test_first.py"
SECOND_FILE = "tests/test_second.py"


def run_script(
    tmp_path: Path, collect_output: str, failing_file: str = "", collect_exit: int = 0
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls = tmp_path / "calls"
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        "#!/bin/bash\n"
        'if [[ " $* " == *" --collect-only "* ]]; then\n'
        f"    printf '%b' '{collect_output}'\n"
        f"    exit {collect_exit}\n"
        "fi\n"
        'file="${@: -1}"\n'
        f'echo "$file" >> {calls}\n'
        f'[ "$file" != "{failing_file}" ]\n'
    )
    fake_uv.chmod(0o755)
    result = subprocess.run(
        ["bash", str(SCRIPT), "fasttd3"],
        env={"PATH": f"{fake_bin}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    return result, calls.read_text().split() if calls.exists() else []


def test_each_file_runs_alone_and_a_failing_file_fails_the_run_after_the_rest(tmp_path: Path):
    collected = f"{FIRST_FILE}::test_a\\n{FIRST_FILE}::test_b[x]\\n{SECOND_FILE}::test_c\\n\\n3 tests collected\\n"
    result, calls = run_script(tmp_path, collected, failing_file=FIRST_FILE)

    assert calls == [FIRST_FILE, SECOND_FILE], "each collected file runs once, in its own pytest call"
    assert result.returncode == 1, "a failing file fails the whole run"
    assert f"failed: {FIRST_FILE}" in result.stderr, "the error names the failing file"


@pytest.mark.parametrize(
    ("collect_output", "collect_exit", "error"),
    [
        ("no tests ran\\n", 0, "No sim tests collected for extra 'fasttd3'"),
        ("ERROR tests/test_first.py\\n", 2, "Collecting the sim tests of extra 'fasttd3' failed"),
    ],
    ids=["nothing collected", "collection failed"],
)
def test_a_collection_without_sim_tests_is_an_error(
    tmp_path: Path, collect_output: str, collect_exit: int, error: str
):
    result, calls = run_script(tmp_path, collect_output, collect_exit=collect_exit)

    assert calls == [], "no file runs"
    assert result.returncode == 1
    assert error in result.stderr
