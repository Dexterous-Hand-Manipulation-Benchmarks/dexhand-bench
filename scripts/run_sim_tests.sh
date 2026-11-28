#!/bin/bash
# Runs the simulator tests of one uv extra, one pytest process per test file.
# A single process that builds many Genesis envs segfaults inside taichi once enough envs were built; one file per
# process stays well below that.
# usage (from the repository root): scripts/run_sim_tests.sh <extra>
set -uo pipefail

extra=${1:?usage: scripts/run_sim_tests.sh <extra>}
collected=$(uv run --exact --extra "$extra" pytest -m sim --collect-only -q) || {
    echo "$collected" >&2
    echo "[ERROR] Collecting the sim tests of extra '$extra' failed (output above)." >&2
    exit 1
}
files=$(grep '::' <<<"$collected" | cut -d: -f1 | sort -u)
if [ -z "$files" ]; then
    echo "[ERROR] No sim tests collected for extra '$extra'; is the extra name right?" >&2
    exit 1
fi

failed=()
for file in $files; do
    echo "=== $file"
    uv run --exact --extra "$extra" pytest -m sim -v "$file" || failed+=("$file")
done
if [ ${#failed[@]} -gt 0 ]; then
    echo "[ERROR] Sim test files that failed: ${failed[*]}" >&2
    exit 1
fi
