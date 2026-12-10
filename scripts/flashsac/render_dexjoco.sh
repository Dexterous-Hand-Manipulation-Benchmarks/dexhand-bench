#!/bin/bash
# mp4 of a DexJoCo run's checkpoints: the deterministic policy on a few validation scenes, each frame captioned with
# scene, outcome and episode return, so a reviewer can watch for reward hacking.
#
# Usage:  scripts/flashsac/render_dexjoco.sh <run directory | step directory> [--last N] [--scenes K] [--out DIR]
#                                            [--device cuda:0|cpu] [--worker-python PATH]
#   --last N     the newest N checkpoints of a run directory (default 1)
#   --scenes K   validation scenes per video (default 3)
#   --out DIR    default <run directory>/videos; one <step>_success<k>of<K>.mp4 per checkpoint
#
# MuJoCo renders offscreen. On the GPU server only MUJOCO_GL=egl works (this script's default on Linux; osmesa fails
# because libOSMesa is missing, glfw needs a display). A video takes about 30 s per episode that runs to the horizon.
set -e

DHB_EXTRA=flashsac
source "$(dirname "$0")/../common.sh"
if [ "$(uname)" = "Linux" ]; then
    export MUJOCO_GL="${MUJOCO_GL:-egl}"
fi
cd "${DHB_ROOT}/algorithms/FlashSAC" || exit 1
python render_dexjoco.py "$@"
