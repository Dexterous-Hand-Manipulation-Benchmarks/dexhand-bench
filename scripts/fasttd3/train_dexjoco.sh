#!/bin/bash
# FastTD3 on DexJoCo-X: trains each seed, then scores its final.pt on the task's test scenes.
# The workers run in the simulator's own environment (environments/dexjoco/README.md, "Setup"): put its interpreter
# into configs/local.yaml as dexjoco.worker_python.

set -e
DHB_EXTRA=fasttd3
source "$(dirname "$0")/../common.sh"

WORKER_PYTHON="$(uv run --project "${DHB_ROOT}" --exact --extra "${DHB_EXTRA}" dexhand-bench config dexjoco.worker_python)"
if [[ "$WORKER_PYTHON" != /* || ! -x "$WORKER_PYTHON" ]]; then
    echo "[ERROR] dexjoco.worker_python is '${WORKER_PYTHON}', which is no absolute path of an executable: the env workers cannot start. Set" >&2
    echo "        it in configs/local.yaml to the python of the environment where dexjoco_env has its sim extra." >&2
    exit 1
fi

# FastTD3 + SimbaV2; run the script with AGENT=fasttd3 for plain FastTD3.
source "${DHB_ROOT}/scripts/fasttd3/agent_args.sh"

cd "${DHB_ROOT}/algorithms/FastTD3" || exit 1

# Budget, replay, discount and critic support are not set here: they are the defaults of DexJoCoArgs
# (fast_td3/hyperparams.py) or follow from the task.
REWARD="success"
hand="inspire"
task="pick_bucket"
seeds=( 0 1000 2000 )

for seed in "${seeds[@]}"; do
    run_exp_name="dexjoco_${AGENT}_${hand}_${task}_${REWARD}_seed${seed}"

    echo "[START] Training ${run_exp_name} (Agent: ${AGENT})"
    python fast_td3/train.py \
        --env_name "dexjoco|${hand}|${task}" \
        --worker_python "${WORKER_PYTHON}" \
        --reward "${REWARD}" \
        "${AGENT_ARGS[@]}" \
        --exp_name "${run_exp_name}" \
        --project "${WANDB_PROJECT}" \
        --group_name "${GROUP_NAME}_DexJoCo" \
        --seed "${seed}"

    LATEST_TS_DIR=$(ls -td "models/FastTD3/${run_exp_name}"/*/ 2>/dev/null | head -n 1)
    FINAL_CKPT="${LATEST_TS_DIR}final.pt"
    if [ ! -f "$FINAL_CKPT" ]; then
        echo "[ERROR] '${FINAL_CKPT}' is missing: training of ${run_exp_name} did not finish." >&2
        exit 1
    fi

    echo "[START] Scoring ${FINAL_CKPT} on the test scenes"
    python fast_td3/eval_dexjoco.py --checkpoint "$FINAL_CKPT" --wandb || {
        echo "[ERROR] Scoring ${FINAL_CKPT} failed. To score only it again, from algorithms/FastTD3 (first delete the" >&2
        echo "        dexjoco_test_scenes_* file next to it if this attempt wrote one):" >&2
        echo "        python fast_td3/eval_dexjoco.py --checkpoint ${FINAL_CKPT} --wandb" >&2
        exit 1
    }
done

echo "[FINISHED] All FastTD3 DexJoCo runs are trained and scored."
