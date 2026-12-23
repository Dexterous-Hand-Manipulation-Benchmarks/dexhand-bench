#!/bin/bash
# One dexhand-ppo training run on DexMachina's benchmark task, then the evaluation of its final checkpoint.
# Run variables (environment): HAND, CLIP, SEED, PRESET (default | baseline | reppo_budget), WANDB (1/0),
# DIAGNOSTIC (1/0; needs WANDB=0): a run that is not the protocol's (e.g. shorter than the budget) is trained and
# scored into diagnostic_* files instead of being refused.
# Further Hydra overrides are passed through, e.g.:
#   PRESET=reppo_budget SEED=1000 scripts/dexhand_ppo/train.sh ppo.kl_target=0.01
# Smoke test on CPU without W&B:
#   WANDB=0 DIAGNOSTIC=1 scripts/dexhand_ppo/train.sh device=cpu env.num_envs=2 ppo.num_minibatches=2 total_steps=128
set -e
DHB_EXTRA=dexhand-ppo
source "$(dirname "$0")/../common.sh"

HAND="${HAND:-allegro_hand}"
CLIP="${CLIP:-box-30-230}"
SEED="${SEED:-0}"
PRESET="${PRESET:-default}"
WANDB="${WANDB:-1}"
DIAGNOSTIC="${DIAGNOSTIC:-0}"
if [ "${DIAGNOSTIC}" != "0" ] && [ "${DIAGNOSTIC}" != "1" ]; then
    echo "[ERROR] DIAGNOSTIC must be 0 or 1, got '${DIAGNOSTIC}'." >&2
    exit 1
fi
if [ "${DIAGNOSTIC}" = "1" ] && [ "${WANDB}" = "1" ]; then
    # Checked before training: the evaluation would refuse it only after the whole run.
    echo "[ERROR] DIAGNOSTIC=1 needs WANDB=0: a diagnostic score must never reach the run's W&B run." >&2
    exit 1
fi
EXP_NAME="dexhand_ppo_${PRESET}_${HAND}_${CLIP}_seed${SEED}"
RUN_DIR="${DHB_ROOT}/logs/dexhand_ppo/${EXP_NAME}/$(date +%Y-%m-%d_%H-%M-%S)"

WANDB_ARGS=("log.wandb=false")
if [ "${WANDB}" = "1" ]; then
    WANDB_ARGS=("log.wandb=true" "log.project=${WANDB_PROJECT}" "log.group=dexhand_ppo_${PRESET}")
    if [ -n "${WANDB_ENTITY}" ]; then WANDB_ARGS+=("log.entity=${WANDB_ENTITY}"); fi
fi

TRAIN_ARGS=()
EVAL_ARGS=()
if [ "${WANDB}" = "1" ]; then EVAL_ARGS=("--wandb"); fi
if [ "${DIAGNOSTIC}" = "1" ]; then
    TRAIN_ARGS=("diagnostic=true")
    EVAL_ARGS=("--diagnostic")
fi

echo "[INFO] ${EXP_NAME} -> ${RUN_DIR}"
python -m dexhand_ppo.train "preset=${PRESET}" "seed=${SEED}" "env.dexmachina.hand=${HAND}" \
    "env.dexmachina.clip=${CLIP}" "exp_name=${EXP_NAME}" "hydra.run.dir=${RUN_DIR}" "${WANDB_ARGS[@]}" \
    "${TRAIN_ARGS[@]}" "$@"

# The reported score: the final checkpoint on the shared evaluation protocol.
python -m dexhand_ppo.eval_dexmachina --checkpoint "${RUN_DIR}/checkpoints/final.pt" "${EVAL_ARGS[@]}"
