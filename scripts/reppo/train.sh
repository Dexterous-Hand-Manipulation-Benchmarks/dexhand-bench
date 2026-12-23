#!/bin/bash
# One REPPO training run on DexMachina's benchmark task, then the evaluation of its checkpoints.
# Run variables (environment): HAND, CLIP, SEED, WANDB (1/0),
# DIAGNOSTIC (1/0; needs WANDB=0): a run that is not the protocol's (e.g. shorter than the budget) is trained and
# scored into diagnostic_* files instead of being refused.
# The settings are in algorithms/reppo/config/reppo_dexmachina.yaml. Further Hydra overrides are passed through, e.g.:
#   SEED=1000 HAND=xhand scripts/reppo/train.sh hyperparameters.kl_bound=0.05
# Smoke test on CPU without W&B:
#   WANDB=0 DIAGNOSTIC=1 scripts/reppo/train.sh env.device=cpu hyperparameters.num_envs=2 hyperparameters.num_steps=16 \
#       hyperparameters.num_mini_batches=2 hyperparameters.num_eval=2 hyperparameters.total_time_steps=128
set -e
DHB_EXTRA=reppo
source "$(dirname "$0")/../common.sh"

HAND="${HAND:-allegro_hand}"
CLIP="${CLIP:-box-30-230}"
SEED="${SEED:-0}"
WANDB="${WANDB:-1}"
DIAGNOSTIC="${DIAGNOSTIC:-0}"
for name in WANDB DIAGNOSTIC; do
    if [ "${!name}" != "0" ] && [ "${!name}" != "1" ]; then
        echo "[ERROR] ${name} must be 0 or 1, got '${!name}'." >&2
        exit 1
    fi
done
if [ "${DIAGNOSTIC}" = "1" ] && [ "${WANDB}" = "1" ]; then
    # Checked before training: the evaluation would refuse it only after the whole run.
    echo "[ERROR] DIAGNOSTIC=1 needs WANDB=0: a diagnostic score must never reach the run's W&B run." >&2
    exit 1
fi
for override in "$@"; do
    if [[ "${override}" =~ ^\+*diagnostic= ]]; then
        echo "[ERROR] Use DIAGNOSTIC=1 instead of ${override}: the evaluation has to know it too." >&2
        exit 1
    fi
done
EXP_NAME="reppo_${HAND}_${CLIP}_seed${SEED}"
RUN_DIR="${DHB_ROOT}/logs/reppo/${EXP_NAME}/$(date +%Y-%m-%d_%H-%M-%S)"

TRAIN_ARGS=("wandb.mode=disabled")
EVAL_ARGS=()
if [ "${WANDB}" = "1" ]; then
    TRAIN_ARGS=("wandb.mode=online" "wandb.project=${WANDB_PROJECT}")
    if [ -n "${WANDB_ENTITY}" ]; then TRAIN_ARGS+=("wandb.entity=${WANDB_ENTITY}"); fi
    EVAL_ARGS=("--wandb")
fi
if [ "${DIAGNOSTIC}" = "1" ]; then
    TRAIN_ARGS+=("diagnostic=true")
    EVAL_ARGS=("--diagnostic")
fi

echo "[INFO] ${EXP_NAME} -> ${RUN_DIR}"
python -m src.jaxrl.reppo --config-name reppo_dexmachina "seed=${SEED}" "env.hand=${HAND}" "env.clip=${CLIP}" \
    "+exp_name=${EXP_NAME}" "hydra.run.dir=${RUN_DIR}" "${TRAIN_ARGS[@]}" "$@"

# The reported score (final checkpoint) and the learning curve on the shared evaluation protocol.
python -m src.jaxrl.eval_dexmachina --run-dir "${RUN_DIR}" "${EVAL_ARGS[@]}"
