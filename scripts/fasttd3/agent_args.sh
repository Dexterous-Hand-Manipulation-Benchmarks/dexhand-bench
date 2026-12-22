# The agent the training scripts use, and the settings it trains with. SimbaV2 is the default; to switch it off:
#
#   AGENT=fasttd3 bash scripts/fasttd3/<script>.sh
#
# Sourced after common.sh; sets AGENT, AGENT_ARGS (for train.py) and GROUP_NAME (the W&B group).
AGENT="${AGENT:-fasttd3_simbav2}"

case "${AGENT}" in
    fasttd3_simbav2)
        GROUP_NAME="FastTD3_SimbaV2"
        AGENT_ARGS=(
            "--agent" "${AGENT}"
            "--actor_hidden_dim" "256"
            "--critic_hidden_dim" "512"
            "--actor_num_blocks" "1"
            "--critic_num_blocks" "2"
            "--actor_learning_rate_end" "3e-5"
            "--critic_learning_rate_end" "3e-5"
            "--weight_decay" "0.0"
        )
        ;;
    fasttd3)
        GROUP_NAME="FastTD3"
        AGENT_ARGS=(
            "--agent" "${AGENT}"
            "--actor_hidden_dim" "512"
            "--critic_hidden_dim" "1024"
        )
        ;;
    *)
        echo "[ERROR] AGENT is '${AGENT}', which is no FastTD3 agent: use fasttd3_simbav2 or fasttd3." >&2
        exit 1
        ;;
esac
