#!/usr/bin/env bash
# 8 x Ascend 910B, Qwen3.5-9B, prefiltered DeepEyes data.
set -euo pipefail
unset LOCAL_RANK RANK WORLD_SIZE
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export VERL_ROOT=${VERL_ROOT:-$(cd "$HERE/../.." && pwd)}
if [[ -f "$VERL_ROOT/../verl/trainer/main_ppo.py" && ! -f "$VERL_ROOT/verl/trainer/main_ppo.py" ]]; then
    VERL_ROOT=$(cd "$VERL_ROOT/.." && pwd)
fi
: "${LLM_AS_A_JUDGE_BASE:?Set the OpenAI-compatible judge URL including /v1}"
export PYTHON=$(command -v "${PYTHON:-python3}")
export DATASET_DIR=${DATASET_DIR:-"$HOME/data/deepeyes"}
export TRAIN_FILE=${TRAIN_FILE:-"$DATASET_DIR/train.filtered_8192.parquet"}
export VAL_FILE=${VAL_FILE:-"$DATASET_DIR/val.filtered_8192.parquet"}
export TOOL_CONFIG_PATH="$HERE/configs/image_zoom_in_910b.yaml"
export PROJECT_NAME=${PROJECT_NAME:-DeepEyes-910B}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-grpo-9b-$(date +%Y%m%d_%H%M%S)}
export FILTER_WORKERS=${FILTER_WORKERS:-96}
export SAVE_FREQ=${SAVE_FREQ:-5}
export TEST_FREQ=${TEST_FREQ:-80}
export VERL_ZERO_VAR_ABORT_STEPS=${VERL_ZERO_VAR_ABORT_STEPS:-5}
export VLLM_USE_AOT_COMPILE=0
# Also support a second checkout at verl/recipe/verl-recipe.
import_root=$VERL_ROOT
if [[ ! "$VERL_ROOT/recipe/deepeyes" -ef "$HERE" ]]; then
    import_root=$(mktemp -d)
    trap 'rm -f "$import_root/recipe"; rmdir "$import_root"' EXIT
    ln -s "$(dirname "$HERE")" "$import_root/recipe"
fi
export PYTHONPATH="$import_root:$VERL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
overrides=(
    "ray_kwargs.ray_init.runtime_env.py_executable=$PYTHON"
    "+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH='$PYTHONPATH'"
    '+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_USE_AOT_COMPILE="0"'
    "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_ZERO_VAR_ABORT_STEPS='${VERL_ZERO_VAR_ABORT_STEPS}'"
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0
    algorithm.rollout_correction.bypass_mode=True
    actor_rollout_ref.actor.use_torch_compile=True
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${PPO_MICRO_PER_GPU:-1}"
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=0.001
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    data.filter_overlong_prompts=False
    data.tool_config_path="$TOOL_CONFIG_PATH"
)
if [[ "${OFFLOAD:-1}" == 0 ]]; then
    overrides+=(
        actor_rollout_ref.actor.fsdp_config.offload_policy=False
        actor_rollout_ref.actor.fsdp_config.param_offload=False
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
        actor_rollout_ref.ref.fsdp_config.param_offload=False
        actor_rollout_ref.ref.fsdp_config.offload_policy=False
    )
fi
if [[ "${SMOKE:-0}" == 1 ]]; then
    export TRAIN_BATCH_SIZE=8 PPO_MINI_BATCH_SIZE=8 SAVE_FREQ=1 TEST_FREQ=1000
    overrides+=(trainer.total_training_steps=1)
fi
if [[ -n "${RESUME_FROM_PATH:-}" ]]; then
    overrides+=(trainer.resume_mode=resume_path trainer.resume_from_path="$RESUME_FROM_PATH")
fi
bash "$HERE/run_deepeyes_grpo_qwen3_5_9b.sh" "${overrides[@]}" "$@"
