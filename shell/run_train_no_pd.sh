#!/usr/bin/env bash
# Megatron + V1 colocate_async training for the uni_agent task-runner recipe.
#
# v0.10.0-native launch: uses the bundled `ppo_megatron_trainer` config (no
# --config-path / hydra.searchpath) and dispatches every sample through the
# uni_agent framework task runner
# (`uni_agent.framework.task_runner.run_task`, dispatch_mode=ray_task).
# Per-task runtime config comes from TASK_CONFIG (swe-marathon on the
# openyuanrong sandbox with a gateway reverse tunnel at proxy_port).
#
# Usage:
#   bash shell/run_train_no_pd.sh
#
# All configurable via environment variables (see defaults below).

set -euo pipefail

# GDN runs on the pure-torch deterministic path; TE attention must then only
# use deterministic algorithms (matches V1 GDN torch-path behaviour).
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-/efs_rl/n30068855/agenticrl_v3/uni-agent}"
cd "${REPO_ROOT}"

# ── Model & data ─────────────────────────────────────────────────────────
MODEL_PATH="${MODEL_PATH:-/efs_rl/n30068855/agenticrl/models/Qwen3.5-35B-A3B-yarn4}"
TRAIN_DATA="${TRAIN_DATA:-/efs_rl/n30068855/agenticrl/data/swe_marathon_train_v2.parquet}"
VAL_DATA="${VAL_DATA:-/efs_rl/n30068855/agenticrl/data/swe_marathon_train_v2.parquet}"
TASK_CONFIG="${TASK_CONFIG:-examples/claude_code_swe_task/task_config_swe_marathon_openyuanrong.yaml}"
RUNTIME_ENV="${RUNTIME_ENV:-}"

# ── V1 unified trainer ───────────────────────────────────────────────────
CONFIG_NAME="${CONFIG_NAME:-ppo_megatron_trainer}"
TRAINER_MODE="${TRAINER_MODE:-colocate_async}"
NUM_WARMUP_BATCHES="${NUM_WARMUP_BATCHES:-1}"
RAY_SUBMIT_MODE="${RAY_SUBMIT_MODE:-local}"
RAY_INIT_ADDRESS="${RAY_INIT_ADDRESS:-auto}"
RAY_STATUS_TIMEOUT="${RAY_STATUS_TIMEOUT:-5}"

# ── Hardware ─────────────────────────────────────────────────────────────
NNODES="${NNODES:-${NNODES_TRAIN:-1}}"
PHYSICAL_GPUS_PER_NODE="${PHYSICAL_GPUS_PER_NODE:-16}"
if [[ "${TRAINER_MODE}" == "separate_async" ]]; then
    N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-${TRAIN_NGPUS_PER_NODE:-8}}"
    ROLLOUT_NNODES="${ROLLOUT_NNODES:-${NNODES_ROLLOUT:-${NNODES}}}"
    ROLLOUT_NGPUS_PER_NODE="${ROLLOUT_NGPUS_PER_NODE:-${NGPUS_PER_NODE_ROLLOUT:-8}}"
else
    N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-${TRAIN_NGPUS_PER_NODE:-${PHYSICAL_GPUS_PER_NODE}}}"
    ROLLOUT_NNODES="${ROLLOUT_NNODES:-${NNODES_ROLLOUT:-0}}"
    ROLLOUT_NGPUS_PER_NODE="${ROLLOUT_NGPUS_PER_NODE:-${NGPUS_PER_NODE_ROLLOUT:-${N_GPUS_PER_NODE}}}"
fi

# ── Algorithm ────────────────────────────────────────────────────────────
CLIP_RATIO_LOW="${CLIP_RATIO_LOW:-0.2}"
CLIP_RATIO_HIGH="${CLIP_RATIO_HIGH:-0.28}"
ACTOR_LR="${ACTOR_LR:-1e-6}"
ADV_ESTIMATOR="${ADV_ESTIMATOR:-grpo}"

# ── Sequence lengths ─────────────────────────────────────────────────────
PROMPT_LENGTH="${PROMPT_LENGTH:-4096}"
RESPONSE_LENGTH="${RESPONSE_LENGTH:-65536}"
MAX_MODEL_LEN=$((PROMPT_LENGTH + RESPONSE_LENGTH))

# ── Rollout parameters ───────────────────────────────────────────────────
ENGINE="${ENGINE:-vllm}"
GEN_TP="${GEN_TP:-${TP:-4}}"
N="${N:-8}"
TEMPERATURE="${TEMPERATURE:-0.6}"
TOP_P="${TOP_P:-0.9}"
TOP_K="${TOP_K:--1}"
ROLLOUT_GPU_MEM_UTIL="${ROLLOUT_GPU_MEM_UTIL:-0.75}"
ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-256}"
UPDATE_WEIGHTS_BUCKET_MB="${UPDATE_WEIGHTS_BUCKET_MB:-2048}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-135168}"  # align v1: verl default 135168

# ── Megatron training parallelism ────────────────────────────────────────
TRAIN_TP="${TRAIN_TP:-${TP:-2}}"
TRAIN_PP="${TRAIN_PP:-1}"
TRAIN_CP="${TRAIN_CP:-4}"
TRAIN_EP="${TRAIN_EP:-8}"
TRAIN_ETP="${TRAIN_ETP:-1}"
# Router logits are computed in bf16 by default (moe_router_dtype=None). Megatron itself
# warns for >=32 experts without fp32 routing; with 256 experts the bf16 logits lose
# inter-expert resolution and top-k can degenerate. fp32 routing costs only
# tokens*num_experts*4 bytes (~64 MiB at 1M tokens / 16 EP ranks).
MOE_ROUTER_DTYPE="${MOE_ROUTER_DTYPE:-fp32}"
# 1M token MoE dispatch/combine transient buffer is the peak allocation in
# backward recompute. moe_expert_capacity_factor + moe_pad_expert_input_to_capacity
# caps the per-expert receive buffer at capacity*num_experts (fixed), which bounds
# the torch.cat in combine_preprocess. Set capacity factor >=1; 1.0 = drop tokens
# beyond the per-expert mean (max memory relief, some token loss). 0/empty disables.
MOE_EXPERT_CAPACITY_FACTOR="${MOE_EXPERT_CAPACITY_FACTOR:-0.5}"
MOE_PAD_TO_CAPACITY="${MOE_PAD_TO_CAPACITY:-false}"
# MoE routers are cheap to recompute and their expert-permute buffers are the
# largest single allocation at 1M tokens, so recompute as many PP-stage layers as
# the stage owns (40 layers / pp 8 = 5). Set to 1 for max throughput.
RECOMPUTE_NUM_LAYERS="${RECOMPUTE_NUM_LAYERS:-5}"
OFFLOAD="${OFFLOAD:-True}"
OPTIMIZER_OFFLOAD_FRACTION="${OFFLOAD_FRACTION:-1.0}"
USE_MBRIDGE="${USE_MBRIDGE:-True}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-4}"

# ── Agent parameters (V2 task runner) ────────────────────────────────────
# AGENT_MAX_TURNS is the agent's per-task turn budget (consumed via the task
# YAML by ClaudeCodeAgent); every sample runs as a framework task.
RUNNER="${RUNNER:-task}"
AGENT_MAX_TURNS="${AGENT_MAX_TURNS:-40}"
AGENT_RUNNER_FQN="uni_agent.framework.task_runner.run_task"
SWE_AGENT_RUN_TIMEOUT="${SWE_AGENT_RUN_TIMEOUT:-3600}"
SWE_AGENT_EVAL_TIMEOUT="${SWE_AGENT_EVAL_TIMEOUT:-1800}"
GATEWAY_COUNT="${GATEWAY_COUNT:-8}"
MAX_CONCURRENT_SESSIONS="${MAX_CONCURRENT_SESSIONS:-96}"
NUM_AGENT_WORKERS="${NUM_AGENT_WORKERS:-64}"
TRAJECTORY_SELECTION="${TRAJECTORY_SELECTION:-longest}"
MASK_UNFINISHED_EPISODE="${MASK_UNFINISHED_EPISODE:-False}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$(basename "${MODEL_PATH}")}"
PROJECT_NAME="${PROJECT_NAME:-tcx_claude_code}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-tcx_claude_code_20261111_1148}"   # tcx_claude_code_$(date +%Y%m%d_%H%M)
JOB_LOG_DIR="${JOB_LOG_DIR:-/efs_rl/n30068855/agenticrl_v3/logs/${PROJECT_NAME}/${EXPERIMENT_NAME}}"
CKPTS_DIR="${CKPTS_DIR:-/efs_rl/n30068855/agenticrl_v3/checkpoints/${PROJECT_NAME}/${EXPERIMENT_NAME}}"
SKIP_ROLLOUT_TQ_ENABLE="${SKIP_ROLLOUT_TQ_ENABLE:-False}"
SKIP_ROLLOUT_TQ_DUMP_DIR="${SKIP_ROLLOUT_TQ_DUMP_DIR:-/efs_rl/n30068855/agenticrl_v3/logs/rollout_dump}"
SKIP_ROLLOUT_TQ_STEPS="${SKIP_ROLLOUT_TQ_STEPS:-[1,2,3,4,5]}"
SKIP_ROLLOUT_TQ_ACTION="${SKIP_ROLLOUT_TQ_ACTION:-cache}"
AGENT_LOG_DIR="${AGENT_LOG_DIR:-${JOB_LOG_DIR}/agents}"
LOG_FILE="${LOG_FILE:-${JOB_LOG_DIR}/train.log}"
mkdir -p "${CKPTS_DIR}" "${AGENT_LOG_DIR}" "${JOB_LOG_DIR}"
RUNNER_ARGS=(
    "++actor_rollout_ref.rollout.agent.agent_loop_manager_class=uni_agent.framework.entry.AgentFrameworkRolloutAdapter"
    "++actor_rollout_ref.rollout.custom.agent_framework.gateway_count=${GATEWAY_COUNT}"
    "++actor_rollout_ref.rollout.custom.agent_framework.enable_last_assistant_rollback=true"
    "++actor_rollout_ref.rollout.custom.agent_framework.mask_unfinished_episode=${MASK_UNFINISHED_EPISODE}"
    "++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_fqn=${AGENT_RUNNER_FQN}"
    "++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.dispatch_mode=ray_task"
    "++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.max_concurrent_sessions=${MAX_CONCURRENT_SESSIONS}"
    "++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.trajectory_selection=${TRAJECTORY_SELECTION}"
    "++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.task_config_path=${TASK_CONFIG}"
    "++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.model_name=${SERVED_MODEL_NAME}"
    "++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.report_reward=True"
    "++actor_rollout_ref.rollout.custom.agent_framework.log_dir=${AGENT_LOG_DIR}"
)

# ── AKernel (remote sandbox) ─────────────────────────────────────────────
AKERNEL_SERVER_ADDRESS="${AKERNEL_SERVER_ADDRESS:-}"
AKERNEL_TOKEN="${AKERNEL_TOKEN:-}"
AKERNEL_TUNNEL_SSL_VERIFY="${AKERNEL_TUNNEL_SSL_VERIFY:-0}"

# ── Logging & checkpointing ──────────────────────────────────────────────
SAVE_FREQ="${SAVE_FREQ:--1}"
TEST_FREQ="${TEST_FREQ:--1}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-}"
VAL_BEFORE_TRAIN="false"
TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:-${MAX_SAMPLES:--1}}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-${MAX_SAMPLES:-2}}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-4}"
DATA_SHUFFLE="${DATA_SHUFFLE:-False}"
# THD packed sequences (use_remove_padding=True) do not support deterministic mode
# (GatedDeltaNet asserts `not config.deterministic_mode`).
if [[ "${USE_REMOVE_PADDING:-False}" == "True" ]]; then
    DETERMINISTIC_MODE="${DETERMINISTIC_MODE:-False}"
else
    DETERMINISTIC_MODE="${DETERMINISTIC_MODE:-True}"
fi
export DETERMINISTIC_MODE
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-${TRAIN_BATCH_SIZE}}"

#export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export AGENT_MAX_TURNS
export SWE_AGENT_EVAL_TIMEOUT
export SWE_AGENT_RUN_TIMEOUT
export GATEWAY_COUNT
export TRAJECTORY_SELECTION
export SERVED_MODEL_NAME
export TASK_CONFIG
export AKERNEL_SERVER_ADDRESS
export AKERNEL_TOKEN
export AKERNEL_TUNNEL_SSL_VERIFY
export VERL_LOGGING_LEVEL="${VERL_LOGGING_LEVEL:-INFO}"
export RAY_DEDUP_LOGS="${RAY_DEDUP_LOGS:-0}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/verl:${PYTHONPATH:-}"
export SANDBOX_NAME_PREFIX="${SANDBOX_NAME_PREFIX:-tcx_sandbox}"
export RL_INSIGHT_SERVER_URL="${RL_INSIGHT_SERVER_URL:-}"

echo "=== v3 Task-Runner Megatron Async Training ==="
echo "Model:       ${MODEL_PATH}"
echo "Train data:  ${TRAIN_DATA}"
echo "Val data:    ${VAL_DATA}"
echo "Task config: ${TASK_CONFIG}"
echo "Engine:      ${ENGINE} (gen_tp=${GEN_TP}, train_tp=${TRAIN_TP})"
echo "Runner:      ${RUNNER} (${AGENT_RUNNER_FQN})"
echo "Turns:       agent_max_turns=${AGENT_MAX_TURNS}"
echo "Batch:       n=${N}, mini_bsz=${PPO_MINI_BATCH_SIZE}"
echo "Sequence:    prompt=${PROMPT_LENGTH}, response=${RESPONSE_LENGTH}, max_model_len=${MAX_MODEL_LEN}"
echo "Trainer:     V1 ${TRAINER_MODE} (${CONFIG_NAME})"
if [[ "${TRAINER_MODE}" == "separate_async" ]]; then
    echo "Resources:   trainer=${NNODES}x${N_GPUS_PER_NODE}, rollout=${ROLLOUT_NNODES}x${ROLLOUT_NGPUS_PER_NODE}"
else
    echo "Resources:   colocated=${NNODES}x${N_GPUS_PER_NODE}"
fi
echo "Samples:     train_max=${TRAIN_MAX_SAMPLES}, val_max=${VAL_MAX_SAMPLES}"
echo "==================================================="

# ── Compute derived parameters ───────────────────────────────────────────
ACTOR_PPO_MAX_TOKEN_LEN="${ACTOR_PPO_MAX_TOKEN_LEN:-$(( (PROMPT_LENGTH + RESPONSE_LENGTH) / TRAIN_CP ))}"
INFER_PPO_MAX_TOKEN_LEN="${INFER_PPO_MAX_TOKEN_LEN:-$(( (PROMPT_LENGTH + RESPONSE_LENGTH) / TRAIN_CP ))}"
export ACTOR_PPO_MAX_TOKEN_LEN INFER_PPO_MAX_TOKEN_LEN

RUNTIME_ENV_ARGS=()
if [ -n "${RUNTIME_ENV}" ]; then
    RUNTIME_ENV_ARGS=(--runtime-env "${RUNTIME_ENV}")
else
    RUNTIME_ENV_JSON="$(
        python3 - <<'PY'
import json
import os

env_vars = {
    key: value
    for key in (
        "PYTHONPATH",
        "AKERNEL_SERVER_ADDRESS",
        "AKERNEL_TOKEN",
        "AKERNEL_TUNNEL_SSL_VERIFY",
        "AGENT_MAX_TURNS",
        "SWE_AGENT_EVAL_TIMEOUT",
        "SWE_AGENT_RUN_TIMEOUT",
        "GATEWAY_COUNT",
        "TRAJECTORY_SELECTION",
        "SERVED_MODEL_NAME",
        "TASK_CONFIG",
        "VERL_LOGGING_LEVEL",
        "RAY_DEDUP_LOGS",
        "PYTHONUNBUFFERED",
        "VERL_ALLOW_LONG",
        "VLLM_ALLOW_LONG_MAX_MODEL_LEN",
        "DISABLE_COMPACT",
        "VLLM_USE_BREAKABLE_CUDAGRAPH",
        "VLLM_USE_V1",
        "OPENYUANRONG_SERVER_ADDRESS",
        "OPENYUANRONG_GATEWAY_ADDRESS",
        "OPENYUANRONG_TOKEN",
        "OPENYUANRONG_TLS",
        "OPENYUANRONG_GATEWAY_TLS",
        "OPENYUANRONG_TLS_VERIFY",
        "OPENYUANRONG_TUNNEL_SSL_VERIFY",
        "YR_TUNNEL_HTTP_TIMEOUT",
        "SANDBOX_NAME_PREFIX",
        "RL_INSIGHT_SERVER_URL",
        "MINDSPEED_EXTRA_ARGS",
    )
    if (value := os.environ.get(key)) is not None
}
env_vars.setdefault("TRANSFER_QUEUE_ENABLE", "")
env_vars.setdefault("NCCL_P2P_DISABLE", "1")
env_vars.setdefault("NCCL_SHM_DISABLE", "1")
env_vars.setdefault("VLLM_USE_V1", "1")
print(json.dumps({"env_vars": env_vars}))
PY
    )"
    RUNTIME_ENV_ARGS=(--runtime-env-json "${RUNTIME_ENV_JSON}")
fi

# ── Ensure Ray is running ────────────────────────────────────────────────
if [[ "${TRAINER_MODE}" == "separate_async" ]]; then
    TOTAL_GPUS=$(( NNODES * N_GPUS_PER_NODE + ROLLOUT_NNODES * ROLLOUT_NGPUS_PER_NODE ))
else
    TOTAL_GPUS=$(( NNODES * N_GPUS_PER_NODE ))
fi

if [[ "${SKIP_RAY_START:-0}" != "1" ]]; then
    ray stop
    ray start --head --disable-usage-stats
fi

# ── Launch ────────────────────────────────────────────────────────────────
WORKING_DIR="${WORKING_DIR:-$(pwd)}"
echo "${REPO_ROOT}"
MAIN_CMD=(
    python3 -m verl.trainer.main_ppo \
    --config-name="${CONFIG_NAME}" \
    +ray_kwargs.ray_init.address="${RAY_INIT_ADDRESS}" \
    trainer.use_v1=True \
    trainer.v1.trainer_mode="${TRAINER_MODE}" \
    trainer.v1.colocate_async.num_warmup_batches=${NUM_WARMUP_BATCHES} \
    transfer_queue.enable=True \
    trainer.device=npu \
    actor_rollout_ref.nccl_timeout=9600 \
    actor_rollout_ref.hybrid_engine=True \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=${USE_REMOVE_PADDING:-False} \
    actor_rollout_ref.model.use_fused_kernels=${USE_FUSED_KERNELS:-False} \
    +actor_rollout_ref.model.override_config.model_config.max_position_embeddings="${MAX_MODEL_LEN}" \
    "data.train_files=['${TRAIN_DATA}']" \
    "data.val_files=['${VAL_DATA}']" \
    data.prompt_key=prompt \
    data.return_raw_chat=True \
    data.filter_overlong_prompts=True \
    data.truncation="${DATA_TRUNCATION:-error}" \
    data.trust_remote_code=True \
    data.dataloader_num_workers=0 \
    data.shuffle=${DATA_SHUFFLE} \
    data.train_max_samples=${TRAIN_MAX_SAMPLES} \
    data.val_max_samples=${VAL_MAX_SAMPLES} \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.val_batch_size=${VAL_BATCH_SIZE} \
    data.gen_batch_size=${TRAIN_BATCH_SIZE} \
    data.max_prompt_length=${PROMPT_LENGTH} \
    data.max_response_length=${RESPONSE_LENGTH} \
    actor_rollout_ref.rollout.disable_log_stats=False \
    actor_rollout_ref.rollout.n=${N} \
    actor_rollout_ref.rollout.name=${ENGINE} \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.prompt_length=${PROMPT_LENGTH} \
    actor_rollout_ref.rollout.response_length=${RESPONSE_LENGTH} \
    actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN} \
    actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS} \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    +actor_rollout_ref.rollout.enable_sleep_mode=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.temperature=${TEMPERATURE} \
    actor_rollout_ref.rollout.top_p=${TOP_P} \
    actor_rollout_ref.rollout.top_k=${TOP_K} \
    actor_rollout_ref.rollout.checkpoint_engine.backend=nccl \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=${UPDATE_WEIGHTS_BUCKET_MB} \
    actor_rollout_ref.rollout.nnodes=${ROLLOUT_NNODES} \
    actor_rollout_ref.rollout.n_gpus_per_node=${ROLLOUT_NGPUS_PER_NODE} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${GEN_TP} \
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL} \
    actor_rollout_ref.rollout.max_num_seqs=${ROLLOUT_MAX_NUM_SEQS} \
    actor_rollout_ref.rollout.enforce_eager=True \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode="NONE" \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.enable_cpu_binding=true \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=false \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.no_disable_hybrid_kv_cache_manager=True \
    actor_rollout_ref.rollout.val_kwargs.temperature="${VAL_TEMPERATURE:-1.0}" \
    actor_rollout_ref.rollout.val_kwargs.top_p="${VAL_TOP_P:-0.95}" \
    actor_rollout_ref.rollout.val_kwargs.top_k="${VAL_TOP_K:--1}" \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
    ++actor_rollout_ref.rollout.multi_turn.format=qwen3_coder \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=${AGENT_MAX_TURNS} \
    actor_rollout_ref.rollout.agent.num_workers=${NUM_AGENT_WORKERS} \
    "${RUNNER_ARGS[@]}" \
    actor_rollout_ref.actor.clip_ratio_low=${CLIP_RATIO_LOW} \
    actor_rollout_ref.actor.clip_ratio_high=${CLIP_RATIO_HIGH} \
    actor_rollout_ref.actor.use_dynamic_bsz=False \
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_SIZE_PER_GPU:-1} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ACTOR_PPO_MAX_TOKEN_LEN} \
    actor_rollout_ref.actor.optim.lr=${ACTOR_LR} \
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_offload_fraction=${OPTIMIZER_OFFLOAD_FRACTION} \
    +actor_rollout_ref.actor.optim.override_optimizer_config.overlap_cpu_optimizer_d2h_h2d=True \
    +actor_rollout_ref.actor.optim.override_optimizer_config.use_precision_aware_optimizer=True \
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_cpu_offload=True \
    actor_rollout_ref.actor.megatron.param_offload=${OFFLOAD} \
    actor_rollout_ref.actor.megatron.optimizer_offload=${OFFLOAD} \
    actor_rollout_ref.actor.megatron.use_remove_padding=${USE_REMOVE_PADDING:-False} \
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=${TRAIN_TP} \
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=${TRAIN_PP} \
    actor_rollout_ref.actor.megatron.expert_model_parallel_size=${TRAIN_EP} \
    actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=${TRAIN_ETP} \
    actor_rollout_ref.actor.megatron.sequence_parallel=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_permute_fusion=false \
    actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full \
    actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform \
    actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=${RECOMPUTE_NUM_LAYERS} \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_router_dtype=${MOE_ROUTER_DTYPE} \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_expert_capacity_factor=${MOE_EXPERT_CAPACITY_FACTOR} \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_pad_expert_input_to_capacity=${MOE_PAD_TO_CAPACITY} \
    +actor_rollout_ref.actor.megatron.override_transformer_config.deterministic_mode=${DETERMINISTIC_MODE} \
    actor_rollout_ref.actor.megatron.context_parallel_size=${TRAIN_CP} \
    actor_rollout_ref.actor.megatron.use_mbridge=${USE_MBRIDGE} \
    actor_rollout_ref.ref.megatron.param_offload=${OFFLOAD} \
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size=${TRAIN_TP} \
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=${TRAIN_PP} \
    actor_rollout_ref.ref.megatron.context_parallel_size=${TRAIN_CP} \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    algorithm.rollout_correction.bypass_mode=True \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.bypass_mode=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${INFER_PPO_MAX_TOKEN_LEN} \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${INFER_PPO_MAX_TOKEN_LEN} \
    algorithm.adv_estimator=${ADV_ESTIMATOR} \
    algorithm.filter_groups.enable=True \
    algorithm.filter_groups.metric=acc \
    algorithm.filter_groups.max_inflight_gen_batches=1 \
    reward.reward_manager.name=dapo \
    reward.custom_reward_function.path=pkg://uni_agent.framework.task_runner \
    reward.custom_reward_function.name=score_from_runner_result \
    'trainer.logger=["console"]' \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.total_epochs=${TOTAL_EPOCHS} \
    trainer.val_before_train=${VAL_BEFORE_TRAIN} \
    trainer.save_freq=${SAVE_FREQ} \
    trainer.test_freq=${TEST_FREQ} \
    trainer.default_local_dir="${CKPTS_DIR}" \
    trainer.nnodes=${NNODES} \
    trainer.n_gpus_per_node=${N_GPUS_PER_NODE} \
    ++skip.rollout_tq.enable=${SKIP_ROLLOUT_TQ_ENABLE} \
    ++skip.rollout_tq.dump_dir="${SKIP_ROLLOUT_TQ_DUMP_DIR}" \
    ++skip.rollout_tq.steps=${SKIP_ROLLOUT_TQ_STEPS} \
    ++skip.rollout_tq.action=${SKIP_ROLLOUT_TQ_ACTION} \
    "$@"
)

if [[ -n "${TOTAL_TRAINING_STEPS}" ]]; then
    MAIN_CMD+=(trainer.total_training_steps=${TOTAL_TRAINING_STEPS})
fi

# MindSpeed `--fix-router`: replace the top-k expert indices with deterministic
# round-robin ones. Debug/benchmark only (expert identity is decoupled from the
# routing probs, so the MoE math is not meaningful), but it makes the EP all-to-all
# perfectly balanced and removes the 32 GiB dispatch buffer at 1M tokens.
# NOTE: `fix_router` is a MindSpeed argparse flag, NOT a Megatron
# TransformerConfig field.  Adding it as
# +...override_transformer_config.fix_router=True makes
# ModelProvider.apply_overrides_and_finalize raise
# "Qwen35VLMoEModelProvider has no attribute 'fix_router'".
# Inject it through MINDSPEED_EXTRA_ARGS, which
# verl/workers/engine/mindspeed/transformer_impl.py merges into the MindSpeed
# args namespace before repatch() re-registers the feature patches.
if [[ "${FIX_ROUTER:-False}" == "True" ]]; then
    if [[ -n "${MINDSPEED_EXTRA_ARGS:-}" ]]; then
        echo "[fix-router] MINDSPEED_EXTRA_ARGS already set, leaving as is: ${MINDSPEED_EXTRA_ARGS}"
    else
        export MINDSPEED_EXTRA_ARGS='{"fix_router": true}'
    fi
    export MINDSPEED_EXTRA_ARGS
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    MAIN_CMD+=(--cfg job)
    "${MAIN_CMD[@]}"
    exit 0
fi

if [[ "${RAY_SUBMIT_MODE}" == "job" ]]; then
    RAY_OVERRIDE_JOB_RUNTIME_ENV=1 ray job submit --no-wait --working-dir="${WORKING_DIR}" "${RUNTIME_ENV_ARGS[@]}" -- "${MAIN_CMD[@]}" 2>&1 | tee -a "${LOG_FILE}"
elif [[ "${RAY_SUBMIT_MODE}" == "local" ]]; then
    "${MAIN_CMD[@]}" 2>&1 | tee -a "${LOG_FILE}"
else
    echo "Unknown RAY_SUBMIT_MODE=${RAY_SUBMIT_MODE}; expected job or local" >&2
    exit 1
fi
