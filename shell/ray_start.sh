#!/bin/bash
# set -x

# =============================================================================
# 【补丁11｜对象】ray_start.sh 开头的 sandbox SSH 隧道（原第 4 行）
# 【目的】v19 八机实测：训练到 step5 之后，所有 AgentFrameworkWorker 报
#   SandboxError: [Errno 111] Connection refused（127.0.0.1:22223 根本没监听），
#   rollout 100% 失败、训练卡死在重试循环。
#   原实现是一条"盲发"隧道：sshpass 缺失 / 跳板机不可达 / 端口被占用时
#   `ssh -f` 静默退出，脚本继续往下跑，直到 rollout 阶段才炸，且日志里看不到原因。
#   现改为：① 先探测容器网络能否直连沙箱（能直连就不依赖 sshpass 和跳板机）；
#   ② 不能直连再建隧道，最多重试 3 次，每次都校验本地端口是否真的起来；
#   ③ 全过程写入 /tmp 检查日志，并在建好 JOB_LOG_DIR 后归档到该目录。
# 【可覆盖环境变量】SANDBOX_REMOTE / SANDBOX_JUMP / SANDBOX_JUMP_PORT /
#   SANDBOX_LOCAL_PORT / SANDBOX_FORCE_TUNNEL(=1 时强制走隧道)
# =============================================================================
export SANDBOX_REMOTE="${SANDBOX_REMOTE:-7.192.160.215:30457}"
export SANDBOX_JUMP="${SANDBOX_JUMP:-root@7.150.9.11}"
export SANDBOX_JUMP_PORT="${SANDBOX_JUMP_PORT:-22222}"
export SANDBOX_LOCAL_PORT="${SANDBOX_LOCAL_PORT:-22223}"
export SANDBOX_FORCE_TUNNEL="${SANDBOX_FORCE_TUNNEL:-0}"
SANDBOX_CHECK_LOG="/tmp/sandbox_check_$(hostname)_$(date +%s).log"

_tcp_probe() {  # $1=host $2=port
  timeout 5 bash -c "exec 3<>/dev/tcp/$1/$2" 2>/dev/null
}

_remote_host="${SANDBOX_REMOTE%:*}"
_remote_port="${SANDBOX_REMOTE##*:}"
SANDBOX=""
{
  echo "[sandbox] node=$(hostname) remote=${SANDBOX_REMOTE} jump=${SANDBOX_JUMP}:${SANDBOX_JUMP_PORT} force_tunnel=${SANDBOX_FORCE_TUNNEL}"
} >> "${SANDBOX_CHECK_LOG}"

# ① 优先直连：不依赖 sshpass/跳板机，是容器网络可达时最稳的路径
if [[ "${SANDBOX_FORCE_TUNNEL}" != "1" ]] && _tcp_probe "${_remote_host}" "${_remote_port}"; then
  SANDBOX="${SANDBOX_REMOTE}"
  echo "[sandbox] direct reachable -> ${SANDBOX}" | tee -a "${SANDBOX_CHECK_LOG}"
fi

# ② 直连失败：建立 SSH 隧道（幂等，端口已通则直接复用）
if [[ -z "${SANDBOX}" ]]; then
  if _tcp_probe 127.0.0.1 "${SANDBOX_LOCAL_PORT}"; then
    echo "[sandbox] existing tunnel on 127.0.0.1:${SANDBOX_LOCAL_PORT} reused" >> "${SANDBOX_CHECK_LOG}"
  elif ! command -v sshpass >/dev/null 2>&1; then
    echo "[sandbox] ERROR: sshpass not found in PATH=${PATH}" >> "${SANDBOX_CHECK_LOG}"
  else
    for _try in 1 2 3; do
      sshpass -p 'CodeAgent123' ssh \
        -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
        -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
        -o ConnectTimeout=15 -p "${SANDBOX_JUMP_PORT}" -f -N \
        -L "127.0.0.1:${SANDBOX_LOCAL_PORT}:${SANDBOX_REMOTE}" "${SANDBOX_JUMP}" \
        2>> "${SANDBOX_CHECK_LOG}"
      echo "[sandbox] tunnel attempt ${_try} rc=$?" >> "${SANDBOX_CHECK_LOG}"
      sleep 2
      _tcp_probe 127.0.0.1 "${SANDBOX_LOCAL_PORT}" && break
      sleep 3
    done
  fi
  if _tcp_probe 127.0.0.1 "${SANDBOX_LOCAL_PORT}"; then
    SANDBOX="127.0.0.1:${SANDBOX_LOCAL_PORT}"
  else
    SANDBOX="${SANDBOX_REMOTE}"
    echo "[sandbox] WARN: tunnel unavailable, fallback to direct ${SANDBOX} (may still fail)" >> "${SANDBOX_CHECK_LOG}"
  fi
fi
echo "[sandbox] FINAL SANDBOX=${SANDBOX} (check log: ${SANDBOX_CHECK_LOG})" | tee -a "${SANDBOX_CHECK_LOG}"

export MODEL_PATH="${MODEL_PATH:-/efs_rl/n30068855/agenticrl/models/Qwen3.5-35B-A3B-yarn4}"
export TASK_CONFIG="${TASK_CONFIG:-/efs_rl/n30068855/agenticrl_v3/uni-agent/examples/claude_code_swe_task/task_config_swe_marathon_openyuanrong.yaml}"
export SWE_AGENT_RUN_TIMEOUT="${SWE_AGENT_RUN_TIMEOUT:-216000}"
export SWE_AGENT_EVAL_TIMEOUT="${SWE_AGENT_EVAL_TIMEOUT:-1800}"
export VERL_ALLOW_LONG=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export DISABLE_COMPACT=1
# export VLLM_USE_BREAKABLE_CUDAGRAPH=1
export VLLM_USE_V1=1
export ROLLOUT_GPU_MEM_UTIL="${ROLLOUT_GPU_MEM_UTIL:-0.75}"
export SANDBOX   # 【补丁11】由上方探测逻辑决定：直连或 127.0.0.1:22223 隧道
export OPENYUANRONG_SERVER_ADDRESS=${SANDBOX}
export OPENYUANRONG_GATEWAY_ADDRESS=${SANDBOX}
export OPENYUANRONG_TOKEN='eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJleHAiOjE4MjQzNDA1NTIsInJvbGUiOiJkZXZlbG9wZXIiLCJzdWIiOiJkZWZhdWx0In0.NjE3MWZiODgxMTFjMTI4ZjRmYzg0YTE0OTcyOWNhZDAzMWEwMmZkNTJmMTA5NzZlMGRkOWJhN2Q0NTdlYTM4NA'
export OPENYUANRONG_TLS=0
export OPENYUANRONG_TUNNEL_SSL_VERIFY=0
export YR_TUNNEL_HTTP_TIMEOUT="${YR_TUNNEL_HTTP_TIMEOUT:-216000}"
export AKERNEL_SERVER_ADDRESS=${SANDBOX}
export AKERNEL_GATEWAY_ADDRESS=${SANDBOX}
export AKERNEL_TOKEN="$OPENYUANRONG_TOKEN"
export AKERNEL_TUNNEL_SSL_VERIFY=0
export CLAUDE_CODE_TOOL_IMAGE=7.192.168.26:8091/openyuanrong/claude-code-tool:latest
export SANDBOX_NAME_PREFIX=${SANDBOX_NAME_PREFIX:-tcx_v3_1m}
export NUM_AGENT_WORKERS="${NUM_AGENT_WORKERS:-8}"
export GATEWAY_COUNT="${GATEWAY_COUNT:-4}"
export MAX_CONCURRENT_SESSIONS="${MAX_CONCURRENT_SESSIONS:-8}"
export TRAIN_DATA="${TRAIN_DATA:-/efs_rl/n30068855/agenticrl/data/swe_marathon_train_v2.parquet}"
export VAL_DATA="${VAL_DATA:-/efs_rl/n30068855/agenticrl/data/swe_marathon_train_v2.parquet}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1}"
export TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:--1}"
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-2}"
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
export DATA_SHUFFLE="${DATA_SHUFFLE:-False}"
export USE_REMOVE_PADDING="${USE_REMOVE_PADDING:-True}"
export USE_FUSED_KERNELS="${USE_FUSED_KERNELS:-True}"
export GDN_NANFIX="${GDN_NANFIX:-1}"   # OOM fix: sanitize non-finite GDN kernel output so NaN cannot collapse MoE routing (16x dispatch -> 32GiB)
# DETERMINISTIC_MODE default depends on use_remove_padding (THD => False);
# only export when the caller set it explicitly.
if [[ -n "${DETERMINISTIC_MODE:-}" ]]; then export DETERMINISTIC_MODE; fi
# v0.10.0 ?? fused linear_cross_entropy?Ascend 910 ???? Triton LCE??? v2 ? chunked ???
export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-1}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-20}"
export NNODES="${NNODES:-8}"
export NPUS_PER_NODE="${NPUS_PER_NODE:-16}"
export N="${N:-1}"

export PROMPT_LENGTH="${PROMPT_LENGTH:-32768}"
export RESPONSE_LENGTH="${RESPONSE_LENGTH:-1015808}"
export AGENT_MAX_TURNS="${AGENT_MAX_TURNS:-10000}"
export CLAUDE_CODE_MAX_OUTPUT_TOKENS="${CLAUDE_CODE_MAX_OUTPUT_TOKENS:-1015808}"

export GEN_TP="${GEN_TP:-4}"
export TRAIN_CP="${TRAIN_CP:-8}"
export TRAIN_TP="${TRAIN_TP:-2}"
export TRAIN_PP="${TRAIN_PP:-8}"
export TRAIN_EP="${TRAIN_EP:-16}"
export ACTOR_LR="${ACTOR_LR:-0}"
export TEMPERATURE="${TEMPERATURE:-1.0}"
export TOP_P="${TOP_P:-0.95}"
export TOP_K="${TOP_K:-20}"
ulimit -n 65535

#! HCCL 相关配置
export HCCL_EXEC_TIMEOUT=7200
export HCCL_EVENT_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export ACL_DEVICE_SYNC_TIMEOUT=7200
export HCCL_ASYNC_ERROR_HANDLING=0
export P2P_HCCL_BUFFSIZE=30
export HCCL_BUFFSIZE=300
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050

export GATEWAY_REPETITION_GUARD=0

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1

# export UNI_AGENT_MOCK_PROMPT_LEN=200000
# export UNI_AGENT_MOCK_RESPONSE_LEN=1000
# export UNI_AGENT_MOCK_SEED=0

# export MEGATRON_P2P_BACKWARD_SHAPE_LOCAL=1
export MINDSPEED_BRIDGE_AUTOREG_MODE=off
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=0

export FIX_ROUTER="${FIX_ROUTER:-False}"

# ======================================================================
# get node_ip and socket_name
export LOCAL_IP=$(hostname -I | awk '{print $1}')
export SOCKET_IFNAME="$(python3 -c 'import os,psutil,socket; ip=os.environ["LOCAL_IP"]; print(next(iface for iface,addrs in psutil.net_if_addrs().items() for addr in addrs if addr.family==socket.AF_INET and addr.address==ip))')"

# ModelArts injected envs:
NNODES="${MA_NUM_HOSTS:-1}"
NODE_RANK="${VC_TASK_INDEX:-0}"

# Pick the first host as head
HEAD_HOST="${VC_WORKER_HOSTS%%,*}"
echo "[info] NNODES=${NNODES} NODE_RANK=${NODE_RANK} HEAD_HOST=${HEAD_HOST}"
# ======================================================================

# # SOCKET_IFNAME="enp23s0f3"
# SOCKET_IFNAME="eth0"
export HCCL_SOCKET_IFNAME=$SOCKET_IFNAME
export GLOO_SOCKET_IFNAME=$SOCKET_IFNAME

MASTER_ADDR=${HEAD_HOST}
CURRENT_IP=${LOCAL_IP} #$(ifconfig $SOCKET_IFNAME | grep -Eo 'inet (addr:)?([0-9]{1,3}\.){3}[0-9]{1,3}' | awk '{print $NF}')
echo $MASTER_ADDR
echo $CURRENT_IP

# Make ray workers inherit the same verl as the training driver (uni-agent/verl).
# =============================================================================
# 【补丁10｜对象】容器内 vllm 源码路径 /vllm（不涉及镜像源码文件，仅环境变量）
# 【目的】镜像里 vllm 是从源码 /vllm 安装的，但没有把 /vllm 放进 sys.path；
#   而 sys.path 里存在 '/'，导致 `import vllm` 命中 /vllm 这个"目录"被当成
#   namespace package（vllm.__file__ 为 None），verl 里 `from vllm import LLM`
#   会报 `ImportError: cannot import name 'LLM' from 'vllm' (unknown location)`，
#   在 actor_rollout_init_model 阶段直接把任务打死（v18 就是这么死的）。
#   这里把 /vllm 前置到 PYTHONPATH，让 `import vllm` 正确解析到 /vllm/vllm/__init__.py。
#   幂等：已经包含 /vllm 时不重复添加；镜像里没有 /vllm 时跳过。
# =============================================================================
if [ -d /vllm/vllm ]; then
  case ":${PYTHONPATH:-}:" in
    *":/vllm:"*) ;;
    *) export PYTHONPATH="/vllm:${PYTHONPATH:-}" ;;
  esac
fi

RAY_REPO_ROOT="/efs_rl/n30068855/agenticrl_v3/uni-agent"
export PYTHONPATH="${RAY_REPO_ROOT}:${RAY_REPO_ROOT}/verl:${PYTHONPATH:-}"
export RAY_ADDRESS="${MASTER_ADDR}:6766"

export SKIP_RAY_START=1
export RAY_ADDRESS="${MASTER_ADDR}:6766"

# =============================================================================
# 【RTPATCH 镜像内源码补丁区】—— 所有节点在 Ray 启动前幂等执行（下方横线区域内为全部补丁逻辑）
# -----------------------------------------------------------------------------
# 背景：/MindSpeed、/Megatron-LM、/Megatron-Bridge 位于容器镜像内部，
#       在交互式容器里改的代码不会进入本多机任务；因此在每个节点启动前统一打补丁。
# 本区共 9 个补丁（对象 -> 目的）：
#   1) MindSpeed/.../npu_chunk_gated_delta_rule.py
#        -> TND 版 npu_solve_tri 在本 OPP 会崩进程；改为逐序列 bsnd solve（修 11-27 崩溃）。
#   2) Megatron-Bridge/.../modelling_qwen3_vl/model.py
#        -> 纯文本 THD 先 pack id 再 embedding；1M token 省 4+4 GiB（削 embedding 峰值）。
#   3) Megatron-LM/.../moe/router.py
#        -> 打印 [MOEDBG-RTR] 路由诊断（NaN / 路由塌缩到 expert0）。
#   4) Megatron-LM/.../transformer/transformer_layer.py
#        -> 打印 layer<=2 的 [MOEDBG-NAN] pre_attn/post_attn，定位 NaN 出现在哪一层。
#   5) Megatron-LM/.../moe/token_dispatcher.py
#        -> 打印 [MOEDBG-PRE]/[MOEDBG-A2A]，定位 NaN->16x dispatch->32GiB 峰值。
#   6) Megatron-LM/.../ssm/gated_delta_net.py
#        -> 打印 layer1 GDN 内 in_proj/conv/g/kernel 的 nan/absmax/g区间/autocast/dtype，
#           定位 NaN 是否产生于 GDN 内部、哪一步、与 autocast/dtype 的关系。
#   7) Megatron-LM/.../ssm/gated_delta_net.py（GDNDBG 块之后）
#        -> GDNDUMP=1 dump rank0 的 q/k/v/g/beta/kernel 供离线复现；
#           GDN_NANFIX=1 把 kernel 输出的非有限值清零（运行期兜底，防 NaN 路由塌缩派发 OOM）。
#   8) Megatron-LM/.../ssm/gated_delta_net.py（本区末尾独立 GDN_RECOMPUTE heredoc）
#        -> GDN 层 activation recompute（GDN_ACT_RECOMPUTE=1，默认开）：
#           1M 下 5 层线性注意力前向激活(~22 GiB)在 backward 常驻，重算后峰值压到约 1 层。
#   9) MindSpeed/.../npu_chunk_gated_delta_rule.py
#        -> GDN chunk 大小环境变量化（GDN_CHUNK_SIZE，默认 64 行为不变）；32 可减半
#           chunk 局部瞬时缓冲，作为补丁8 之外的第二档显存/数值调节手段。
# 说明：3)~7) 的诊断打印受 marker 文件 patches/.moe_dbg_on 控制，删除 marker 后静默；
#       全部补丁幂等（重复执行输出 already patched），锚点不唯一/不匹配会报错退出（strict），
#       生成 .orig_rtpatch 备份并清理 __pycache__。
# =============================================================================
python3 - <<'RTPATCH_PY'
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Apply shared-disk patches to image-local sources (MindSpeed, Megatron-Bridge).

`/MindSpeed` and `/Megatron-Bridge` live inside the container image, so edits made
in one interactive container do NOT reach the multi-node job. `shell/ray_start.sh`
invokes this script on every node before Ray starts, and it applies the same edits
idempotently.

  - MindSpeed `npu_chunk_gated_delta_rule.py`: the packed (TND) `npu_solve_tri`
    spelling crashes on this OPP, so solve per-sequence with layout="bsnd".
  - Megatron-Bridge `modelling_qwen3_vl/model.py`: pack integer ids before
    embedding on the text-only THD path (saves 4 GiB + 4 GiB at 1M tokens).

Usage: python3 apply_image_patches.py [--check] [--root /] [--strict]
Exit code is 0 even when nothing matched (unless --strict), so nodes without these
image paths are not aborted.
"""
import argparse
import io
import os
import sys

# (relative path, [(old_text, new_text), ...])
PATCHES = [
    # 【补丁1｜对象】MindSpeed/mindspeed/core/ssm/npu_chunk_gated_delta_rule.py
    # 【目的】打包(TND) 的 npu_solve_tri 在本 OPP 会崩进程；改为逐序列 bsnd 三角求解（修 11-27 崩溃）。
    ("MindSpeed/mindspeed/core/ssm/npu_chunk_gated_delta_rule.py", [
        (
            '    if cu_seqlens_list is None:\n        A = npu_solve_tri(A.to(k.dtype).contiguous(), layout="bsnd")\n    else:\n        A = npu_solve_tri(\n            A.squeeze(0).to(k.dtype).contiguous(),\n            cu_seqlens=cu_seqlens_list,\n            chunk_indices=chunk_indices,\n            layout="tnd",\n        ).unsqueeze(0)\n\n    q_h = q.transpose(1, 2).contiguous()\n',
            '    if cu_seqlens_list is None:\n        A = npu_solve_tri(A.to(k.dtype).contiguous(), layout="bsnd")\n    else:\n        # npu_solve_tri refuses layout=\'tnd\' on this OPP (910B3): the kernel\n        # crashes the process for that spelling, so the packed solve cannot use\n        # TND.  Pad the packed [1, T_total, H, BT] tensor into a true BSND\n        # batch (one zero-padded row per sequence, aligned to whole chunks,\n        # zeros in the padding), solve each sequence\'s chunk blocks\n        # independently with layout=\'bsnd\', then gather the valid rows back\n        # into the packed form the rest of the pipeline expects.  Verified\n        # bit-identical to solving every sequence on its own.\n        _seq_lens = [\n            cu_seqlens_list[i + 1] - cu_seqlens_list[i]\n            for i in range(len(cu_seqlens_list) - 1)\n        ]\n        _aligned_lens = [\n            ((length + chunk_size - 1) // chunk_size) * chunk_size\n            for length in _seq_lens\n        ]\n        _max_aligned = max(_aligned_lens)\n        _A_padded = A.new_zeros(\n            (len(_seq_lens), _max_aligned, A.shape[2], A.shape[3])\n        )\n        for _i, _length in enumerate(_seq_lens):\n            _start = cu_seqlens_list[_i]\n            _A_padded[_i, :_length] = A[0, _start:_start + _length]\n        _A_solved = npu_solve_tri(\n            _A_padded.to(k.dtype).contiguous(),\n            layout="bsnd",\n        )\n        A = torch.cat(\n            [_A_solved[_i, :_length] for _i, _length in enumerate(_seq_lens)],\n            dim=0,\n        ).unsqueeze(0)\n\n    q_h = q.transpose(1, 2).contiguous()\n',
        ),
    ]),
    # 【补丁2｜对象】Megatron-Bridge/.../modelling_qwen3_vl/model.py
    # 【目的】纯文本 THD 路径先 pack id 再做 embedding，1M 时省 4+4 GiB（削 embedding 峰值）。
    ("Megatron-Bridge/src/megatron/bridge/models/qwen_vl/modelling_qwen3_vl/model.py", [
        (
            '                            cp_group=self.pg_collection.cp,\n                        )\n\n            combined_embeddings = self.language_model.embedding(\n                input_ids=input_ids,\n                position_ids=None,  # NOTE: disable\n            ).clone()  # [text_seq_len, b, h_language]\n\n            if vision_embeds is not None:\n                combined_embeddings = combined_embeddings.transpose(0, 1).contiguous()\n',
            '                            cp_group=self.pg_collection.cp,\n                        )\n\n            # Text-only packed path: pack the (integer) ids first and only then\n            # materialize the embeddings. `preprocess_packed_seqs` is a pure\n            # permutation/gather of token rows and the embedding is a row-wise\n            # lookup, so the two orders give bit-identical results -- but this one\n            # keeps the embedding tensor on the local (CP-sharded) token range\n            # instead of building (and cloning) the full-sequence embedding, which\n            # costs 4 GiB + 4 GiB at 1M tokens.\n            text_only_packed = (\n                packed_seq_params is not None\n                and vision_embeds is None\n                and deepstack_feature_lists is None\n            )\n            if text_only_packed:\n                if attention_mask is None:\n                    attention_mask = torch.ones_like(\n                        input_ids, dtype=torch.bool, device=input_ids.device\n                    )\n                input_ids_thd, _ = preprocess_packed_seqs(\n                    input_ids,\n                    attention_mask,\n                    pre_process=True,\n                    pg_collection=self.pg_collection,\n                )\n                lm_input_ids = input_ids_thd\n                combined_embeddings = self.language_model.embedding(\n                    input_ids=input_ids_thd,\n                    position_ids=None,  # NOTE: disable\n                ).clone()\n            else:\n                combined_embeddings = self.language_model.embedding(\n                    input_ids=input_ids,\n                    position_ids=None,  # NOTE: disable\n                ).clone()  # [text_seq_len, b, h_language]\n\n            if vision_embeds is not None:\n                combined_embeddings = combined_embeddings.transpose(0, 1).contiguous()\n',
        ),
        (
            '            if packed_seq_params is not None:\n                if attention_mask is None:\n                    attention_mask = torch.ones_like(input_ids, dtype=torch.bool, device=input_ids.device)\n                input_ids_thd, _ = preprocess_packed_seqs(\n                    input_ids, attention_mask, pre_process=True, pg_collection=self.pg_collection\n                )\n                lm_input_ids = input_ids_thd\n                _, _, vision_mask_thd = reorganize_inputs(\n                    input_ids=input_ids_thd,\n                    pixel_values=pixel_values,\n',
            '            if packed_seq_params is not None:\n                if attention_mask is None:\n                    attention_mask = torch.ones_like(input_ids, dtype=torch.bool, device=input_ids.device)\n                if not text_only_packed:\n                    input_ids_thd, _ = preprocess_packed_seqs(\n                        input_ids, attention_mask, pre_process=True, pg_collection=self.pg_collection\n                    )\n                    lm_input_ids = input_ids_thd\n                _, _, vision_mask_thd = reorganize_inputs(\n                    input_ids=input_ids_thd,\n                    pixel_values=pixel_values,\n',
        ),
        (
            '                    deepstack_feature_lists = new_deepstack_feature_lists\n\n                vision_mask = vision_mask_thd\n                combined_embeddings_thd = (\n                    preprocess_packed_seqs(\n                        combined_embeddings.transpose(0, 1).contiguous(),\n                        attention_mask,\n                        pre_process=True,\n                        pg_collection=self.pg_collection,\n                    )[0]\n                    .transpose(0, 1)\n                    .contiguous()\n                )\n                combined_embeddings = combined_embeddings_thd\n\n            if self.config.sequence_parallel:\n                combined_embeddings = tensor_parallel.scatter_to_sequence_parallel_region(\n',
            '                    deepstack_feature_lists = new_deepstack_feature_lists\n\n                vision_mask = vision_mask_thd\n                if not text_only_packed:\n                    combined_embeddings_thd = (\n                        preprocess_packed_seqs(\n                            combined_embeddings.transpose(0, 1).contiguous(),\n                            attention_mask,\n                            pre_process=True,\n                            pg_collection=self.pg_collection,\n                        )[0]\n                        .transpose(0, 1)\n                        .contiguous()\n                    )\n                    combined_embeddings = combined_embeddings_thd\n\n            if self.config.sequence_parallel:\n                combined_embeddings = tensor_parallel.scatter_to_sequence_parallel_region(\n',
        ),
    ]),
    # 【补丁3｜对象】Megatron-LM/megatron/core/transformer/moe/router.py
    # 【目的】打印 [MOEDBG-RTR] 路由诊断（NaN/路由塌缩/分布），定位 NaN→全落 expert0 现象。
    ("Megatron-LM/megatron/core/transformer/moe/router.py", [
        (
            """        probs, routing_map = self.routing(logits, padding_mask=padding_mask)

        return probs, routing_map

    def _load_from_state_dict(self, *args, **kwargs):
""",
            """        probs, routing_map = self.routing(logits, padding_mask=padding_mask)

        # ===== MOEDBG RTR START (temporary diagnostic) =====
        try:
            import os as _dbg_os
            if (
                _dbg_os.path.exists("/efs_rl/n30068855/agenticrl_v3/patches/.moe_dbg_on")
                and not getattr(self, "_dbg_rtr", False)
            ):
                self._dbg_rtr = True
                import torch.distributed as _dbg_td
                with torch.no_grad():
                    _hs = input.reshape(-1, input.shape[-1])
                    _h = _hs[: min(4096, _hs.shape[0])].float()
                    _hn = _h.norm(dim=1)
                    _lga = logits.reshape(-1, logits.shape[-1])
                    _lg = _lga.float()
                    _k = min(8, _lg.shape[-1])
                    _n = min(1024, _lg.shape[0])
                    _top = torch.topk(_lg[:_n], k=_k, dim=1)[1].cpu()
                    _cnt = torch.bincount(_top.reshape(-1), minlength=_lg.shape[-1])
                    _ct = torch.topk(_cnt, min(10, _cnt.numel()))
                    _pc = probs.reshape(-1, probs.shape[-1]).float()
                    _w = self.weight.float()
                    _wn = _w.norm(dim=1)
                    print(
                        "[MOEDBG-RTR] rank=%d layer=%s toks=%d h_absmax=%.4g h_nan=%d h_inf=%d "
                        "h_rownorm_min=%.4g h_rownorm_mean=%.4g h_rowstd_mean=%.4g "
                        "lg_absmax=%.4g lg_nan=%d lg_inf=%d lg_rowspread_mean=%.4g lg_rowspread_min=%.4g "
                        "lg_colspread_mean=%.4g w_absmax=%.4g w_rownorm_min=%.4g w_rownorm_max=%.4g "
                        "uniq_top8_1024=%d top8_row0=%s top8_row1=%s cnt_top=%s prob_max=%.4g prob_mean=%.4g"
                        % (
                            _dbg_td.get_rank(), str(getattr(self, "layer_number", "?")),
                            int(_lga.shape[0]),
                            _hs.abs().max().item(),
                            int(torch.isnan(_hs).sum()), int(torch.isinf(_hs).sum()),
                            _hn.min().item(), _hn.mean().item(), _h.std(dim=1).mean().item(),
                            _lg.abs().max().item(),
                            int(torch.isnan(_lg).sum()), int(torch.isinf(_lg).sum()),
                            _lg.std(dim=1).mean().item(), _lg.std(dim=1).min().item(),
                            _lg.std(dim=0).mean().item(),
                            _w.abs().max().item(), _wn.min().item(), _wn.max().item(),
                            int(torch.unique(_top, dim=0).shape[0]),
                            _top[0].tolist(), _top[1].tolist(),
                            list(zip(_ct.indices.tolist(), _ct.values.tolist())),
                            _pc.max().item(), _pc.mean().item(),
                        ),
                        flush=True,
                    )
        except Exception as _dbg_e:
            print("[MOEDBG-RTR] err %r" % (_dbg_e,), flush=True)
        # ===== MOEDBG RTR END =====

        return probs, routing_map

    def _load_from_state_dict(self, *args, **kwargs):
""",
        ),
    ]),
    # 【补丁4｜对象】Megatron-LM/megatron/core/transformer/transformer_layer.py
    # 【目的】打印 layer<=2 的 [MOEDBG-NAN] pre_attn / post_attn，定位 NaN 出现在哪一层/哪一段。
    ("Megatron-LM/megatron/core/transformer/transformer_layer.py", [
        (
            """        hidden_states, context = self._forward_attention(*args, **kwargs)
        output = self._forward_mlp(
            hidden_states,
            kwargs.get("inference_context", None),
            padding_mask=kwargs.get("padding_mask", None),
        )
        return output, context
""",
            """        # ===== MOEDBG NAN PRE (temporary diagnostic) =====
        try:
            import os as _dbg_os
            if (
                _dbg_os.path.exists("/efs_rl/n30068855/agenticrl_v3/patches/.moe_dbg_on")
                and getattr(self, "layer_number", 99) <= 2
                and not getattr(self, "_dbg_nan_pre", False)
            ):
                import torch.distributed as _dbg_td
                _dbg_t = kwargs.get("hidden_states", args[0] if args else None)
                if _dbg_t is not None:
                    self._dbg_nan_pre = True
                    _dbg_isn = torch.isnan(_dbg_t)
                    _dbg_rows = _dbg_isn.reshape(-1, _dbg_t.shape[-1]).any(dim=1)
                    print("[MOEDBG-NAN] rank=%d layer=%d stage=pre_attn shape=%s nan=%d rows_any=%d rows_all=%d first_nan_row=%d absmax=%s" % (_dbg_td.get_rank(), int(self.layer_number), tuple(_dbg_t.shape), int(_dbg_isn.sum()), int(_dbg_rows.sum()), int(_dbg_rows.all()), (int(_dbg_rows.float().argmax()) if bool(_dbg_rows.any()) else -1), float(_dbg_t.abs().max())), flush=True)
        except Exception as _dbg_e:
            print("[MOEDBG-NAN] pre err %r" % (_dbg_e,), flush=True)
        # ===== MOEDBG NAN PRE END =====
        hidden_states, context = self._forward_attention(*args, **kwargs)
        # ===== MOEDBG NAN POST (temporary diagnostic) =====
        try:
            import os as _dbg_os2
            if (
                _dbg_os2.path.exists("/efs_rl/n30068855/agenticrl_v3/patches/.moe_dbg_on")
                and getattr(self, "layer_number", 99) <= 2
                and not getattr(self, "_dbg_nan_post", False)
            ):
                self._dbg_nan_post = True
                import torch.distributed as _dbg_td2
                _dbg_isn2 = torch.isnan(hidden_states)
                _dbg_rows2 = _dbg_isn2.reshape(-1, hidden_states.shape[-1]).any(dim=1)
                print("[MOEDBG-NAN] rank=%d layer=%d stage=post_attn shape=%s nan=%d rows_any=%d rows_all=%d first_nan_row=%d absmax=%s" % (_dbg_td2.get_rank(), int(self.layer_number), tuple(hidden_states.shape), int(_dbg_isn2.sum()), int(_dbg_rows2.sum()), int(_dbg_rows2.all()), (int(_dbg_rows2.float().argmax()) if bool(_dbg_rows2.any()) else -1), float(hidden_states.abs().max())), flush=True)
        except Exception as _dbg_e2:
            print("[MOEDBG-NAN] post err %r" % (_dbg_e2,), flush=True)
        # ===== MOEDBG NAN POST END =====
        output = self._forward_mlp(
            hidden_states,
            kwargs.get("inference_context", None),
            padding_mask=kwargs.get("padding_mask", None),
        )
        return output, context
""",
        ),
    ]),
    # 【补丁5｜对象】Megatron-LM/megatron/core/transformer/moe/token_dispatcher.py
    # 【目的】打印 [MOEDBG-PRE]/[MOEDBG-A2A] 每专家 token 数与 all-to-all 形状，定位 16x dispatch 32GiB 峰值。
    ("Megatron-LM/megatron/core/transformer/moe/token_dispatcher.py", [
        (
            """            self.output_splits = num_global_tokens_per_rank[self.tp_rank]
""",
            """            self.output_splits = num_global_tokens_per_rank[self.tp_rank]
            # ===== MOEDBG START (temporary diagnostic) =====
            try:
                import os as _dbg_os
                if _dbg_os.path.exists("/efs_rl/n30068855/agenticrl_v3/patches/.moe_dbg_on") and not getattr(self, "_dbg_pre", False):
                    self._dbg_pre = True
                    import torch.distributed as _dbg_td
                    _dbg_n = num_local_tokens_per_expert
                    print("[MOEDBG-PRE] rank=%d ep=%d tp=%d nle=%d ne=%d le0=%d leN=%d rm=%s ltp_sum=%d ltp_max=%d ltp_argmax=%d in_sum=%d out_sum=%d ngtle=%s" % (_dbg_td.get_rank(), self.ep_size, self.tp_size, self.num_local_experts, self.num_experts, self.local_expert_indices[0], self.local_expert_indices[-1], tuple(routing_map.shape), int(_dbg_n.sum()), int(_dbg_n.max()), int(_dbg_n.argmax()), int(self.input_splits.sum()), int(self.output_splits.sum()), tuple(num_global_tokens_per_local_expert.shape)), flush=True)
            except Exception as _dbg_e:
                print("[MOEDBG-PRE] err %r" % (_dbg_e,), flush=True)
            # ===== MOEDBG END =====
""",
        ),
        (
            """        global_input_tokens = all_to_all(
            self.ep_group,
            permutated_local_input_tokens,
            self.output_splits,
            self.input_splits,
            use_nccl_stream=self.use_nccl_stream,
        )
""",
            """        # ===== MOEDBG A2A START (temporary diagnostic) =====
        try:
            import os as _dbg_os
            if _dbg_os.path.exists("/efs_rl/n30068855/agenticrl_v3/patches/.moe_dbg_on") and not getattr(self, "_dbg_a2a", False):
                self._dbg_a2a = True
                import torch.distributed as _dbg_td
                _dbg_i = self.input_splits.tolist() if hasattr(self.input_splits, "tolist") else list(self.input_splits)
                _dbg_o = self.output_splits.tolist() if hasattr(self.output_splits, "tolist") else list(self.output_splits)
                print("[MOEDBG-A2A] rank=%d in_shape=%s in_sum=%d out_sum=%d in=%s out=%s" % (_dbg_td.get_rank(), tuple(permutated_local_input_tokens.shape), sum(_dbg_i), sum(_dbg_o), _dbg_i, _dbg_o), flush=True)
        except Exception as _dbg_e:
            print("[MOEDBG-A2A] err %r" % (_dbg_e,), flush=True)
        # ===== MOEDBG A2A END =====
        global_input_tokens = all_to_all(
            self.ep_group,
            permutated_local_input_tokens,
            self.output_splits,
            self.input_splits,
            use_nccl_stream=self.use_nccl_stream,
        )
""",
        ),
    ]),
    # 【补丁6｜对象】Megatron-LM/megatron/core/ssm/gated_delta_net.py
    # 【目的】在 layer1 GDN 的 in_proj / conv / g / chunk_gated_delta_rule 四个阶段打印
    #        nan / absmax / g 区间 / autocast / dtype（受 .moe_dbg_on 控制），一次性定位
    #        NaN 是否产生于 GDN 内部、哪一步、以及与 autocast/dtype 的关系（本轮新增）。
    ('Megatron-LM/megatron/core/ssm/gated_delta_net.py', [('        qkvzba, _ = self.in_proj(hidden_states)\n        nvtx_range_pop(suffix="in_proj")', '        qkvzba, _ = self.in_proj(hidden_states)\n        nvtx_range_pop(suffix="in_proj")\n        # ===== GDNDBG-INPROJ START (temporary diagnostic) =====\n        try:\n            import os as _gdn_os\n            if _gdn_os.path.exists("/efs_rl/n30068855/agenticrl_v3/patches/.moe_dbg_on"):\n                import torch.distributed as _gdn_td\n                _gdn_rk = _gdn_td.get_rank() if _gdn_td.is_initialized() else 0\n                _gdn_seen = globals().setdefault("_GDNDBG_SEEN", set())\n                if (_gdn_rk, "inproj") not in _gdn_seen:\n                    _gdn_seen.add((_gdn_rk, "inproj"))\n                    print("[GDNDBG] rank=%d cp=%d tp=%d stage=in_proj zba_shape=%s dtype=%s autocast=%s zba_nan=%d zba_amax=%.4g h_shape=%s h_nan=%d h_amax=%.4g cu=%s" % (\n                        _gdn_rk, int(self.pg_collection.cp.rank()), int(self.pg_collection.tp.rank()),\n                        tuple(qkvzba.shape), str(qkvzba.dtype), str(torch.is_autocast_enabled()),\n                        int(torch.isnan(qkvzba).sum()), float(qkvzba.abs().max()),\n                        tuple(hidden_states.shape), int(torch.isnan(hidden_states).sum()), float(hidden_states.abs().max()),\n                        (cu_seqlens_q.tolist() if cu_seqlens_q is not None else None)), flush=True)\n        except Exception as _gdn_e:\n            print("[GDNDBG] inproj err %r" % (_gdn_e,), flush=True)\n        # ===== GDNDBG-INPROJ END ====='), ('        nvtx_range_pop(suffix="conv1d")', '        nvtx_range_pop(suffix="conv1d")\n        # ===== GDNDBG-CONV START (temporary diagnostic) =====\n        try:\n            import os as _gdn_os\n            if _gdn_os.path.exists("/efs_rl/n30068855/agenticrl_v3/patches/.moe_dbg_on"):\n                import torch.distributed as _gdn_td\n                _gdn_rk = _gdn_td.get_rank() if _gdn_td.is_initialized() else 0\n                _gdn_seen = globals().setdefault("_GDNDBG_SEEN", set())\n                if (_gdn_rk, "conv") not in _gdn_seen:\n                    _gdn_seen.add((_gdn_rk, "conv"))\n                    print("[GDNDBG] rank=%d cp=%d stage=conv qkv_shape=%s conv_nan=%d conv_amax=%.4g" % (\n                        _gdn_rk, int(self.pg_collection.cp.rank()), tuple(qkv.shape),\n                        int(torch.isnan(qkv).sum()), float(qkv.abs().max())), flush=True)\n        except Exception as _gdn_e:\n            print("[GDNDBG] conv err %r" % (_gdn_e,), flush=True)\n        # ===== GDNDBG-CONV END ====='), ('        g, beta = self._compute_g_and_beta(A_log_local_cp, dt_bias_local_cp, alpha, beta)\n        nvtx_range_pop(suffix="g_and_beta")', '        g, beta = self._compute_g_and_beta(A_log_local_cp, dt_bias_local_cp, alpha, beta)\n        nvtx_range_pop(suffix="g_and_beta")\n        # ===== GDNDBG-G START (temporary diagnostic) =====\n        try:\n            import os as _gdn_os\n            if _gdn_os.path.exists("/efs_rl/n30068855/agenticrl_v3/patches/.moe_dbg_on"):\n                import torch.distributed as _gdn_td\n                _gdn_rk = _gdn_td.get_rank() if _gdn_td.is_initialized() else 0\n                _gdn_seen = globals().setdefault("_GDNDBG_SEEN", set())\n                if (_gdn_rk, "g") not in _gdn_seen:\n                    _gdn_seen.add((_gdn_rk, "g"))\n                    _g4 = g.float()\n                    print("[GDNDBG] rank=%d cp=%d stage=g g_shape=%s g_min=%.4g g_max=%.4g expg_min=%.3e g_nan=%d beta_min=%.4g beta_max=%.4g" % (\n                        _gdn_rk, int(self.pg_collection.cp.rank()), tuple(g.shape),\n                        float(_g4.min()), float(_g4.max()), float(_g4.exp().min()),\n                        int(torch.isnan(_g4).sum()), float(beta.min()), float(beta.max())), flush=True)\n        except Exception as _gdn_e:\n            print("[GDNDBG] g err %r" % (_gdn_e,), flush=True)\n        # ===== GDNDBG-G END ====='), ('        nvtx_range_pop(suffix="gated_delta_rule")', '        nvtx_range_pop(suffix="gated_delta_rule")\n        # ===== GDNDBG-KERNEL START (temporary diagnostic) =====\n        try:\n            import os as _gdn_os\n            if _gdn_os.path.exists("/efs_rl/n30068855/agenticrl_v3/patches/.moe_dbg_on"):\n                import torch.distributed as _gdn_td\n                _gdn_rk = _gdn_td.get_rank() if _gdn_td.is_initialized() else 0\n                _gdn_seen = globals().setdefault("_GDNDBG_SEEN", set())\n                if (_gdn_rk, "kernel") not in _gdn_seen:\n                    _gdn_seen.add((_gdn_rk, "kernel"))\n                    _ko = core_attn_out\n                    _kbad = (~torch.isfinite(_ko[0])).any(-1).any(-1)\n                    _knb = int(_kbad.sum())\n                    print("[GDNDBG] rank=%d cp=%d stage=kernel out_shape=%s out_nan=%d first_nan_tok=%d out_amax=%.4g out_dtype=%s" % (\n                        _gdn_rk, int(self.pg_collection.cp.rank()), tuple(_ko.shape),\n                        int(torch.isnan(_ko).sum()), (int(torch.nonzero(_kbad)[0,0]) if _knb else -1),\n                        float(_ko.abs().max()), str(_ko.dtype)), flush=True)\n        except Exception as _gdn_e:\n            print("[GDNDBG] kernel err %r" % (_gdn_e,), flush=True)\n        # ===== GDNDBG-KERNEL END =====')]),
    # 【补丁7｜对象】Megatron-LM/megatron/core/ssm/gated_delta_net.py（追加在 GDNDBG 块之后）
    # 【目的】运行期诊断 + 临时兜底：
    #   GDNDUMP=1   时把 rank0 的 q/k/v/g/beta/kernel输出 前 8192 token dump 到共享盘，供离线精确复现；
    #   GDN_NANFIX=1 时把 kernel 输出的非有限值清零（临时兜底，防 NaN 路由塌缩触发 16x 派发 OOM）。
    ("Megatron-LM/megatron/core/ssm/gated_delta_net.py", [
        (
            '        # ===== GDNDBG-KERNEL END =====',
            '        # ===== GDNDBG-KERNEL END =====\n'
            '        # ===== GDNDUMP START (temporary diagnostic) =====\n'
            '        try:\n'
            '            import os as _gdl_os\n'
            '            if _gdl_os.environ.get("GDNDUMP", "0") == "1":\n'
            '                import torch.distributed as _gdl_td\n'
            '                _gdl_rk = _gdl_td.get_rank() if _gdl_td.is_initialized() else 0\n'
            '                _gdl_seen = globals().setdefault("_GDNDUMP_SEEN", set())\n'
            '                if _gdl_rk == 0 and "d" not in _gdl_seen:\n'
            '                    _gdl_seen.add("d")\n'
            '                    _gdl_n = min(8192, query.shape[1])\n'
            '                    torch.save({"q": query[:, :_gdl_n].detach().float().cpu(),\n'
            '                                "k": key[:, :_gdl_n].detach().float().cpu(),\n'
            '                                "v": value[:, :_gdl_n].detach().float().cpu(),\n'
            '                                "g": g[:, :_gdl_n].detach().float().cpu(),\n'
            '                                "beta": beta[:, :_gdl_n].detach().float().cpu(),\n'
            '                                "out": core_attn_out[:, :_gdl_n].detach().float().cpu()},\n'
            '                               "/efs_rl/n30068855/agenticrl_v3/patches/gdn_dump_r0.pt")\n'
            '                    print("[GDNDUMP] rank=0 T=%d slice=%d saved q_amax=%.4g k_amax=%.4g v_amax=%.4g g_dtype=%s out_nan=%d" % (query.shape[1], _gdl_n, float(query.abs().max()), float(key.abs().max()), float(value.abs().max()), str(g.dtype), int(torch.isnan(core_attn_out).sum())), flush=True)\n'
            '            if _gdl_os.environ.get("GDN_NANFIX", "0") == "1":\n'
            '                _gdl_bad = int((~torch.isfinite(core_attn_out)).sum())\n'
            '                if _gdl_bad > 0:\n'
            '                    core_attn_out = torch.nan_to_num(core_attn_out, nan=0.0, posinf=0.0, neginf=0.0)\n'
            '                    (core_attn_out.register_hook(lambda _g: torch.nan_to_num(_g, nan=0.0, posinf=0.0, neginf=0.0)) if core_attn_out.requires_grad else None)\n'
            '                    print("[GDNNANFIX] sanitized %d non-finite elems" % _gdl_bad, flush=True)\n'
            '        except Exception as _gdl_e:\n'
            '            print("[GDNDUMP] err %r" % (_gdl_e,), flush=True)\n'
            '        # ===== GDNDUMP END =====',
        ),
    ]),]


def _clear_pycache(path):
    d = os.path.dirname(path)
    stem = os.path.basename(path)[:-3]
    cache = os.path.join(d, "__pycache__")
    if not os.path.isdir(cache):
        return
    for name in os.listdir(cache):
        if name.startswith(stem + ".") and name.endswith(".pyc"):
            try:
                os.remove(os.path.join(cache, name))
            except OSError:
                pass


def apply_one(root, rel, pairs, check, strict):
    path = os.path.join(root, rel)
    if not os.path.isfile(path):
        print("[rtpatch] %s: not present, skip" % rel)
        return "missing"
    src = io.open(path, encoding="utf-8").read()
    if all(new in src for _, new in pairs):
        print("[rtpatch] %s: already patched" % rel)
        return "ok"
    if not all(old in src for old, _ in pairs):
        msg = "[rtpatch] %s: anchors not found (image version differs?)" % rel
        print(msg)
        if strict:
            raise SystemExit(msg)
        return "mismatch"
    if check:
        print("[rtpatch] %s: would patch (%d hunk(s))" % (rel, len(pairs)))
        return "would_patch"
    out = src
    for old, new in pairs:
        if out.count(old) != 1:
            raise SystemExit("[rtpatch] %s: anchor not unique (%d)" % (rel, out.count(old)))
        out = out.replace(old, new, 1)
    bak = path + ".orig_rtpatch"
    if not os.path.exists(bak):
        io.open(bak, "w", encoding="utf-8", newline="\n").write(src)
    io.open(path, "w", encoding="utf-8", newline="\n").write(out)
    _clear_pycache(path)
    print("[rtpatch] %s: patched (%d hunk(s))" % (rel, len(pairs)))
    return "patched"



def main():
    results = []
    bad = False
    for rel, pairs in PATCHES:
        try:
            st = apply_one("/", rel, pairs, False, True)
        except SystemExit:
            raise
        except Exception as exc:
            print("[rtpatch] %s: ERROR %s: %s" % (rel, type(exc).__name__, exc))
            st = "error"
        results.append((rel, st))
        if st in ("mismatch", "error"):
            bad = True
    print("[rtpatch] done: " + ", ".join("%s=%s" % (r.split("/")[-1], s) for r, s in results))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
RTPATCH_PY
if [ $? -ne 0 ]; then
  echo "[rtpatch] FATAL: 镜像补丁失败于 ${LOCAL_IP}，终止以防带错误源码跑多机"
  exit 1
fi
# 【补丁8｜对象】Megatron-LM/megatron/core/ssm/gated_delta_net.py
# 【目的】给 GDN(线性注意力)层加 activation recompute。
#   外层 Megatron "full" recompute 只覆盖标准 transformer 层；GDN 是独立层类型，
#   其前向大激活(qkvzba/qkv/gate/beta/core_attn_out)在 backward 期间常驻，
#   1M 下同一 PP stage(5 层)累积约 22 GiB，是 actor backward OOM 的主因。
#   这里把 GatedDeltaNet.forward 整体包一层 torch.utils.checkpoint(use_reentrant=False)，
#   让前向在 backward 时按层重算并及时释放，把峰值从"5 层累积"压到"约 1 层"。
#   由 GDN_ACT_RECOMPUTE=1 打开；rollout/eval(无 grad) 不生效，不影响推理。
# =============================================================================
export GDN_ACT_RECOMPUTE="${GDN_ACT_RECOMPUTE:-1}"
python3 - <<'RTPATCH_GDN_RECOMPUTE'
import io, sys, os

path = sys.argv[1] if len(sys.argv) > 1 else "/Megatron-LM/megatron/core/ssm/gated_delta_net.py"
src = io.open(path, encoding="utf-8").read()

if "GDN_ACT_RECOMPUTE" in src and "_forward_impl(" in src:
    print("[gdn-recompute] already patched")
    sys.exit(0)

anchor = (
    "    def forward(\n"
    "        self,\n"
    "        hidden_states: Tensor,\n"
    "        attention_mask: Tensor,\n"
    "        inference_context: Optional[BaseInferenceContext] = None,\n"
)
if anchor not in src:
    print("[gdn-recompute] ANCHOR NOT FOUND")
    sys.exit(2)

renamed = anchor.replace("    def forward(", "    def _forward_impl(", 1)
src = src.replace(anchor, renamed, 1)

wrapper = '''    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor,
        inference_context: Optional[BaseInferenceContext] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        sequence_len_offset: Optional[int] = None,
        *,
        inference_params: Optional[BaseInferenceContext] = None,
        **kwargs,
    ):
        # Activation recompute for the linear-attention (GDN) layer. The outer
        # Megatron "full" recompute covers standard transformer layers; GDN is a
        # separate layer type and its large forward activations (qkvzba/qkv/gate/
        # beta/core_attn_out) otherwise stay resident for backward. Recomputing
        # the whole GDN forward bounds the peak at ~one layer instead of all
        # layers of the pipeline stage. Gated by GDN_ACT_RECOMPUTE=1.
        import os as _gdn_os
        _rec = (
            _gdn_os.environ.get("GDN_ACT_RECOMPUTE", "0") == "1"
            and self.training
            and torch.is_grad_enabled()
            and hidden_states.requires_grad
            and inference_context is None
            and inference_params is None
        )
        if not _rec:
            return self._forward_impl(
                hidden_states,
                attention_mask,
                inference_context=inference_context,
                packed_seq_params=packed_seq_params,
                sequence_len_offset=sequence_len_offset,
                inference_params=inference_params,
                **kwargs,
            )
        import torch.utils.checkpoint as _ckpt
        return _ckpt.checkpoint(
            self._forward_impl,
            hidden_states,
            attention_mask,
            inference_context=inference_context,
            packed_seq_params=packed_seq_params,
            sequence_len_offset=sequence_len_offset,
            inference_params=inference_params,
            use_reentrant=False,
            **kwargs,
        )

'''

src = src.replace("    def _forward_impl(", wrapper + "    def _forward_impl(", 1)
io.open(path, "w", encoding="utf-8", newline="\n").write(src)
print("[gdn-recompute] patched", path)
RTPATCH_GDN_RECOMPUTE
if [ $? -ne 0 ]; then
  echo "[gdn-recompute] FATAL: GDN activation-recompute patch failed on ${LOCAL_IP}, abort"
  exit 1
fi
# =============================================================================
# 【补丁8】END
# =============================================================================

# =============================================================================
# 【补丁9｜对象】MindSpeed/mindspeed/core/ssm/npu_chunk_gated_delta_rule.py
# 【目的】让 GDN(线性注意力)的 chunk 大小可由环境变量控制（默认 64，行为不变）。
#   GDN 的 forward/backward 里有大量 O(T*chunk) 的 chunk 局部中间张量
#   （A/decay_mask/v_new/dv_h 等），1M 序列下这部分是 GDN backward 的主要瞬时峰值。
#   把 chunk 减半（GDN_CHUNK_SIZE=32）可近似把这类瞬时缓冲减半，作为 GDN 激活重算
#   （补丁8）之外的第二档显存调节手段；同时更小的 chunk 也可能避开 1M 下 OPP kernel
#   的数值发散（NaN）区间。默认 64 = 与原实现完全一致，仅在显式设置时生效。
# =============================================================================
export GDN_CHUNK_SIZE="${GDN_CHUNK_SIZE:-64}"
python3 - <<'RTPATCH_GDN_CHUNK'
import io, sys

path = "/MindSpeed/mindspeed/core/ssm/npu_chunk_gated_delta_rule.py"
src = io.open(path, encoding="utf-8").read()
if "GDN_CHUNK_SIZE" in src:
    print("[gdn-chunk] already patched")
    sys.exit(0)

anchor = "    cu_seqlens=None,\n    chunk_size=64,\n    head_first=False,\n)"
if anchor not in src:
    print("[gdn-chunk] ANCHOR NOT FOUND")
    sys.exit(2)
src = src.replace(anchor, "    cu_seqlens=None,\n    chunk_size=None,\n    head_first=False,\n)", 1)

doc = '    """Run GDR with BTHD public tensors and AscendC raw main operators."""\n'
inject = doc + (
    '    if chunk_size is None:\n'
    '        import os as _gc_os\n'
    '        chunk_size = int(_gc_os.environ.get("GDN_CHUNK_SIZE", "64"))\n'
)
if doc not in src:
    print("[gdn-chunk] DOCSTRING ANCHOR NOT FOUND")
    sys.exit(2)
src = src.replace(doc, inject, 1)
io.open(path, "w", encoding="utf-8", newline="\n").write(src)
print("[gdn-chunk] patched", path)
RTPATCH_GDN_CHUNK
if [ $? -ne 0 ]; then
  echo "[gdn-chunk] FATAL: GDN chunk-size patch failed on ${LOCAL_IP}, abort"
  exit 1
fi
# =============================================================================
# 【补丁9】END
# =============================================================================
# =============================================================================
# 【RTPATCH 镜像内源码补丁区】END
# =============================================================================


# EXP_NAME="run_qwen3_235b_a22b_megatron"
EXP_NAME="run_train_no_pd"
SUB_EXP_NAME="${SUB_EXP_NAME:-v3-yundao-1m-oomfix}"
DEFAULT_SH=${EXP_NAME}.sh
#=====================================================================================================================
LOG_PATH="/efs_rl/n30068855/agenticrl_v3/logs/tcx_claude_code_marathon_1m_8nodes"
mkdir -p ${LOG_PATH}/tmp
# if [ "$MASTER_ADDR" = "$CURRENT_IP" ]; then
if [[ "${NODE_RANK}" -eq 0 ]]; then
  # 主节点生成统一的时间戳
  rm -rf ${LOG_PATH}/tmp/*
  UNIFIED_TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")
  echo $UNIFIED_TIMESTAMP > ${LOG_PATH}/tmp/unified_timestamp_${EXP_NAME}.txt
else
  # 从节点等待并读取主节点生成的时间戳
  sleep 2
  while [ ! -f ${LOG_PATH}/tmp/unified_timestamp_${EXP_NAME}.txt ]; do
    sleep 1
  done
  UNIFIED_TIMESTAMP=$(cat ${LOG_PATH}/tmp/unified_timestamp_${EXP_NAME}.txt)
fi
# 所有节点使用相同的时间戳创建目录
export JOB_LOG_DIR=${LOG_PATH}/${EXP_NAME}-${UNIFIED_TIMESTAMP}-${SUB_EXP_NAME}
LOG_FILE=${JOB_LOG_DIR}/${EXP_NAME}.log
NODE_LIST_FILE=${JOB_LOG_DIR}/node_list.txt
export ASCEND_PROCESS_LOG_PATH=${JOB_LOG_DIR}/plog/
export MY_PROFILING_PATH=${JOB_LOG_DIR}/profiling
# disabled for long 1M runs (per-step snapshot overhead): export VERL_NPU_MEMORY_SNAPSHOT_DIR="${VERL_NPU_MEMORY_SNAPSHOT_DIR:-${MY_PROFILING_PATH}/npu_memory_snapshots}"
export ROLLOUT_PROFILE_PATH=${MY_PROFILING_PATH}/vllm
# 确保目录存在（所有节点都尝试创建，但只有主节点会成功创建父目录）
mkdir -p ${JOB_LOG_DIR}
mkdir -p ${ASCEND_PROCESS_LOG_PATH}
mkdir -p ${MY_PROFILING_PATH}
# 【补丁11】归档本节点的 sandbox 连通性检查日志，便于事后定位 rollout 连不上沙箱
[ -f "${SANDBOX_CHECK_LOG}" ] && cp -f "${SANDBOX_CHECK_LOG}" ${JOB_LOG_DIR}/sandbox_check_$(hostname).log 2>/dev/null
#=====================================================================================================================
# if [ "$MASTER_ADDR" = "$CURRENT_IP" ]; then
if [[ "${NODE_RANK}" -eq 0 ]]; then
  # 主节点启动

  echo "${CURRENT_IP} *" >> ${NODE_LIST_FILE}
  cp $(dirname $0)/${DEFAULT_SH} ${JOB_LOG_DIR}/.
  cp $(dirname $0)/run_train_no_pd.sh ${JOB_LOG_DIR}/.
  cp $(realpath "$0") ${JOB_LOG_DIR}/.
  ray start --head --port 6766 --dashboard-host=$MASTER_ADDR --node-ip-address=$MASTER_ADDR --dashboard-port=8260 --resources='{"NPU": '$NPUS_PER_NODE'}'
  while true; do
      ray_status_output=$(ray status)
      npu_count=$(echo "$ray_status_output" | grep -oP '(?<=/)\d+\.\d+(?=\s*NPU)' | head -n 1)
      npu_count_int=$(echo "$npu_count" | awk '{print int($1)}')
      device_count=$((npu_count_int / $NPUS_PER_NODE))
      # 判断 device_count 是否与 NNODES 相等
      if [ "$device_count" -eq "$NNODES" ]; then
          echo "Ray cluster is ready with $device_count devices (from $npu_count NPU resources), starting Python script."
          ray status
          bash $(dirname $0)/${DEFAULT_SH} # 2>&1 | tee $LOG_FILE
          break
      else
          echo "Waiting for Ray to allocate $NNODES devices. Current device count: $device_count"
          sleep 5
      fi
  done
else
  REPO_ROOT="/efs_rl/n30068855/agenticrl_v3/uni-agent"
  cd "${REPO_ROOT}"
  # 子节点尝试往主节点注册ray直到成功
  echo "${CURRENT_IP}" >> ${NODE_LIST_FILE}
  while true; do
      # 尝试连接 Ray 集群
      sleep 5
      ray start --address="$MASTER_ADDR:6766" --resources='{"NPU": '$NPUS_PER_NODE'}' --node-ip-address=$CURRENT_IP
      # 检查连接是否成功
      ray status
      if [ $? -eq 0 ]; then
          echo "Successfully connected to the Ray cluster!"
          break
      else
          echo "Failed to connect to the Ray cluster. Retrying in 5 seconds..."
          sleep 5
      fi
  done
fi
sleep 600
