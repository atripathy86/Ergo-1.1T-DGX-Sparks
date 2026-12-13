#!/usr/bin/env bash
# Settings in precedence order: exported environment, scripts/local.sh, .env, the defaults below.
# TP=4 only (spark1 rank 0 + spark2..spark4 ranks 1..3), weights served over NFS from spark1, Q5 Hadamard KV cache (opt-in FP8 KV).
[[ "${_ERGO_CONFIG_LOADED:-0}" == 1 ]] && return 0
_ERGO_CONFIG_LOADED=1
REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
if [[ -f "$REPO_ROOT/scripts/local.sh" ]]; then
  declare -A _cfg_env=()
  while IFS= read -r _cfg_key; do _cfg_env[$_cfg_key]=${!_cfg_key}; done < <(compgen -e)
  # shellcheck source=/dev/null
  source "$REPO_ROOT/scripts/local.sh"
  for _cfg_key in "${!_cfg_env[@]}"; do export "$_cfg_key=${_cfg_env[$_cfg_key]}"; done
  unset _cfg_env
fi
if [[ -f "$REPO_ROOT/.env" ]]; then
  while IFS= read -r _cfg_line || [[ -n "$_cfg_line" ]]; do
    [[ "$_cfg_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _cfg_key=${BASH_REMATCH[2]}; _cfg_value=${BASH_REMATCH[3]}
    if [[ "$_cfg_value" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$_cfg_value" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      _cfg_value=${BASH_REMATCH[1]}
    else
      _cfg_value=${_cfg_value%%#*}; _cfg_value=${_cfg_value%"${_cfg_value##*[![:space:]]}"}
    fi
    [[ -n "${!_cfg_key+set}" ]] || export "$_cfg_key=$_cfg_value"
  done < "$REPO_ROOT/.env"
fi
unset _cfg_key _cfg_line _cfg_value

# --- pinned engine build (hashed into the image tag with docker/, patches/engine/*.patch, and patches/engine-mul1/*.patch) ---
ERGO_MCG="${ERGO_MCG:-0}"
if [[ "$ERGO_MCG" == 1 ]]; then
  ERGO_CODEBOOK="mcg"
else
  ERGO_MCG=0
  ERGO_CODEBOOK="mul1"
fi
TF_REPO="${TF_REPO:-https://github.com/ashhart/TensorFold.git}"
TF_REF="${TF_REF:-bf1a2eb229fca83bda61125122b22c4edd5a5033}"
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
ZIG_SHA256="${ZIG_SHA256:-9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8}"
SM="${SM:-121}"
ZIG_CPU="${ZIG_CPU:-native}"
IMAGE="${IMAGE:-}"
IMAGE_REPO="${IMAGE_REPO:-tensorfold-ergo-spark}"
DOCKER_BUILD_FLAGS="${DOCKER_BUILD_FLAGS:-}"
TF_BIN="${TF_BIN:-/usr/local/bin/tensorfold-native}"
CONTAINER_NAME="${CONTAINER_NAME:-ergo-spark}"
CONTAINER_USER="${CONTAINER_USER-$(id -u):$(id -g)}"

# --- four Sparks (TP=4 only) -----------------------------------------------------------------------------------------
TP=4
WORKER="${WORKER:-spark2}"
WORKER2="${WORKER2:-spark3}"
WORKER3="${WORKER3:-spark4}"
SSH_OPTS="${SSH_OPTS:--o BatchMode=yes -o ConnectTimeout=10 -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-ergo-%C -o ControlPersist=300}"

MASTER_ADDR="${MASTER_ADDR:-10.80.0.1}"
SOCKET_IFNAME="${SOCKET_IFNAME:-enp1s0f1np1}"
NCCL_IB_HCA="${NCCL_IB_HCA:-rocep1s0f1,roceP2p1s0f1}"
NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-}"
NCCL_CHANNELS="${NCCL_CHANNELS:-4}"
NCCL_MAX_CTAS="${NCCL_MAX_CTAS:-2}"
if [[ "${FABRIC_EXPECT:-mesh}" == ring ]]; then
  TF_COMM_BACKEND="${TF_COMM_BACKEND:-nccl}"
  TF_TP_PLAN_LINK="${TF_TP_PLAN_LINK:-nccl}"
else
  TF_COMM_BACKEND="${TF_COMM_BACKEND:-roce}"
  TF_TP_PLAN_LINK="${TF_TP_PLAN_LINK:-rdma}"
fi
TF_TP_ROCE_FALLBACK="${TF_TP_ROCE_FALLBACK:-nccl}"
TF_TP_ROCE_FAST="${TF_TP_ROCE_FAST:-1}"
TF_TP_ROCE_CPU="${TF_TP_ROCE_CPU:-19}"
TF_TP_MAILBOX_MAX_KB="${TF_TP_MAILBOX_MAX_KB:-1024}"
TF_TP_PLAN_PIN="${TF_TP_PLAN_PIN:-auto}"
TF_ERGO_DENSE_Q8="${TF_ERGO_DENSE_Q8:-1}"
PORT="${PORT:-8888}"
HOST="${HOST:-0.0.0.0}"
NCCL_PORT="${NCCL_PORT:-29580}"
SERVED_NAME="${SERVED_NAME:-Ergo-1.1T}"

# --- weights (NFS from spark1 -> spark2..spark4) ---------------------------------------------------------------------
if [[ "$ERGO_MCG" == 1 ]]; then
  MODEL_DIR="${MODEL_DIR:-${HOME}/models/hf/Ergo-1.1T-EXL3-2.5bpw}"
  NFS_VOLUME_NAME="${NFS_VOLUME_NAME:-ergo-11t-exl3-25bpw}"
  HF_REPO="${HF_REPO:-}"
else
  MODEL_DIR="${MODEL_DIR:-${HOME}/models/hf/Ergo-1.1T-EXL3-2.5bpw-mul1}"
  NFS_VOLUME_NAME="${NFS_VOLUME_NAME:-ergo-11t-exl3-25bpw-mul1}"
  HF_REPO="${HF_REPO:-Mia-AiLab/Ergo-1.1T-EXL3-v2-2.5bpw}"
fi
AUTO_DOWNLOAD="${AUTO_DOWNLOAD:-1}"
NFS_SERVER="${NFS_SERVER:-10.80.0.1}"
NFS_MODEL_PATH="${NFS_MODEL_PATH:-$MODEL_DIR}"
NFS_MOUNT_OPTS="${NFS_MOUNT_OPTS:-ro,nfsvers=4.2,rsize=1048576,wsize=1048576,nconnect=8,hard,timeo=600,retrans=2}"
DSPARK_DIR="${DSPARK_DIR:-${HOME}/models/hf/Ergo-dspark}"
DSPARK_HF_REPO="${DSPARK_HF_REPO:-Amazon-FMR/Ergo-dspark}"
NFS_DSPARK_PATH="${NFS_DSPARK_PATH:-$DSPARK_DIR}"
DSPARK_VOLUME_NAME="${DSPARK_VOLUME_NAME:-ergo-dspark}"

# --- serving (Q5 Hadamard KV cache via TF_ERGO_KV5=1 by default for mul1, FP8 KV for --mcg + Ergo-dspark) ------------
KV="${KV:-fp8}"
if [[ "$ERGO_MCG" == 1 ]]; then
  TF_ERGO_KV5="${TF_ERGO_KV5:-0}"
  PARALLEL="${PARALLEL:-4}"
  CONTEXT="${CONTEXT:-262144}"
else
  TF_ERGO_KV5="${TF_ERGO_KV5:-1}"
  PARALLEL="${PARALLEL:-4}"
  CONTEXT="${CONTEXT:-524288}"
fi
MEMORY_RESERVE_GIB="${MEMORY_RESERVE_GIB:-6.5}"
HOST_CACHE_GIB="${HOST_CACHE_GIB:-0}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-$REPO_ROOT/templates/ergo.jinja}"
# From tensorfold-recipe-extras: keep decode streams responsive during long prefills
PREFILL_SHARE="${PREFILL_SHARE:-0.68}"
PREFILL_BUDGET="${PREFILL_BUDGET:-}"
# From tensorfold-recipe-extras: optional extra EOS stop tokens (comma-separated)
TF_EXTRA_EOS="${TF_EXTRA_EOS:-}"
SERVE_EXTRA_ARGS="${SERVE_EXTRA_ARGS:-}"

# --- operational / logs ----------------------------------------------------------------------------------------------
STATE_DIR="${STATE_DIR:-$REPO_ROOT/.state}"
LOG_DIR="${LOG_DIR:-$REPO_ROOT/logs}"
LOG_KEEP="${LOG_KEEP:-10}"
STOP_TIMEOUT="${STOP_TIMEOUT:-30}"
READY_TIMEOUT="${READY_TIMEOUT:-1200}"
DRY_RUN="${DRY_RUN:-0}"

export REPO_ROOT ERGO_MCG ERGO_CODEBOOK TF_REPO TF_REF ZIG_VERSION ZIG_SHA256 SM ZIG_CPU IMAGE IMAGE_REPO DOCKER_BUILD_FLAGS TF_BIN
export CONTAINER_NAME CONTAINER_USER TP WORKER WORKER2 WORKER3 SSH_OPTS
export MASTER_ADDR SOCKET_IFNAME NCCL_IB_HCA NCCL_IB_GID_INDEX NCCL_CHANNELS NCCL_MAX_CTAS TF_COMM_BACKEND TF_TP_ROCE_FALLBACK TF_TP_ROCE_FAST TF_TP_ROCE_CPU TF_TP_MAILBOX_MAX_KB TF_TP_PLAN_PIN TF_TP_PLAN_LINK TF_ERGO_DENSE_Q8 PORT HOST NCCL_PORT SERVED_NAME
export MODEL_DIR HF_REPO AUTO_DOWNLOAD NFS_SERVER NFS_MODEL_PATH NFS_VOLUME_NAME NFS_MOUNT_OPTS DSPARK_DIR DSPARK_HF_REPO NFS_DSPARK_PATH DSPARK_VOLUME_NAME
export KV TF_ERGO_KV5 PARALLEL CONTEXT MEMORY_RESERVE_GIB HOST_CACHE_GIB CHAT_TEMPLATE
export PREFILL_SHARE PREFILL_BUDGET TF_EXTRA_EOS SERVE_EXTRA_ARGS
export STATE_DIR LOG_DIR LOG_KEEP STOP_TIMEOUT READY_TIMEOUT DRY_RUN
