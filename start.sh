#!/usr/bin/env bash
# Serve Amazon-FMR/Ergo-1.1T-EXL3 on 4x DGX Sparks (TP=4 only, spark1..spark4, NFS weights, Q5 Hadamard KV cache).
# Default: mul1 quant ($HOME/models/hf/Ergo-1.1T-EXL3-2.5bpw-mul1). Pass --mcg (or ERGO_MCG=1) for mcg quants.
# Usage: ./start.sh [restart] [--mcg]
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

DO_RESTART=0
for _arg in "$@"; do
  case "$_arg" in
    restart) DO_RESTART=1 ;;
    --mcg) export ERGO_MCG=1 ;;
    *) echo "Usage: ./start.sh [restart] [--mcg]" >&2; exit 2 ;;
  esac
done

# shellcheck source=scripts/config.sh
source ./scripts/config.sh
# shellcheck source=scripts/nodes.sh
source ./scripts/nodes.sh
# shellcheck source=scripts/prepare.sh
source ./scripts/prepare.sh

B=$'\033[1m'; M=$'\033[1;35m'; G=$'\033[1;32m'; D=$'\033[2m'; R=$'\033[0m'
[[ -t 1 ]] || { B=; M=; G=; D=; R=; }
# shellcheck source=scripts/banner.sh
source ./scripts/banner.sh
echo
banner
echo

if [[ "$DO_RESTART" == 1 ]]; then
  ./stop.sh
fi

mkdir -p "$STATE_DIR" "$LOG_DIR"
exec 8>"$STATE_DIR/start.lock"
flock -n 8 || fail "Another start or stop is in progress."

if [[ "${FABRIC_EXPECT:-mesh}" == ring ]]; then
  # shellcheck source=scripts/switchless.sh
  source ./scripts/switchless.sh
  setup_switchless
fi

prepare_weights
prepare_image
prepare_nfs

# Refuse if already running
if docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  fail "Container $CONTAINER_NAME already exists on spark1. Run ./stop.sh or ./start.sh restart."
fi
for i in $(worker_ids); do
  if wssh_n "$i" docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
    fail "Container $CONTAINER_NAME already exists on $(whost "$i"). Run ./stop.sh or ./start.sh restart."
  fi
done

RUN_LOG_DIR="$LOG_DIR/run-tp4-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$RUN_LOG_DIR"
ln -sfn "$RUN_LOG_DIR" "$LOG_DIR/current"

GID_IDX="${SL_GID[0]:-${NCCL_IB_GID_INDEX:-$(detect_gid_index "${SL_HCAS[0]:-$NCCL_IB_HCA}")}}"
TF_ERGO_ALLOC_SHARED_DRAFTS="${TF_ERGO_ALLOC_SHARED_DRAFTS:-0}"
TF_ERGO_DSPARK_ADAPTIVE_K_SAMP="${TF_ERGO_DSPARK_ADAPTIVE_K_SAMP:-1}"
TF_TP_ROCE_SINGLE_KB="${TF_TP_ROCE_SINGLE_KB:-32}"
KV_LABEL="$KV"
if [[ "$ERGO_MCG" != 1 && "${TF_ERGO_KV5:-1}" != 0 ]]; then
  KV_LABEL="q5"
fi
log "Starting Ergo-1.1T TP=4 ($IMAGE, CODEBOOK=$ERGO_CODEBOOK, KV=$KV_LABEL, CONTEXT=$CONTEXT, PARALLEL=$PARALLEL, GID=$GID_IDX, PREFILL_SHARE=$PREFILL_SHARE)"

# Ensure shared rank secret exists on spark1 and is synced to spark2..spark4 (mode 600).
RANK_SECRET="$STATE_DIR/rank.secret"
WORKER_RANK_SECRET="/tmp/ergo-spark-rank.secret"
if [[ ! -s "$RANK_SECRET" ]]; then
  head -c 32 /dev/urandom | base64 > "$RANK_SECRET"
  chmod 600 "$RANK_SECRET"
fi
for i in $(worker_ids); do
  wssh "$i" "umask 077 && cat > '$WORKER_RANK_SECRET' && chmod 600 '$WORKER_RANK_SECRET'" < "$RANK_SECRET"
done

common_env() {
  local rank="$1"
  local gid="$2"
  local args=(
    -e "HF_HUB_OFFLINE=1"
    -e "TENSORFOLD_NO_UPDATE_CHECK=1"
    -e "TENSORFOLD_NO_LIVE=1"
    -e "CUDA_DEVICE_ORDER=PCI_BUS_ID"
    -e "CUDA_CACHE_PATH=/cache/nv"
    -e "TENSORFOLD_MEMORY_RESERVE_GIB=${MEMORY_RESERVE_GIB}"
    -e "NCCL_COMM_ID=${MASTER_ADDR}:${NCCL_PORT}"
    -e "NCCL_SOCKET_IFNAME=${SL_DEV[$rank]:-$SOCKET_IFNAME}"
    -e "NCCL_IB_HCA=${SL_HCAS[$rank]:-$NCCL_IB_HCA}"
    -e "NCCL_IB_GID_INDEX=${gid}"
    -e "NCCL_MIN_NCHANNELS=${NCCL_CHANNELS}"
    -e "NCCL_MAX_NCHANNELS=${NCCL_CHANNELS}"
    -e "TF_COMM_BACKEND=${TF_COMM_BACKEND}"
    -e "TF_TP_ROCE_FALLBACK=${TF_TP_ROCE_FALLBACK}"
    -e "TF_TP_ROCE_FAST=${TF_TP_ROCE_FAST}"
    -e "TF_TP_ROCE_CPU=${TF_TP_ROCE_CPU}"
    -e "TF_TP_MAILBOX_MAX_KB=${TF_TP_MAILBOX_MAX_KB}"
    -e "TF_TP_PLAN_PIN=${TF_TP_PLAN_PIN}"
    -e "TF_ERGO_DENSE_Q8=${TF_ERGO_DENSE_Q8}"
    -e "TENSORFOLD_PREFILL_SHARE=${PREFILL_SHARE}"
  )
  [[ -z "${TENSORFOLD_API_KEY:-}" ]] || args+=(-e "TENSORFOLD_API_KEY=${TENSORFOLD_API_KEY}")
  [[ -z "${PREFILL_BUDGET:-}" ]] || args+=(-e "TENSORFOLD_PREFILL_BUDGET=${PREFILL_BUDGET}")
  [[ -z "${TF_EXTRA_EOS:-}" ]] || args+=(-e "TF_EXTRA_EOS=${TF_EXTRA_EOS}")
  [[ -z "${TF_ERGO_NO_GRAPH:-}" ]] || args+=(-e "TF_ERGO_NO_GRAPH=${TF_ERGO_NO_GRAPH}")
  [[ -z "${TF_ERGO_KV5:-}" ]] || args+=(-e "TF_ERGO_KV5=${TF_ERGO_KV5}")
  [[ -z "${TF_ERGO_PROFILE:-}" ]] || args+=(-e "TF_ERGO_PROFILE=${TF_ERGO_PROFILE}")
  [[ -z "${TF_ERGO_PREFILL_PIPELINE:-}" ]] || args+=(-e "TF_ERGO_PREFILL_PIPELINE=${TF_ERGO_PREFILL_PIPELINE}")
  [[ -z "${TF_ERGO_PREFILL_2PHASE:-}" ]] || args+=(-e "TF_ERGO_PREFILL_2PHASE=${TF_ERGO_PREFILL_2PHASE}")
  [[ -z "${TF_ERGO_PREFILL_DYN_EXDN:-}" ]] || args+=(-e "TF_ERGO_PREFILL_DYN_EXDN=${TF_ERGO_PREFILL_DYN_EXDN}")
  [[ -z "${TF_ERGO_PREFILL_K_DEFER:-}" ]] || args+=(-e "TF_ERGO_PREFILL_K_DEFER=${TF_ERGO_PREFILL_K_DEFER}")
  [[ -z "${TF_ERGO_M0:-}" ]] || args+=(-e "TF_ERGO_M0=${TF_ERGO_M0}")
  [[ -z "${TF_ERGO_DECODE_OVERLAP:-}" ]] || args+=(-e "TF_ERGO_DECODE_OVERLAP=${TF_ERGO_DECODE_OVERLAP}")
  [[ -z "${TF_ERGO_DEC_PLAN32:-}" ]] || args+=(-e "TF_ERGO_DEC_PLAN32=${TF_ERGO_DEC_PLAN32}")
  [[ -z "${TF_ERGO_Q8_TC_SMALL:-}" ]] || args+=(-e "TF_ERGO_Q8_TC_SMALL=${TF_ERGO_Q8_TC_SMALL}")
  [[ -z "${TF_ERGO_Q8_FAST_DEC:-}" ]] || args+=(-e "TF_ERGO_Q8_FAST_DEC=${TF_ERGO_Q8_FAST_DEC}")
  [[ -z "${TF_ERGO_Q8_C128_MASK:-}" ]] || args+=(-e "TF_ERGO_Q8_C128_MASK=${TF_ERGO_Q8_C128_MASK}")
  [[ -z "${TF_ERGO_ROCE_SUM:-}" ]] || args+=(-e "TF_ERGO_ROCE_SUM=${TF_ERGO_ROCE_SUM}")
  [[ -z "${TF_ERGO_ROCE_FUSE:-}" ]] || args+=(-e "TF_ERGO_ROCE_FUSE=${TF_ERGO_ROCE_FUSE}")
  [[ -z "${TF_ERGO_ROCE_FUSE_DSPARK:-}" ]] || args+=(-e "TF_ERGO_ROCE_FUSE_DSPARK=${TF_ERGO_ROCE_FUSE_DSPARK}")
  [[ -z "${TF_ERGO_PREFILL_MB1_SPLIT:-}" ]] || args+=(-e "TF_ERGO_PREFILL_MB1_SPLIT=${TF_ERGO_PREFILL_MB1_SPLIT}")
  [[ -z "${TF_ERGO_PREFILL_ATTN_SPLITK:-}" ]] || args+=(-e "TF_ERGO_PREFILL_ATTN_SPLITK=${TF_ERGO_PREFILL_ATTN_SPLITK}")
  [[ -z "${TF_ERGO_PREFILL_SHUP_FUSED:-}" ]] || args+=(-e "TF_ERGO_PREFILL_SHUP_FUSED=${TF_ERGO_PREFILL_SHUP_FUSED}")
  [[ -z "${TF_ERGO_DECODE_DR_OVERLAP:-}" ]] || args+=(-e "TF_ERGO_DECODE_DR_OVERLAP=${TF_ERGO_DECODE_DR_OVERLAP}")
  [[ -z "${TF_ERGO_PREFILL_L0_PIPE:-}" ]] || args+=(-e "TF_ERGO_PREFILL_L0_PIPE=${TF_ERGO_PREFILL_L0_PIPE}")
  [[ -z "${TF_ERGO_PREFILL_L63_PIPE:-}" ]] || args+=(-e "TF_ERGO_PREFILL_L63_PIPE=${TF_ERGO_PREFILL_L63_PIPE}")
  [[ -z "${TF_ERGO_PREFILL_W8A8:-}" ]] || args+=(-e "TF_ERGO_PREFILL_W8A8=${TF_ERGO_PREFILL_W8A8}")
  [[ -z "${TF_ERGO_PREFILL_W8A8_FUSED:-}" ]] || args+=(-e "TF_ERGO_PREFILL_W8A8_FUSED=${TF_ERGO_PREFILL_W8A8_FUSED}")
  [[ -z "${TF_ERGO_FUSED_S8:-}" ]] || args+=(-e "TF_ERGO_FUSED_S8=${TF_ERGO_FUSED_S8}")
  [[ -z "${TF_ERGO_PREFILL_FP8_QK:-}" ]] || args+=(-e "TF_ERGO_PREFILL_FP8_QK=${TF_ERGO_PREFILL_FP8_QK}")
  [[ -z "${TF_ERGO_PREFILL_FP8_PV:-}" ]] || args+=(-e "TF_ERGO_PREFILL_FP8_PV=${TF_ERGO_PREFILL_FP8_PV}")
  [[ -z "${TF_ERGO_PREFILL_FP8_EXL3:-}" ]] || args+=(-e "TF_ERGO_PREFILL_FP8_EXL3=${TF_ERGO_PREFILL_FP8_EXL3}")
  [[ -z "${TF_ERGO_PREFILL_W8A8_QKV:-}" ]] || args+=(-e "TF_ERGO_PREFILL_W8A8_QKV=${TF_ERGO_PREFILL_W8A8_QKV}")
  [[ -z "${TF_ERGO_SHARDED_SAMPLE_ZERO_UNPACK:-}" ]] || args+=(-e "TF_ERGO_SHARDED_SAMPLE_ZERO_UNPACK=${TF_ERGO_SHARDED_SAMPLE_ZERO_UNPACK}")
  [[ -z "${TF_ERGO_SHARDED_SAMPLE_DIST:-}" ]] || args+=(-e "TF_ERGO_SHARDED_SAMPLE_DIST=${TF_ERGO_SHARDED_SAMPLE_DIST}")
  [[ -z "${TF_ERGO_DIST_NUCLEUS:-}" ]] || args+=(-e "TF_ERGO_DIST_NUCLEUS=${TF_ERGO_DIST_NUCLEUS}")
  [[ -z "${TF_ERGO_DIST_NUC_FAST:-}" ]] || args+=(-e "TF_ERGO_DIST_NUC_FAST=${TF_ERGO_DIST_NUC_FAST}")
  [[ -z "${TF_ERGO_ATTN_C1_NCH64:-}" ]] || args+=(-e "TF_ERGO_ATTN_C1_NCH64=${TF_ERGO_ATTN_C1_NCH64}")
  [[ -z "${TF_ERGO_DEC_SHARED_AR_ROWS:-}" ]] || args+=(-e "TF_ERGO_DEC_SHARED_AR_ROWS=${TF_ERGO_DEC_SHARED_AR_ROWS}")
  [[ -z "${TF_TP_PLAN_LINK:-}" ]] || args+=(-e "TF_TP_PLAN_LINK=${TF_TP_PLAN_LINK}")
  [[ -z "${TF_TP_PLAN_SPIN_US:-}" ]] || args+=(-e "TF_TP_PLAN_SPIN_US=${TF_TP_PLAN_SPIN_US}")
  [[ -z "${TF_TP_ROCE_RING_AR:-}" ]] || args+=(-e "TF_TP_ROCE_RING_AR=${TF_TP_ROCE_RING_AR}")
  [[ -z "${TF_TP_ROCE_RELAY:-}" ]] || args+=(-e "TF_TP_ROCE_RELAY=${TF_TP_ROCE_RELAY}")
  [[ -z "${TF_TP_ROCE_RELAY_MAX_KB:-}" ]] || args+=(-e "TF_TP_ROCE_RELAY_MAX_KB=${TF_TP_ROCE_RELAY_MAX_KB}")
  [[ -z "${NCCL_IB_DISABLE:-}" ]] || args+=(-e "NCCL_IB_DISABLE=${NCCL_IB_DISABLE}")
  [[ -z "${TF_TP_ROCE_RS:-}" ]] || args+=(-e "TF_TP_ROCE_RS=${TF_TP_ROCE_RS}")
  [[ -z "${TF_TP_ROCE_RS_CAPPED:-}" ]] || args+=(-e "TF_TP_ROCE_RS_CAPPED=${TF_TP_ROCE_RS_CAPPED}")
  [[ -z "${TF_TP_ROCE_SINGLE_KB:-}" ]] || args+=(-e "TF_TP_ROCE_SINGLE_KB=${TF_TP_ROCE_SINGLE_KB}")
  [[ -z "${TF_TP_ROCE_SEL_CQ:-}" ]] || args+=(-e "TF_TP_ROCE_SEL_CQ=${TF_TP_ROCE_SEL_CQ}")
  [[ -z "${TF_TP_ROCE_FOLLOWER_SYS:-}" ]] || args+=(-e "TF_TP_ROCE_FOLLOWER_SYS=${TF_TP_ROCE_FOLLOWER_SYS}")
  [[ -z "${TF_ERGO_FUSE_MOE_ROCE:-}" ]] || args+=(-e "TF_ERGO_FUSE_MOE_ROCE=${TF_ERGO_FUSE_MOE_ROCE}")
  [[ -z "${TF_ERGO_FUSE_MOE_ROCE_MAX_ROWS:-}" ]] || args+=(-e "TF_ERGO_FUSE_MOE_ROCE_MAX_ROWS=${TF_ERGO_FUSE_MOE_ROCE_MAX_ROWS}")
  [[ -z "${TF_ERGO_LMHEAD_PACK_Q8:-}" ]] || args+=(-e "TF_ERGO_LMHEAD_PACK_Q8=${TF_ERGO_LMHEAD_PACK_Q8}")
  [[ -z "${TF_ERGO_CONF_LOG:-}" ]] || args+=(-e "TF_ERGO_CONF_LOG=${TF_ERGO_CONF_LOG}")
  [[ -z "${TF_ERGO_CONF_CAL:-}" ]] || args+=(-e "TF_ERGO_CONF_CAL=${TF_ERGO_CONF_CAL}")
  [[ -z "${TF_ERGO_CONF_CAL_GREEDY:-}" ]] || args+=(-e "TF_ERGO_CONF_CAL_GREEDY=${TF_ERGO_CONF_CAL_GREEDY}")
  [[ -z "${TF_ERGO_CAL_COHERENT:-}" ]] || args+=(-e "TF_ERGO_CAL_COHERENT=${TF_ERGO_CAL_COHERENT}")
  [[ -z "${TF_ERGO_ALLOC_SHARED_DRAFTS:-}" ]] || args+=(-e "TF_ERGO_ALLOC_SHARED_DRAFTS=${TF_ERGO_ALLOC_SHARED_DRAFTS}")
  [[ -z "${TF_ERGO_PLAIN_GUARD:-}" ]] || args+=(-e "TF_ERGO_PLAIN_GUARD=${TF_ERGO_PLAIN_GUARD}")
  [[ -z "${TF_ERGO_DSPARK_DIR:-}" ]] || args+=(-e "TF_ERGO_DSPARK_DIR=${TF_ERGO_DSPARK_DIR}")
  [[ -z "${TF_ERGO_DSPARK_CAUSAL:-}" ]] || args+=(-e "TF_ERGO_DSPARK_CAUSAL=${TF_ERGO_DSPARK_CAUSAL}")
  [[ -z "${TF_ERGO_DSPARK_CONF:-}" ]] || args+=(-e "TF_ERGO_DSPARK_CONF=${TF_ERGO_DSPARK_CONF}")
  [[ -z "${TF_ERGO_DSPARK_Q4:-}" ]] || args+=(-e "TF_ERGO_DSPARK_Q4=${TF_ERGO_DSPARK_Q4}")
  [[ -z "${TF_ERGO_MOE_TP4:-}" ]] || args+=(-e "TF_ERGO_MOE_TP4=${TF_ERGO_MOE_TP4}")
  [[ -z "${TF_ERGO_TP4_PREFILL_ROCE_RS:-}" ]] || args+=(-e "TF_ERGO_TP4_PREFILL_ROCE_RS=${TF_ERGO_TP4_PREFILL_ROCE_RS}")
  [[ -z "${TF_ERGO_TP4_PINGPONG:-}" ]] || args+=(-e "TF_ERGO_TP4_PINGPONG=${TF_ERGO_TP4_PINGPONG}")
  [[ -z "${TF_TP_ROCE_RS_2M:-}" ]] || args+=(-e "TF_TP_ROCE_RS_2M=${TF_TP_ROCE_RS_2M}")
  [[ -z "${TF_ERGO_TP4_FUSE_TAIL:-}" ]] || args+=(-e "TF_ERGO_TP4_FUSE_TAIL=${TF_ERGO_TP4_FUSE_TAIL}")
  [[ -z "${TF_ERGO_TP4_FUSE_MAX_ROWS:-}" ]] || args+=(-e "TF_ERGO_TP4_FUSE_MAX_ROWS=${TF_ERGO_TP4_FUSE_MAX_ROWS}")
  [[ -z "${TF_ERGO_DSPARK_FUSED_SILU:-}" ]] || args+=(-e "TF_ERGO_DSPARK_FUSED_SILU=${TF_ERGO_DSPARK_FUSED_SILU}")
  [[ -z "${TF_ERGO_K5_R1_OPT:-}" ]] || args+=(-e "TF_ERGO_K5_R1_OPT=${TF_ERGO_K5_R1_OPT}")
  [[ -z "${TF_ERGO_K5_HSK:-}" ]] || args+=(-e "TF_ERGO_K5_HSK=${TF_ERGO_K5_HSK}")
  [[ -z "${TF_ERGO_DEFER_SH_DN:-}" ]] || args+=(-e "TF_ERGO_DEFER_SH_DN=${TF_ERGO_DEFER_SH_DN}")
  [[ -z "${TF_ERGO_Q5_QHOIST:-}" ]] || args+=(-e "TF_ERGO_Q5_QHOIST=${TF_ERGO_Q5_QHOIST}")
  [[ -z "${TF_ERGO_DSPARK_WINDOW:-}" ]] || args+=(-e "TF_ERGO_DSPARK_WINDOW=${TF_ERGO_DSPARK_WINDOW}")
  [[ -z "${TF_ERGO_CAL_DIRECT:-}" ]] || args+=(-e "TF_ERGO_CAL_DIRECT=${TF_ERGO_CAL_DIRECT}")
  [[ -z "${TF_ERGO_UP_K6_SK_MAX:-}" ]] || args+=(-e "TF_ERGO_UP_K6_SK_MAX=${TF_ERGO_UP_K6_SK_MAX}")
  [[ -z "${TF_ERGO_TP4_PACK_SH_MAX_ROWS:-}" ]] || args+=(-e "TF_ERGO_TP4_PACK_SH_MAX_ROWS=${TF_ERGO_TP4_PACK_SH_MAX_ROWS}")
  [[ -z "${TF_ERGO_TP4_EXL3_OPT:-}" ]] || args+=(-e "TF_ERGO_TP4_EXL3_OPT=${TF_ERGO_TP4_EXL3_OPT}")
  [[ -z "${TF_ERGO_TP4_HSTRIPE:-}" ]] || args+=(-e "TF_ERGO_TP4_HSTRIPE=${TF_ERGO_TP4_HSTRIPE}")
  [[ -z "${TF_ERGO_TP4_PP_MIN_ROWS:-}" ]] || args+=(-e "TF_ERGO_TP4_PP_MIN_ROWS=${TF_ERGO_TP4_PP_MIN_ROWS}")
  [[ -z "${TF_ERGO_DSPARK_LMHEAD_Q4:-}" ]] || args+=(-e "TF_ERGO_DSPARK_LMHEAD_Q4=${TF_ERGO_DSPARK_LMHEAD_Q4}")
  [[ -z "${TF_ERGO_DSPARK_Q8_LAYERS:-}" ]] || args+=(-e "TF_ERGO_DSPARK_Q8_LAYERS=${TF_ERGO_DSPARK_Q8_LAYERS}")
  [[ -z "${TF_ERGO_DSPARK_TAP_SHIFT:-}" ]] || args+=(-e "TF_ERGO_DSPARK_TAP_SHIFT=${TF_ERGO_DSPARK_TAP_SHIFT}")
  [[ -z "${TF_ERGO_DSPARK_ADAPTIVE_K:-}" ]] || args+=(-e "TF_ERGO_DSPARK_ADAPTIVE_K=${TF_ERGO_DSPARK_ADAPTIVE_K}")
  [[ -z "${TF_ERGO_DSPARK_ADAPTIVE_K_SAMP:-}" ]] || args+=(-e "TF_ERGO_DSPARK_ADAPTIVE_K_SAMP=${TF_ERGO_DSPARK_ADAPTIVE_K_SAMP}")
  [[ -z "${TF_ERGO_DSPARK_AK_K3:-}" ]] || args+=(-e "TF_ERGO_DSPARK_AK_K3=${TF_ERGO_DSPARK_AK_K3}")
  [[ -z "${TF_ERGO_DSPARK_AK_S2_K3:-}" ]] || args+=(-e "TF_ERGO_DSPARK_AK_S2_K3=${TF_ERGO_DSPARK_AK_S2_K3}")
  [[ -z "${TF_ERGO_DSPARK_AK_K4:-}" ]] || args+=(-e "TF_ERGO_DSPARK_AK_K4=${TF_ERGO_DSPARK_AK_K4}")
  [[ -z "${TF_ERGO_DSPARK_AK_K6:-}" ]] || args+=(-e "TF_ERGO_DSPARK_AK_K6=${TF_ERGO_DSPARK_AK_K6}")
  [[ -z "${TF_ERGO_DSPARK_AK_C1:-}" ]] || args+=(-e "TF_ERGO_DSPARK_AK_C1=${TF_ERGO_DSPARK_AK_C1}")
  [[ -z "${TF_ERGO_DSPARK_AK_C1_K3:-}" ]] || args+=(-e "TF_ERGO_DSPARK_AK_C1_K3=${TF_ERGO_DSPARK_AK_C1_K3}")
  [[ -z "${TF_ERGO_DSPARK_AK_C1_K4:-}" ]] || args+=(-e "TF_ERGO_DSPARK_AK_C1_K4=${TF_ERGO_DSPARK_AK_C1_K4}")
  [[ -z "${TF_ERGO_DSPARK_AK_C1_K6:-}" ]] || args+=(-e "TF_ERGO_DSPARK_AK_C1_K6=${TF_ERGO_DSPARK_AK_C1_K6}")
  [[ -z "${TF_ERGO_DSPARK_AK_SNAP:-}" ]] || args+=(-e "TF_ERGO_DSPARK_AK_SNAP=${TF_ERGO_DSPARK_AK_SNAP}")
  [[ -z "${TF_ERGO_DSPARK_ASYNC:-}" ]] || args+=(-e "TF_ERGO_DSPARK_ASYNC=${TF_ERGO_DSPARK_ASYNC}")
  [[ -z "${TF_ERGO_DSPARK_FP8_KV:-}" ]] || args+=(-e "TF_ERGO_DSPARK_FP8_KV=${TF_ERGO_DSPARK_FP8_KV}")
  [[ -z "${TF_ERGO_DSPARK_S8_KV:-}" ]] || args+=(-e "TF_ERGO_DSPARK_S8_KV=${TF_ERGO_DSPARK_S8_KV}")
  [[ -z "${TF_ERGO_DSPARK_C128_M16:-}" ]] || args+=(-e "TF_ERGO_DSPARK_C128_M16=${TF_ERGO_DSPARK_C128_M16}")
  [[ -z "${TF_ERGO_DSPARK_CAL_POS:-}" ]] || args+=(-e "TF_ERGO_DSPARK_CAL_POS=${TF_ERGO_DSPARK_CAL_POS}")
  [[ -z "${TF_ERGO_SHARED_PER_S:-}" ]] || args+=(-e "TF_ERGO_SHARED_PER_S=${TF_ERGO_SHARED_PER_S}")
  [[ -z "${TF_ERGO_VERIFY_SLOPE_EMA:-}" ]] || args+=(-e "TF_ERGO_VERIFY_SLOPE_EMA=${TF_ERGO_VERIFY_SLOPE_EMA}")
  [[ -z "${TF_ERGO_R44_LOG:-}" ]] || args+=(-e "TF_ERGO_R44_LOG=${TF_ERGO_R44_LOG}")
  [[ -z "${TF_ERGO_DSPARK_COUPLED:-}" ]] || args+=(-e "TF_ERGO_DSPARK_COUPLED=${TF_ERGO_DSPARK_COUPLED}")
  [[ -z "${TF_ERGO_DSPARK_COUPLED_SCALE:-}" ]] || args+=(-e "TF_ERGO_DSPARK_COUPLED_SCALE=${TF_ERGO_DSPARK_COUPLED_SCALE}")
  [[ -z "${TF_ERGO_DSPARK_COUPLED_MARGIN:-}" ]] || args+=(-e "TF_ERGO_DSPARK_COUPLED_MARGIN=${TF_ERGO_DSPARK_COUPLED_MARGIN}")
  [[ -z "${TF_ERGO_DSPARK_REJ:-}" ]] || args+=(-e "TF_ERGO_DSPARK_REJ=${TF_ERGO_DSPARK_REJ}")
  [[ -z "${TF_ERGO_DSPARK_REJ_BETA:-}" ]] || args+=(-e "TF_ERGO_DSPARK_REJ_BETA=${TF_ERGO_DSPARK_REJ_BETA}")
  [[ -z "${TF_ERGO_DSPARK_REJ_CUT:-}" ]] || args+=(-e "TF_ERGO_DSPARK_REJ_CUT=${TF_ERGO_DSPARK_REJ_CUT}")
  [[ -z "${TF_ERGO_DSPARK_REJ_CONF:-}" ]] || args+=(-e "TF_ERGO_DSPARK_REJ_CONF=${TF_ERGO_DSPARK_REJ_CONF}")
  [[ -z "${TF_ERGO_C1_REACH:-}" ]] || args+=(-e "TF_ERGO_C1_REACH=${TF_ERGO_C1_REACH}")
  [[ -z "${TF_ERGO_C1_AB:-}" ]] || args+=(-e "TF_ERGO_C1_AB=${TF_ERGO_C1_AB}")
  [[ -z "${TF_ERGO_TREE:-}" ]] || args+=(-e "TF_ERGO_TREE=${TF_ERGO_TREE}")
  [[ -z "${TF_ERGO_TREE_ALPHA:-}" ]] || args+=(-e "TF_ERGO_TREE_ALPHA=${TF_ERGO_TREE_ALPHA}")
  [[ -z "${TF_ERGO_TREE_BETA:-}" ]] || args+=(-e "TF_ERGO_TREE_BETA=${TF_ERGO_TREE_BETA}")
  [[ -z "${TF_ERGO_TREE_BETA2:-}" ]] || args+=(-e "TF_ERGO_TREE_BETA2=${TF_ERGO_TREE_BETA2}")
  [[ -z "${TF_ERGO_TREE_CAP:-}" ]] || args+=(-e "TF_ERGO_TREE_CAP=${TF_ERGO_TREE_CAP}")
  [[ -z "${TF_ERGO_TREE_ALPHA_SH:-}" ]] || args+=(-e "TF_ERGO_TREE_ALPHA_SH=${TF_ERGO_TREE_ALPHA_SH}")
  [[ -z "${TF_ERGO_TREE_BETA_SH:-}" ]] || args+=(-e "TF_ERGO_TREE_BETA_SH=${TF_ERGO_TREE_BETA_SH}")
  [[ -z "${TF_ERGO_TREE_CAP_SH:-}" ]] || args+=(-e "TF_ERGO_TREE_CAP_SH=${TF_ERGO_TREE_CAP_SH}")
  [[ -z "${TF_ERGO_TREE_ALPHA_C4:-}" ]] || args+=(-e "TF_ERGO_TREE_ALPHA_C4=${TF_ERGO_TREE_ALPHA_C4}")
  [[ -z "${TF_ERGO_TREE_BETA_C4:-}" ]] || args+=(-e "TF_ERGO_TREE_BETA_C4=${TF_ERGO_TREE_BETA_C4}")
  [[ -z "${TF_ERGO_TREE_CAP_C4:-}" ]] || args+=(-e "TF_ERGO_TREE_CAP_C4=${TF_ERGO_TREE_CAP_C4}")
  [[ -z "${TF_ERGO_TREE_LONG_BOOST:-}" ]] || args+=(-e "TF_ERGO_TREE_LONG_BOOST=${TF_ERGO_TREE_LONG_BOOST}")
  [[ -z "${TF_ERGO_TREE_LONG_BOOST_SH:-}" ]] || args+=(-e "TF_ERGO_TREE_LONG_BOOST_SH=${TF_ERGO_TREE_LONG_BOOST_SH}")
  [[ -z "${TF_ERGO_TREE_Q_BLEND:-}" ]] || args+=(-e "TF_ERGO_TREE_Q_BLEND=${TF_ERGO_TREE_Q_BLEND}")
  [[ -z "${TF_ERGO_TREE_Q_GAMMA:-}" ]] || args+=(-e "TF_ERGO_TREE_Q_GAMMA=${TF_ERGO_TREE_Q_GAMMA}")
  [[ -z "${TF_ERGO_TREE_Q_GAMMA_SH:-}" ]] || args+=(-e "TF_ERGO_TREE_Q_GAMMA_SH=${TF_ERGO_TREE_Q_GAMMA_SH}")
  [[ -z "${TF_ERGO_TREE_Q_POW:-}" ]] || args+=(-e "TF_ERGO_TREE_Q_POW=${TF_ERGO_TREE_Q_POW}")
  [[ -z "${TF_ERGO_TREE_X2:-}" ]] || args+=(-e "TF_ERGO_TREE_X2=${TF_ERGO_TREE_X2}")
  [[ -z "${TF_ERGO_TREE_X2_Q:-}" ]] || args+=(-e "TF_ERGO_TREE_X2_Q=${TF_ERGO_TREE_X2_Q}")
  [[ -z "${TF_ERGO_TREE_X2_GAMMA:-}" ]] || args+=(-e "TF_ERGO_TREE_X2_GAMMA=${TF_ERGO_TREE_X2_GAMMA}")
  [[ -z "${TF_ERGO_TREE_Q_EMA:-}" ]] || args+=(-e "TF_ERGO_TREE_Q_EMA=${TF_ERGO_TREE_Q_EMA}")
  [[ -z "${TF_ERGO_TREE_Q_EMA_PRIOR:-}" ]] || args+=(-e "TF_ERGO_TREE_Q_EMA_PRIOR=${TF_ERGO_TREE_Q_EMA_PRIOR}")
  [[ -z "${TF_ERGO_TREE_CONF_CAL:-}" ]] || args+=(-e "TF_ERGO_TREE_CONF_CAL=${TF_ERGO_TREE_CONF_CAL}")
  [[ -z "${TF_ERGO_TREE_AX:-}" ]] || args+=(-e "TF_ERGO_TREE_AX=${TF_ERGO_TREE_AX}")
  [[ -z "${TF_ERGO_TREE_X1B:-}" ]] || args+=(-e "TF_ERGO_TREE_X1B=${TF_ERGO_TREE_X1B}")
  [[ -z "${TF_ERGO_TREE_X1BC:-}" ]] || args+=(-e "TF_ERGO_TREE_X1BC=${TF_ERGO_TREE_X1BC}")
  [[ -z "${TF_ERGO_TREE_AXB:-}" ]] || args+=(-e "TF_ERGO_TREE_AXB=${TF_ERGO_TREE_AXB}")
  [[ -z "${TF_ERGO_TREE_ABX:-}" ]] || args+=(-e "TF_ERGO_TREE_ABX=${TF_ERGO_TREE_ABX}")
  [[ -z "${TF_ERGO_TREE_X1B_SCALE:-}" ]] || args+=(-e "TF_ERGO_TREE_X1B_SCALE=${TF_ERGO_TREE_X1B_SCALE}")
  [[ -z "${TF_ERGO_TREE_X1B_SCALE_SH:-}" ]] || args+=(-e "TF_ERGO_TREE_X1B_SCALE_SH=${TF_ERGO_TREE_X1B_SCALE_SH}")
  [[ -z "${TF_ERGO_TREE_X1BC_SCALE:-}" ]] || args+=(-e "TF_ERGO_TREE_X1BC_SCALE=${TF_ERGO_TREE_X1BC_SCALE}")
  [[ -z "${TF_ERGO_TREE_AXB_SCALE:-}" ]] || args+=(-e "TF_ERGO_TREE_AXB_SCALE=${TF_ERGO_TREE_AXB_SCALE}")
  [[ -z "${TF_ERGO_TREE_TEMP_GAMMA:-}" ]] || args+=(-e "TF_ERGO_TREE_TEMP_GAMMA=${TF_ERGO_TREE_TEMP_GAMMA}")
  [[ -z "${TF_ERGO_TREE_TEMP_Q:-}" ]] || args+=(-e "TF_ERGO_TREE_TEMP_Q=${TF_ERGO_TREE_TEMP_Q}")
  [[ -z "${TF_ERGO_DSPARK_FC_Q8:-}" ]] || args+=(-e "TF_ERGO_DSPARK_FC_Q8=${TF_ERGO_DSPARK_FC_Q8}")
  [[ -z "${TF_ERGO_ROT_IN_PAR:-}" ]] || args+=(-e "TF_ERGO_ROT_IN_PAR=${TF_ERGO_ROT_IN_PAR}")
  [[ -z "${TF_ERGO_KV5_FP8_QK:-}" ]] || args+=(-e "TF_ERGO_KV5_FP8_QK=${TF_ERGO_KV5_FP8_QK}")
  [[ -z "${TF_ERGO_R24_LOG:-}" ]] || args+=(-e "TF_ERGO_R24_LOG=${TF_ERGO_R24_LOG}")
  [[ -z "${TF_ERGO_R25_LOG:-}" ]] || args+=(-e "TF_ERGO_R25_LOG=${TF_ERGO_R25_LOG}")
  [[ -z "${NCCL_MAX_CTAS:-}" ]] || args+=(-e "NCCL_MAX_CTAS=${NCCL_MAX_CTAS}")
  [[ -z "${NCCL_BUFFSIZE:-}" ]] || args+=(-e "NCCL_BUFFSIZE=${NCCL_BUFFSIZE}")
  [[ -z "${NCCL_ALGO:-}" ]] || args+=(-e "NCCL_ALGO=${NCCL_ALGO}")
  [[ -z "${NCCL_IB_MERGE_NICS:-}" ]] || args+=(-e "NCCL_IB_MERGE_NICS=${NCCL_IB_MERGE_NICS}")
  [[ -z "${NCCL_CROSS_NIC:-}" ]] || args+=(-e "NCCL_CROSS_NIC=${NCCL_CROSS_NIC}")
  [[ -z "${NCCL_IB_SUBNET_AWARE_ROUTING:-}" ]] || args+=(-e "NCCL_IB_SUBNET_AWARE_ROUTING=${NCCL_IB_SUBNET_AWARE_ROUTING}")
  [[ -z "${NCCL_IB_SUBNET_PREFIX_LEN:-}" ]] || args+=(-e "NCCL_IB_SUBNET_PREFIX_LEN=${NCCL_IB_SUBNET_PREFIX_LEN}")
  printf '%s\n' "${args[@]}"
}

# Launch rank 0 on spark1 (local bind mount of MODEL_DIR)
declare -a R0_ENV=()
while IFS= read -r line; do R0_ENV+=("$line"); done < <(common_env 0 "$GID_IDX")

declare -a SERVE_ARGS=(
  serve /model
  --host "$HOST"
  --port "$PORT"
  --name "$SERVED_NAME"
  --tp 4
  --rank 0
  --master "$MASTER_ADDR"
  --master-port "$NCCL_PORT"
  --rank-secret /run/rank.secret
  --context "$CONTEXT"
  --parallel "$PARALLEL"
  --kv-cache "$KV"
  --no-update-check
  --chat-template /templates/ergo.jinja
)
# shellcheck disable=SC2206
[[ -z "${SERVE_EXTRA_ARGS:-}" ]] || SERVE_ARGS+=($SERVE_EXTRA_ARGS)

if [[ "$DRY_RUN" == 1 ]]; then
  log "DRY_RUN=1: would launch rank 0 on spark1 and ranks 1..3 on spark2..spark4"
  printf '  rank0: docker run ... %s %s\n' "$IMAGE" "${SERVE_ARGS[*]}"
  exit 0
fi

mkdir -p "$HOME/.cache/tensorfold-ergo/nv"
log "Launching rank 0 on spark1..."
docker run -d --name "$CONTAINER_NAME" \
  --label "tf.recipe=ergo-spark" \
  --label "tf.rank=0" \
  --gpus all \
  --network host \
  --ipc host \
  --ulimit memlock=-1:-1 \
  --device /dev/infiniband:/dev/infiniband \
  ${CONTAINER_USER:+-u "$CONTAINER_USER"} \
  "${R0_ENV[@]}" \
  -v "${HOME}/.cache/tensorfold-ergo/nv:/cache/nv" \
  -v "${MODEL_DIR}:/model:ro" \
  ${DSPARK_DIR:+-v "${DSPARK_DIR}:/dspark:ro"} \
  -v "${REPO_ROOT}/templates:/templates:ro" \
  -v "${RANK_SECRET}:/run/rank.secret:ro" \
  ${SL_GRAPH[0]:+-e "NCCL_GRAPH_FILE=/nccl-graph.xml" -v "${SL_GRAPH[0]}.xml:/nccl-graph.xml:ro"} \
  "$IMAGE" "$TF_BIN" "${SERVE_ARGS[@]}" >/dev/null

# Launch ranks 1..3 on spark2..spark4 in parallel (mounting NFS Docker volume + persistent CUDA cache)
declare -a launch_pids=()
for i in $(worker_ids); do
  (
    host=$(whost "$i")
    whome=$(wssh_n "$i" 'mkdir -p "$HOME/.cache/tensorfold-ergo/nv" && printf "%s" "$HOME"')
    rsock="${SL_DEV[$i]:-$SOCKET_IFNAME}"
    rhca="${SL_HCAS[$i]:-$NCCL_IB_HCA}"
    rgraph="${SL_GRAPH[$i]:-}"
    rgid="${SL_GID[$i]:-${NCCL_IB_GID_INDEX:-$(wssh_n "$i" python3 -c '
import glob, os, sys
hca = sys.argv[1]
base = f"/sys/class/infiniband/{hca}/ports/1/gids"
tbase = f"/sys/class/infiniband/{hca}/ports/1/gid_attrs/types"
for p in sorted(glob.glob(os.path.join(base, "*")), key=lambda s: int(os.path.basename(s))):
    idx = os.path.basename(p)
    gid = open(p).read().strip()
    tp = os.path.join(tbase, idx)
    gtype = open(tp).read().strip() if os.path.exists(tp) else ""
    if "RoCE v2" in gtype and gid.startswith("0000:0000:0000:0000:0000:ffff:"):
        print(idx); sys.exit(0)
' "${rhca%%,*}" 2>/dev/null || echo "$GID_IDX")}}"
    log "Launching rank $i on $host (NFS volume $NFS_VOLUME_NAME, GID=$rgid)..."
    declare -a w_cmd=(
      docker run -d --name "$CONTAINER_NAME"
      --label "tf.recipe=ergo-spark"
      --label "tf.rank=$i"
      --gpus all
      --network host
      --ipc host
      --ulimit memlock=-1:-1
      --device /dev/infiniband:/dev/infiniband
    )
    [[ -z "${CONTAINER_USER:-}" ]] || w_cmd+=(-u "$CONTAINER_USER")
    while IFS= read -r line; do w_cmd+=("$line"); done < <(common_env "$i" "$rgid")
    w_cmd+=(
      -v "${whome}/.cache/tensorfold-ergo/nv:/cache/nv"
      -v "${NFS_VOLUME_NAME}:/model:ro"
    )
    [[ -z "${DSPARK_DIR:-}" ]] || w_cmd+=(-v "${DSPARK_VOLUME_NAME}:/dspark:ro")
    [[ -z "${rgraph:-}" ]] || w_cmd+=(-e "NCCL_GRAPH_FILE=/nccl-graph.xml" -v "${rgraph}.xml:/nccl-graph.xml:ro")
    w_cmd+=(
      -v "${WORKER_RANK_SECRET}:/run/rank.secret:ro"
      "$IMAGE" "$TF_BIN" serve /model
      --tp 4
      --rank "$i"
      --master "$MASTER_ADDR"
      --master-port "$NCCL_PORT"
      --rank-secret /run/rank.secret
      --context "$CONTEXT"
      --parallel "$PARALLEL"
      --kv-cache "$KV"
      --no-update-check
    )
    w_cmd_str=$(printf '%q ' "${w_cmd[@]}")
    wssh_n "$i" "${w_cmd_str}>/dev/null"
  ) &
  launch_pids+=($!)
done
for p in "${launch_pids[@]}"; do
  wait "$p" || fail "Failed to launch a worker rank"
done

log "Waiting for http://127.0.0.1:${PORT}/health (timeout ${READY_TIMEOUT}s)..."
deadline=$((SECONDS + READY_TIMEOUT))
while (( SECONDS < deadline )); do
  if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || true)" != true ]]; then
    docker logs --tail 50 "$CONTAINER_NAME" >&2 || true
    fail "Rank 0 exited during startup."
  fi
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    log "Ergo-1.1T TP=4 server is READY at http://${MASTER_ADDR}:${PORT}/v1"
    exit 0
  fi
  sleep 3
done
fail "Timed out after ${READY_TIMEOUT}s waiting for /health"
