#!/usr/bin/env bash
# Prepare the 4-Spark TP=4 Ergo deployment:
#   1. Verify (or auto-download) Ergo-1.1T-EXL3 weights on spark1 (mul1 default; pass --mcg or ERGO_MCG=1 for mcg)
#   2. Verify NFS export on spark1 + NFS Docker volumes on spark2..spark4
#   3. Build TensorFold Docker image with patches/engine/*.patch (+ patches/engine-mul1/*.patch unless ERGO_MCG=1)
#   4. Stream image to spark2..spark4 when missing
set -euo pipefail
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  for _arg in "$@"; do
    case "$_arg" in
      --mcg) export ERGO_MCG=1 ;;
      *) echo "Usage: $0 [--mcg]" >&2; exit 2 ;;
    esac
  done
fi
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
# shellcheck source=scripts/config.sh
source "$SCRIPT_DIR/config.sh"
# shellcheck source=scripts/nodes.sh
source "$SCRIPT_DIR/nodes.sh"

CHECK_PY='
import json, os, sys
d = sys.argv[1]
want_cb = sys.argv[2]
for req in ("config.json", "tokenizer.json", "model.safetensors.index.json"):
    p = os.path.join(d, req)
    if not os.path.isfile(p):
        sys.exit(f"missing {req}")
cfg = json.load(open(os.path.join(d, "config.json")))
mt = cfg.get("model_type")
if mt != "ergo":
    sys.exit(f"unexpected model_type={mt}")
qc = cfg.get("quantization_config") or {}
cb = qc.get("codebook", "mcg")
if cb != want_cb:
    if cb == "mcg":
        sys.exit("checkpoint uses codebook=mcg; pass --mcg or set ERGO_MCG=1 to opt in")
    sys.exit(f"checkpoint uses codebook={cb}, expected {want_cb}")
idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
shards = sorted(set(idx["weight_map"].values()))
missing = [s for s in shards if not os.path.isfile(os.path.join(d, s))]
if missing:
    sys.exit(f"missing {len(missing)} shard(s), e.g. {missing[0]}")
print(f"ok ({len(shards)} shards, model_type=ergo, codebook={cb})")
'

CHECK_DSPARK_PY='
import os, sys
d = sys.argv[1]
if not os.path.isfile(os.path.join(d, "config.json")):
    sys.exit("missing config.json")
if not (os.path.isfile(os.path.join(d, "model.safetensors")) or os.path.isfile(os.path.join(d, "model.safetensors.index.json"))):
    sys.exit("missing model.safetensors")
print("ok")
'

hf_download() {
  local repo="$1" dest="$2"
  mkdir -p "$dest"
  if command -v hf >/dev/null 2>&1; then
    hf download "$repo" --local-dir "$dest"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$repo" --local-dir "$dest"
  else
    fail "Neither hf nor huggingface-cli found for AUTO_DOWNLOAD=1"
  fi
  chmod -R a+rX "$dest" 2>/dev/null || true
}

prepare_weights() {
  local info
  if ! info=$(python3 -I -c "$CHECK_PY" "$MODEL_DIR" "$ERGO_CODEBOOK" 2>&1); then
    if [[ "${AUTO_DOWNLOAD:-0}" == 1 && -n "${HF_REPO:-}" ]]; then
      log "Checkpoint missing or incomplete at $MODEL_DIR ($info); downloading $HF_REPO..."
      hf_download "$HF_REPO" "$MODEL_DIR"
      info=$(python3 -I -c "$CHECK_PY" "$MODEL_DIR" "$ERGO_CODEBOOK" 2>&1) || fail "Checkpoint at $MODEL_DIR still not ready: $info"
    else
      fail "Checkpoint at $MODEL_DIR is not ready: $info"
    fi
  fi
  log "Weights verified on spark1: $MODEL_DIR ($info)"

  if [[ -n "${DSPARK_DIR:-}" ]]; then
    local dinfo
    if ! dinfo=$(python3 -I -c "$CHECK_DSPARK_PY" "$DSPARK_DIR" 2>&1); then
      if [[ "${AUTO_DOWNLOAD:-0}" == 1 && -n "${DSPARK_HF_REPO:-}" ]]; then
        log "Ergo-dspark missing or incomplete at $DSPARK_DIR ($dinfo); downloading $DSPARK_HF_REPO..."
        hf_download "$DSPARK_HF_REPO" "$DSPARK_DIR"
        dinfo=$(python3 -I -c "$CHECK_DSPARK_PY" "$DSPARK_DIR" 2>&1) || fail "Ergo-dspark at $DSPARK_DIR still not ready: $dinfo"
      else
        fail "Ergo-dspark at $DSPARK_DIR is not ready: $dinfo"
      fi
    fi
    log "Drafter verified on spark1: $DSPARK_DIR ($dinfo)"
  fi
}

nfs_is_exported() {
  local path="$1"
  if [[ -r /var/lib/nfs/etab ]] && grep -Fq "$path" /var/lib/nfs/etab 2>/dev/null; then
    return 0
  fi
  sudo -n exportfs -v 2>/dev/null | grep -Fq "$path"
}

ensure_nfs_volume() {
  local vol="$1" path="$2"
  if ! nfs_is_exported "$path"; then
    fail "NFS export for $path not found on spark1. Export it in /etc/exports to your ConnectX-7 subnet (e.g. '$path 10.80.0.0/24(ro,sync,no_subtree_check)') and run: sudo exportfs -ra"
  fi
  log "NFS export verified on spark1: $path"
  for i in $(worker_ids); do
    local host; host=$(whost "$i")
    if ! wssh_n "$i" docker volume inspect "$vol" >/dev/null 2>&1; then
      log "Creating NFS Docker volume $vol on $host -> ${NFS_SERVER}:${path}"
      wssh_n "$i" docker volume create --driver local \
        --opt type=nfs \
        --opt "o=addr=${NFS_SERVER},${NFS_MOUNT_OPTS}" \
        --opt "device=:${path}" \
        "$vol" >/dev/null
    fi
  done
  log "NFS Docker volume $vol ready on spark2..spark4"
}

prepare_nfs() {
  ensure_nfs_volume "$NFS_VOLUME_NAME" "$NFS_MODEL_PATH"
  if [[ -n "${DSPARK_DIR:-}" ]]; then
    ensure_nfs_volume "$DSPARK_VOLUME_NAME" "$NFS_DSPARK_PATH"
  fi
}

prepare_image() {
  resolve_image
  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    log "Building $IMAGE (TF_REF=${TF_REF:0:12}, CODEBOOK=${ERGO_CODEBOOK}, PATCHES_HASH=${PATCHES_HASH}, SM=${SM})..."
    # shellcheck disable=SC2086
    docker build -f "$REPO_ROOT/docker/Dockerfile" \
      --build-arg "TF_REPO=$TF_REPO" \
      --build-arg "TF_REF=$TF_REF" \
      --build-arg "ZIG_VERSION=$ZIG_VERSION" \
      --build-arg "ZIG_SHA256=$ZIG_SHA256" \
      --build-arg "SM=$SM" \
      --build-arg "ZIG_CPU=$ZIG_CPU" \
      --build-arg "ERGO_MCG=$ERGO_MCG" \
      --build-arg "PATCHES_HASH=$PATCHES_HASH" \
      $DOCKER_BUILD_FLAGS \
      -t "$IMAGE" "$REPO_ROOT"
  else
    log "Image present locally: $IMAGE"
  fi

  local local_id; local_id=$(docker image inspect -f '{{.Id}}' "$IMAGE")
  local -a ship_pids=() ship_hosts=()
  for i in $(worker_ids); do
    local host; host=$(whost "$i")
    local remote_id; remote_id=$(wssh_n "$i" docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null || true)
    if [[ "$remote_id" != "$local_id" ]]; then
      log "Streaming $IMAGE to $host (parallel, uncompressed)..."
      (
        set -o pipefail
        # shellcheck disable=SC2086
        docker save "$IMAGE" | ssh $SSH_OPTS -o Compression=no -- "$(wtarget "$i")" docker load >/dev/null
      ) &
      ship_pids+=($!)
      ship_hosts+=("$host")
    else
      log "Image already synced on $host: $IMAGE"
    fi
  done
  for idx in "${!ship_pids[@]}"; do
    wait "${ship_pids[$idx]}" || fail "Failed to stream $IMAGE to ${ship_hosts[$idx]}"
    log "Loaded $IMAGE on ${ship_hosts[$idx]}"
  done
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  prepare_weights
  prepare_image
  prepare_nfs
  log "Preparation complete."
fi
