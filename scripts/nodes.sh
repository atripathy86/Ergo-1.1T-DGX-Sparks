#!/usr/bin/env bash
# Cluster SSH, Docker, and NFS helpers for TP=4 (spark1 rank 0 + spark2..spark4 ranks 1..3).
[[ "${_ERGO_NODES_LOADED:-0}" == 1 ]] && return 0
_ERGO_NODES_LOADED=1

log()  { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
warn() { printf '[%s] WARN %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; }
fail() { printf '[%s] ERROR %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; exit 1; }

worker_ids() { echo "1 2 3"; }

wtarget() {
  case "$1" in
    1) echo "$WORKER" ;;
    2) echo "$WORKER2" ;;
    3) echo "$WORKER3" ;;
    *) fail "Invalid worker index: $1" ;;
  esac
}

whost() {
  local t; t=$(wtarget "$1")
  echo "${t#*@}"
}

wssh() {
  local idx="$1"; shift
  # shellcheck disable=SC2086
  ssh $SSH_OPTS "$(wtarget "$idx")" "$@"
}

wssh_n() {
  local idx="$1"; shift
  # shellcheck disable=SC2086
  ssh -n $SSH_OPTS "$(wtarget "$idx")" "$@"
}

compute_patches_hash() {
  {
    printf 'repo=%s\nref=%s\nzig=%s\nsm=%s\ncpu=%s\ncodebook=%s\n' "$TF_REPO" "$TF_REF" "$ZIG_VERSION" "$SM" "$ZIG_CPU" "$ERGO_CODEBOOK"
    sha256sum "$REPO_ROOT/docker/Dockerfile"
    shopt -s nullglob
    local ps=("$REPO_ROOT"/patches/engine/*.patch)
    for p in "${ps[@]}"; do
      printf 'engine/%s ' "${p##*/}"
      sha256sum "$p" | awk '{print $1}'
    done
    if [[ "${ERGO_MCG:-0}" != 1 ]]; then
      local pm=("$REPO_ROOT"/patches/engine-mul1/*.patch)
      for p in "${pm[@]}"; do
        printf 'engine-mul1/%s ' "${p##*/}"
        sha256sum "$p" | awk '{print $1}'
      done
    fi
  } | sha256sum | awk '{print substr($1, 1, 12)}'
}

resolve_image() {
  PATCHES_HASH=$(compute_patches_hash)
  if [[ -z "${IMAGE:-}" ]]; then
    IMAGE="${IMAGE_REPO}:${PATCHES_HASH}"
  fi
  export PATCHES_HASH IMAGE
}

detect_gid_index() {
  local hca="${1%%,*}"
  local idx
  idx=$(python3 -c '
import glob, os, sys
hca = sys.argv[1]
base = f"/sys/class/infiniband/{hca}/ports/1/gids"
tbase = f"/sys/class/infiniband/{hca}/ports/1/gid_attrs/types"
if not os.path.isdir(base):
    sys.exit(0)
for p in sorted(glob.glob(os.path.join(base, "*")), key=lambda s: int(os.path.basename(s))):
    i = os.path.basename(p)
    gid = open(p).read().strip()
    tp = os.path.join(tbase, i)
    gtype = open(tp).read().strip() if os.path.exists(tp) else ""
    if "RoCE v2" in gtype and gid.startswith("0000:0000:0000:0000:0000:ffff:"):
        print(i)
        sys.exit(0)
' "$hca" 2>/dev/null || true)
  echo "${idx:-3}"
}
