#!/usr/bin/env bash
# Recipe self-checks: bash syntax, config defaults, patch numbering, template presence.
set -euo pipefail
REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)

for s in "$REPO_ROOT/start.sh" "$REPO_ROOT/start-switchless.sh" "$REPO_ROOT/stop.sh" "$REPO_ROOT"/scripts/*.sh; do
  bash -n "$s"
done

# Verify config loads cleanly: default mul1 + opt-in mcg
bash -c "source '$REPO_ROOT/scripts/config.sh'; test \"\$TP\" = 4; test \"\$KV\" = fp8; test \"\$TF_ERGO_KV5\" = 1; test \"\$PARALLEL\" = 4; test \"\$PREFILL_SHARE\" = 0.68; test \"\$ERGO_MCG\" = 0; test \"\$ERGO_CODEBOOK\" = mul1; test \"\$MODEL_DIR\" = \"\$HOME/models/hf/Ergo-1.1T-EXL3-2.5bpw-mul1\"; test \"\$DSPARK_DIR\" = \"\$HOME/models/hf/Ergo-dspark\"; test \"\$DSPARK_HF_REPO\" = Amazon-FMR/Ergo-dspark; test \"\$CONTEXT\" = 524288"
bash -c "ERGO_MCG=1 source '$REPO_ROOT/scripts/config.sh'; test \"\$ERGO_MCG\" = 1; test \"\$ERGO_CODEBOOK\" = mcg; test \"\$TF_ERGO_KV5\" = 0; test \"\$MODEL_DIR\" = \"\$HOME/models/hf/Ergo-1.1T-EXL3-2.5bpw\""

# Verify memavail.sh runs standalone
"$REPO_ROOT/scripts/memavail.sh" >/dev/null

# Verify mul1 and mcg produce distinct image hashes
h_mul1=$(bash -c "source '$REPO_ROOT/scripts/config.sh'; source '$REPO_ROOT/scripts/nodes.sh'; compute_patches_hash")
h_mcg=$(bash -c "ERGO_MCG=1 source '$REPO_ROOT/scripts/config.sh'; source '$REPO_ROOT/scripts/nodes.sh'; compute_patches_hash")
test "$h_mul1" != "$h_mcg" || { echo "Expected distinct hashes for mul1 vs mcg" >&2; exit 1; }

# Verify patches are monotonically numbered and non-empty in both patches/engine and patches/engine-mul1
check_patch_dir() {
  local dir="$1"
  shopt -s nullglob
  local ps=("$dir"/*.patch)
  test "${#ps[@]}" -gt 0 || { echo "No patches found in $dir" >&2; exit 1; }
  local prev=""
  for p in "${ps[@]}"; do
    local base="${p##*/}"
    local num="${base%%-*}"
    [[ "$num" =~ ^[0-9]{4}$ ]] || { echo "Bad patch prefix: $base" >&2; exit 1; }
    [[ -z "$prev" || "$num" > "$prev" ]] || { echo "Out-of-order patch: $base after $prev" >&2; exit 1; }
    prev="$num"
  done
  echo "${#ps[@]}"
}

n_base=$(check_patch_dir "$REPO_ROOT/patches/engine")
n_mul1=$(check_patch_dir "$REPO_ROOT/patches/engine-mul1")

test -s "$REPO_ROOT/templates/ergo.jinja"
echo "All Ergo TP4 recipe checks passed (${n_base} base engine patches + ${n_mul1} mul1 patches; mul1=${h_mul1}, mcg=${h_mcg})."
