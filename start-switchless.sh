#!/usr/bin/env bash
# Serve Amazon-FMR/Ergo-1.1T-EXL3 on 4x DGX Sparks (TP=4) WITHOUT a network switch (./start.sh is the switch variant).
# Cable the Sparks as a ring in rank order: rank 0 - rank 1 - rank 2 - rank 3 - rank 0, each Spark's two CX7 ports
# to its two neighbours, one subnet per cable, and list WORKER, WORKER2, WORKER3 in scripts/local.sh in that order.
# scripts/switchless.sh discovers the ring, verifies rank order, generates per-rank NCCL graph files, and enables
# NCCL ring routing (TF_COMM_BACKEND=nccl, TF_TP_PLAN_LINK=nccl, TF_TP_ROCE_RELAY=0) (or falls back to LAN/TCP if no RDMA links are up).
#
# MASTER_ADDR must be an address of this Spark every worker reaches. If unset and tailscale is up, this script uses
# this Spark's Tailscale IPv4; otherwise scripts/switchless.sh auto-detects the LAN IP toward WORKER / default route.
#
# Usage: ./start-switchless.sh [restart] [--mcg]
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

for _arg in "$@"; do
  case "$_arg" in
    restart|--mcg) ;;
    help|-h|--help)
      echo "Usage: ./start-switchless.sh [restart] [--mcg]"
      exit 0
      ;;
    *)
      echo "Usage: ./start-switchless.sh [restart] [--mcg]" >&2
      exit 2
      ;;
  esac
done

export FABRIC_EXPECT=ring
if [[ -z "${MASTER_ADDR:-}" ]] && command -v tailscale >/dev/null 2>&1; then
  MASTER_ADDR=$(tailscale ip -4 2>/dev/null | head -1) || true
  [[ -z "$MASTER_ADDR" ]] || export MASTER_ADDR
fi

exec ./start.sh "$@"
