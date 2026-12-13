#!/usr/bin/env bash
# The start.sh banner: ERGO in block letters, the TP layout, MIA AI LAB under it. Sourced by start.sh (sets M, D, R).
banner() {
  local m=${M:-} d=${D:-} r=${R:-}
  printf '%s' "$m"
  cat <<'ART'
  ███████╗██████╗  ██████╗  ██████╗
  ██╔════╝██╔══██╗██╔════╝ ██╔═══██╗
  █████╗  ██████╔╝██║  ███╗██║   ██║
  ██╔══╝  ██╔══██╗██║   ██║██║   ██║
  ███████╗██║  ██║╚██████╔╝╚██████╔╝
  ╚══════╝╚═╝  ╚═╝ ╚═════╝  ╚═════╝
ART
  printf '%s  Ergo-1.1T (%s) · TensorFold · TP=4 (4× GB10: spark1..spark4) + NFS%s\n' "$d" "${ERGO_CODEBOOK:-mul1}" "$r"
  printf '%s  M I A   A I   L A B%s\n' "$m" "$r"
}
