#!/usr/bin/env bash
# Switchless 4-Spark TP=4 helpers (sourced by start.sh when FABRIC_EXPECT=ring).
# Discovers direct-connect ConnectX-7 ring links across spark1..spark4, builds per-rank NCCL ring graph files,
# and configures NCCL ring routing (TF_COMM_BACKEND=nccl, TF_TP_PLAN_LINK=nccl, TF_TP_ROCE_RELAY=0), or falls back to LAN/TCP if no RDMA links are up.
[[ "${_ERGO_SWITCHLESS_LOADED:-0}" == 1 ]] && return 0
_ERGO_SWITCHLESS_LOADED=1

declare -a SL_DEV=() SL_HCAS=() SL_GID=() SL_GRAPH=()
declare -A SL_TOWARD=()
SL_RING_PREFIX=""
SL_MODE=""   # "ring" or "lan"

# Self-contained per-node inventory (run locally on spark1 and via ssh on spark2..spark4).
# Lists netdevs with RDMA devices in uverbs order (matching NCCL 2.30 device numbering).
_sl_node_inventory() {
  local n dev hca cidr want idx f u
  echo "default $(ip -o -4 route show default 2>/dev/null | sed -n 's/.* dev \([^ ]*\).*/\1/p' | head -1)"
  [[ -z "${1:-}" ]] || { ip -o -4 route get "$1" >/dev/null 2>&1 && echo "master ok" || echo "master none"; }
  for n in $(for n in /sys/class/net/*; do
               [[ -d "$n/device/infiniband" ]] || continue
               u=$(ls "$n/device/infiniband_verbs" 2>/dev/null | head -1 || true)
               u=${u#uverbs}
               [[ "$u" =~ ^[0-9]+$ ]] || u=9999
               echo "$u $n"
             done | sort -n | cut -d' ' -f2); do
    dev=${n##*/}
    [[ -d "$n/device/infiniband" && "$(cat "$n/operstate" 2>/dev/null)" == up ]] || continue
    hca=$(ls "$n/device/infiniband" 2>/dev/null | head -1 || true)
    [[ -n "$hca" ]] || continue
    for cidr in $(ip -o -4 addr show dev "$dev" 2>/dev/null | awk '{print $4}'); do
      # shellcheck disable=SC2046
      want=$(printf '0000:0000:0000:0000:0000:ffff:%02x%02x:%02x%02x' $(tr '.' ' ' <<<"${cidr%/*}"))
      idx=-
      for f in /sys/class/infiniband/"$hca"/ports/1/gids/*; do
        [[ "$(cat "$f" 2>/dev/null)" == "$want" ]] || continue
        if [[ "$(cat "/sys/class/infiniband/$hca/ports/1/gid_attrs/types/${f##*/}" 2>/dev/null)" == *v2* ]]; then
          idx=${f##*/}
          break
        fi
      done
      echo "$dev $hca $cidr $idx"
    done
  done
}

_sl_pair_links() {
  python3 -c '
import ipaddress, sys

nodes, default = {}, {}
for line in sys.stdin:
    f = line.split()
    if len(f) == 3 and f[1] == "default":
        default[int(f[0])] = f[2]
    elif len(f) == 5:
        nodes.setdefault(int(f[0]), []).append((f[1], f[2], ipaddress.ip_interface(f[3]), f[4]))

ranks = [int(x) for x in sys.argv[1:]]
common = set.intersection(*(set(e[2].network for e in nodes.get(r, [])) for r in ranks)) if ranks else set()
bootstrap_net = min(common, key=lambda n: (n.version, int(n.network_address), n.prefixlen), default=None)
linked = lambda e, others: any(e[2].network == o[2].network for o in others)
links = {r: set() for r in ranks}

for r in ranks:
    used = set()
    for s in ranks:
        if s == r:
            continue
        mine = [e for e in nodes.get(r, []) if linked(e, nodes.get(s, []))]
        if not mine:
            if r < s:
                print("missing", r, s)
            continue
        links[r].add(s)
        used.update(id(e) for e in mine)
        print("toward", r, s, ",".join(dict.fromkeys(e[1] for e in mine)))
    hcas, gids = [], set()
    for e in nodes.get(r, []):
        if id(e) in used and e[1] not in hcas:
            hcas.append(e[1])
            gids.add(e[3])
    bootstrap = default.get(r) or "-"
    if bootstrap_net is not None:
        bootstrap = min((e for e in nodes[r] if e[2].network == bootstrap_net), key=lambda e: e[2].ip)[0]
    print("rank", r, bootstrap, ",".join(hcas) or "-", gids.pop() if len(gids) == 1 else "-")

def splits(n):
    for r in ranks:
        for s in links[r]:
            mine = [e for e in nodes.get(r, []) if linked(e, nodes.get(s, []))]
            theirs = [o for o in nodes.get(s, []) if linked(o, mine)]
            nets = [ipaddress.ip_interface(f"{e[2].ip}/{n}").network for e in mine]
            if len(set(nets)) != len(nets) or any(sum(o[2].ip in net for o in theirs) != 1 for net in nets):
                return False
    return True

own = max((e[2].network.prefixlen for r in ranks for e in nodes.get(r, [])), default=32)
pre = next((n for n in range(own, 31) if splits(n)), None)
if pre is not None:
    print("prefix", pre)

if len(ranks) > 3 and all(len(links[r]) == 2 for r in ranks):
    order = [ranks[0], min(links[ranks[0]])]
    while len(order) <= len(ranks):
        nxt = (links[order[-1]] - {order[-2]}).pop()
        if nxt == order[0]:
            break
        order.append(nxt)
    if len(order) == len(ranks):
        print("ring", *order)
' "$@"
}

_sl_graph_xml() {
  local r=$1 prev=$2 k n d idx ch='' xml
  local -a all toward
  IFS=, read -r -a all <<<"${SL_HCAS[r]}"
  IFS=, read -r -a toward <<<"${SL_TOWARD["$r $prev"]:-}"
  (( ${#toward[@]} )) || fail "Rank $r has no RoCE device toward rank $prev."
  for (( k = 0; k < ${NCCL_CHANNELS:-4}; k++ )); do
    d=${toward[k % ${#toward[@]}]}
    idx=-1
    for (( n = 0; n < ${#all[@]}; n++ )); do
      [[ "${all[n]}" == "$d" ]] && idx=$n
    done
    ch+="    <channel><net dev=\"$idx\"/><gpu dev=\"0\" rank=\"$r\"/><net dev=\"$idx\"/></channel>"$'\n'
  done
  xml="<graphs version=\"1\">"$'\n'
  for k in "0 4" "1 3"; do
    xml+="  <graph id=\"${k% *}\" pattern=\"${k#* }\" crossnic=\"1\" nchannels=\"${NCCL_CHANNELS:-4}\" speedintra=\"12\" speedinter=\"12\" latencyinter=\"0\" typeintra=\"LOC\" typeinter=\"P2C\" samechannels=\"1\">"$'\n'"$ch  </graph>"$'\n'
  done
  for k in "4 6" "2 3" "3 5"; do
    xml+="  <graph id=\"${k% *}\" pattern=\"${k#* }\" crossnic=\"0\" nchannels=\"0\" speedintra=\"0\" speedinter=\"0\" latencyinter=\"0\" typeintra=\"LOC\" typeinter=\"LOC\" samechannels=\"0\"/>"$'\n'
  done
  printf '%s</graphs>\n' "$xml"
}

_sl_write_ring_graphs() {
  local r prev path
  for r in 0 $(worker_ids); do
    prev=$(( (r + TP - 1) % TP ))
    if (( r == 0 )); then
      path="$STATE_DIR/nccl-graph-rank0"
    else
      path=$(wssh_n "$r" 'mkdir -p "$HOME/.local/state/ergo-spark" && printf "%s" "$HOME/.local/state/ergo-spark/nccl-graph-rank'"$r"'"') \
        || fail "Could not reach $(whost "$r") to prepare NCCL graph path."
    fi
    SL_GRAPH[r]=$path
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
      log "DRY_RUN=1: rank $r NCCL graph would be written to ${path}.xml"
      continue
    fi
    if (( r == 0 )); then
      mkdir -p "$STATE_DIR"
      _sl_graph_xml "$r" "$prev" > "${path}.xml"
    else
      _sl_graph_xml "$r" "$prev" | wssh "$r" "cat > $(printf '%q' "${path}.xml")" \
        || fail "Failed to write ${path}.xml on $(whost "$r")."
      wssh_n "$r" test -s "${path}.xml" \
        || fail "Rank $r NCCL graph ${path}.xml is empty on $(whost "$r")."
    fi
  done
}

_sl_detect_lan_addr() {
  local worker_host worker_ip route_line def_line dev="" ip=""
  worker_host=$(whost 1)
  worker_ip=$(getent ahostsv4 "$worker_host" 2>/dev/null | awk 'NR==1{print $1}' || true)
  if [[ -n "$worker_ip" ]]; then
    route_line=$(ip -o route get "$worker_ip" 2>/dev/null || true)
    dev=$(awk '{for(i=1;i<=NF;i++) if($i=="dev") {print $(i+1); exit}}' <<< "$route_line")
    ip=$(awk '{for(i=1;i<=NF;i++) if($i=="src") {print $(i+1); exit}}' <<< "$route_line")
  fi
  if [[ -z "$dev" || "$dev" == "lo" || -z "$ip" ]]; then
    def_line=$(ip -o route show default 2>/dev/null | head -n1 || true)
    dev=$(awk '{for(i=1;i<=NF;i++) if($i=="dev") {print $(i+1); exit}}' <<< "$def_line")
    if [[ -n "$dev" ]]; then
      ip=$(ip -o -4 addr show dev "$dev" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -n1 || true)
    fi
  fi
  printf '%s %s\n' "$ip" "$dev"
}

setup_switchless() {
  # Auto-detect MASTER_ADDR if still at the switched default (10.80.0.1) or unset.
  if [[ -z "${MASTER_ADDR:-}" || "$MASTER_ADDR" == "10.80.0.1" ]]; then
    local lan_ip lan_dev
    read -r lan_ip lan_dev < <(_sl_detect_lan_addr)
    [[ -n "$lan_ip" ]] || fail "Could not auto-detect LAN IP for MASTER_ADDR. Export MASTER_ADDR=<spark1-lan-ip>."
    export MASTER_ADDR="$lan_ip"
    if [[ "$SOCKET_IFNAME" == "enp1s0f1np1" && -n "$lan_dev" ]]; then
      export SOCKET_IFNAME="$lan_dev"
    fi
  fi
  # Always align NFS_SERVER with MASTER_ADDR when NFS_SERVER is still at the switched default
  # (covers Tailscale or user-exported MASTER_ADDR as well as auto-detected LAN).
  if [[ "${NFS_SERVER:-}" == "10.80.0.1" && "$MASTER_ADDR" != "10.80.0.1" ]]; then
    export NFS_SERVER="$MASTER_ADDR"
  fi

  local -a inv=()
  local i r pairs kind a b c d missing='' ring='' has_roce=0
  inv[0]=$(_sl_node_inventory)
  for i in $(worker_ids); do
    inv[i]=$(wssh "$i" bash -s -- "$MASTER_ADDR" <<<"$(declare -f _sl_node_inventory); _sl_node_inventory \"\$1\"") \
      || fail "Could not inspect network interfaces on rank $i ($(whost "$i")) over ssh."
    [[ "${inv[i]}" != *'master none'* ]] \
      || fail "$(whost "$i") has no route to MASTER_ADDR $MASTER_ADDR. Export MASTER_ADDR to an address all 4 Sparks reach."
  done

  pairs=$(for r in 0 1 2 3; do sed "s/^/$r /" <<<"${inv[r]}"; done | _sl_pair_links 0 1 2 3) \
    || fail "Failed to analyze switchless links (python3 and ip required on all 4 Sparks)."

  while read -r kind a b c d; do
    case "$kind" in
      rank)
        SL_DEV[a]=$b
        SL_HCAS[a]=$c
        SL_GID[a]=$d
        [[ "$d" != - ]] || SL_GID[a]=''
        [[ "$c" == - ]] || has_roce=1
        ;;
      missing) missing+=" $a-$b" ;;
      toward) SL_TOWARD["$a $b"]=$c ;;
      prefix) SL_RING_PREFIX=$a ;;
      ring) ring="$a $b $c $d" ;;
    esac
  done <<<"$pairs"
  ring=$(xargs <<<"$ring")

  # If MASTER_ADDR is on a specific local interface (e.g. tailscale0 or enP7s7), bind rank 0's bootstrap socket there.
  local m_dev
  m_dev=$(ip -o -4 addr show 2>/dev/null | awk -v a="$MASTER_ADDR" '$4 ~ "^"a"/" {print $2; exit}')
  [[ -z "$m_dev" ]] || SL_DEV[0]=$m_dev

  if (( has_roce == 1 )); then
    [[ -n "$ring" ]] || fail "Switchless RoCE links found, but they do not form a 4-Spark ring (missing pairs:$missing). Check direct QSFP cabling and subnet IPs."
    if [[ "$ring" != "0 1 2 3" ]]; then
      local -a ro=($ring)
      local -a names=("spark1" "$(whost 1)" "$(whost 2)" "$(whost 3)")
      fail "Ring order is ${names[${ro[0]}]} -> ${names[${ro[1]}]} -> ${names[${ro[2]}]} -> ${names[${ro[3]}]}, not rank 0..3. Set WORKER=${names[${ro[1]}]} WORKER2=${names[${ro[2]}]} WORKER3=${names[${ro[3]}]} in scripts/local.sh."
    fi
    SL_MODE="ring"
    _sl_write_ring_graphs

    export TF_COMM_BACKEND="${TF_COMM_BACKEND:-nccl}"
    export TF_TP_ROCE_RELAY="${TF_TP_ROCE_RELAY:-0}"
    export TF_TP_ROCE_FALLBACK="${TF_TP_ROCE_FALLBACK:-nccl}"
    export TF_TP_PLAN_LINK="${TF_TP_PLAN_LINK:-nccl}"
    export NCCL_ALGO="${NCCL_ALGO:-Ring}"
    export NCCL_IB_MERGE_NICS="${NCCL_IB_MERGE_NICS:-0}"
    export NCCL_CROSS_NIC="${NCCL_CROSS_NIC:-1}"
    export NCCL_IB_SUBNET_AWARE_ROUTING="${NCCL_IB_SUBNET_AWARE_ROUTING:-1}"
    [[ -z "$SL_RING_PREFIX" ]] || export NCCL_IB_SUBNET_PREFIX_LEN="${NCCL_IB_SUBNET_PREFIX_LEN:-$SL_RING_PREFIX}"

    log "Switchless QSFP ring detected: MASTER_ADDR=$MASTER_ADDR, prefix=${SL_RING_PREFIX:-auto}, TF_COMM_BACKEND=$TF_COMM_BACKEND, TF_TP_ROCE_RELAY=$TF_TP_ROCE_RELAY"
    for r in 0 1 2 3; do
      log "  rank $r: HCAs=${SL_HCAS[r]} bootstrap=${SL_DEV[r]} gid=${SL_GID[r]:-auto} graph=${SL_GRAPH[r]}.xml"
    done
  else
    SL_MODE="lan"
    export TF_COMM_BACKEND="nccl"
    export TF_TP_PLAN_LINK="nccl"
    export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
    log "Switchless LAN/TCP mode (no active RoCE links): MASTER_ADDR=$MASTER_ADDR, SOCKET_IFNAME=${SL_DEV[0]:-$SOCKET_IFNAME}, TF_COMM_BACKEND=$TF_COMM_BACKEND"
  fi
}
