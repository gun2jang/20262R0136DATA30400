#!/usr/bin/env bash
# Phase 15 exploratory test inference launcher (no training). Usage (inside tmux): bash phase15/launch_explore.sh
# Same preflight, env and external watchdog as launch15.sh; output dir phase15_lab/full/explore_test_v1.
set -uo pipefail
G=${1:?gpu 5|6|7}; case "$G" in 5|6|7) ;; *) echo bad gpu; exit 1;; esac; MODE=explore_gpu$G
BDA=<BDA>; cd "$BDA"
OUT=$BDA/phase15_lab/full/explore_test_v1_gpu$G
LOGDIR=$BDA/logs; mkdir -p "$LOGDIR" "$OUT"
TS=$(date +%Y%m%d_%H%M%S); LOG=$LOGDIR/phase15_${MODE}_$TS.log
exec > >(tee -a "$LOG") 2>&1
echo "[launch $(date '+%F %T')] mode=$MODE log=$LOG"
fail(){ echo "[launch] PREFLIGHT FAIL: $*"; exit 1; }
for f in "$BDA/phase15/explore_test.py" "$BDA/phase15/phase15_source.py" "$BDA/Phase14_inputs.zip" "$BDA/project_release.zip" \
         "$BDA/phase15_lab/full/final_night_v1/checkpoints/O1_final.pt" "$BDA/phase15_lab/full/final_night_v1/checkpoints/O3_final.pt"; do [ -f "$f" ] || fail "missing $f"; done
read -r IDX UUID NAME MEMU TEMP <<<"$(nvidia-smi -i $G --query-gpu=index,uuid,name,memory.used,temperature.gpu --format=csv,noheader,nounits | tr -d ' ' | tr ',' ' ')"
[ "$IDX" = "$G" ] || fail "nvidia-smi -i $G returned index $IDX"
[[ "$NAME" == *4090* ]] || fail "GPU $G is $NAME"
APPS=$(nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader,nounits | tr -d ' ')
[ -z "$APPS" ] || fail "GPU $G busy: pids $APPS"
[ "$MEMU" -le 1024 ] || fail "GPU $G memory used ${MEMU} MiB"
[ "$TEMP" -lt 80 ] || fail "GPU $G temp ${TEMP}C"
RAM=$(awk '/MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo); [ "$RAM" -ge 50 ] || fail "MemAvailable ${RAM} GiB < 50"
DISK=$(df -BG --output=avail "$BDA" | tail -1 | tr -dc 0-9); NEED=50
[ "$DISK" -ge $NEED ] || fail "disk free ${DISK} GiB < ${NEED} (45 floor + small score caches)"
echo "[launch] preflight OK: GPU$G $UUID mem=${MEMU}MiB temp=${TEMP}C RAM_avail=${RAM}GiB disk_free=${DISK}GiB"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$UUID
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HOME=$BDA/phase14_hf HF_HUB_OFFLINE=1 XDG_CACHE_HOME=$BDA/.cache MPLCONFIGDIR=$BDA/.cache/mpl TRITON_CACHE_DIR=$BDA/.cache/triton
EXPLORE_ROLE=shard EXPLORE_GPU=$G "$BDA/.venv/bin/python" -I "$BDA/phase15/explore_test.py" &
RPID=$!; echo "$RPID" > "$LOGDIR/phase15_${MODE}.pid"
PHASE15_WATCHDOG_GPU=$G python3 -I "$BDA/phase15/watchdog15.py" "$RPID" "$LOGDIR" "$BDA" "$OUT" "$MODE" &
WPID=$!
wait "$RPID"; RC=$?; wait "$WPID"
echo "[launch $(date '+%F %T')] runner exit code $RC"
exit $RC
