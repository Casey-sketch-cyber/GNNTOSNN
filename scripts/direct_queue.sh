#!/usr/bin/env bash
# 每个组合一个工作进程，计时期间每卡只跑一个。
set -eu
mode=$1
card=$2
shift 2
: "${GNN2SNN_DATA:?}" "${OUT:?}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD/src"
lab-check --quiet
test -z "$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)"
test "$#" -le 8
pids=()
for i in "$@"; do
    args=(python scripts/direct.py "$i" --data "$GNN2SNN_DATA" --output "$OUT")
    if [[ $mode == speed ]]; then
        lab-run "$card" "${args[@]}" --speed > "$OUT/speed-$i.log" 2>&1
    elif [[ $mode == tune ]]; then
        lab-run "$card" "${args[@]}" >> "$OUT/tune-$i.log" 2>&1 &
        pids+=("$!")
    else
        exit 2
    fi
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
exit "$status"
