#!/usr/bin/env bash
# 在已登记的专用运行副本使用。外层指定 wave、OUT 及已独占创建的 runlog。
set -euo pipefail
: "${OUT:?}" "${runlog:?}" "${wave:?}"
test "$runlog" = "$OUT/logs/g4g_$wave"
test "$(git rev-parse HEAD)" = "3c00cba9ac9916bb462387f94f2f2c2fa65d89d5"
test "$(git rev-parse refs/remotes/origin/codex/gin-transfer)" = "$(git rev-parse HEAD)"
test -z "$(git status --porcelain)"
test -s "$OUT/release/1.json"
test -s "$OUT/registration.json"
test ! -e "$OUT/seal.json"
lab-check --quiet

prepare_wave() {
  python -B - "$wave" "$runlog" <<'CHECK_GIN'
from pathlib import Path
import os
import subprocess
import sys

wave, folder = sys.argv[1:]
root, log = Path(os.environ["OUT"]), Path(folder)
if wave not in ("first", "last") or list(log.glob("*.status")):
    raise RuntimeError("无效或重复批次")
keys = [f"plus-snorm-s{i}-T8" for i in range(801, 806)]
keys += [f"plus-anorm-s{i}-T0" for i in range(801, 806)]
pids = subprocess.check_output(
    ["nvidia-smi", "-i", "1", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
    text=True).split()
initial = wave == "first"
if initial and pids or len(pids) > 6:
    raise RuntimeError("1 卡不空闲或不能同时补两项")
used = set()
for pid in pids:
    proc = Path("/proc") / pid
    if proc.stat().st_uid != os.getuid() or (proc / "cwd").resolve(strict=True) != Path.cwd():
        raise RuntimeError("存在其他任务")
    used.update(os.sched_getaffinity(int(pid)))
cores = set(range(60, 100) if initial else range(100, 110))
if (not cores.issubset(os.sched_getaffinity(0)) or cores & used
        or not all((Path("/sys/devices/system/cpu") / f"cpu{n}" / "node1").is_dir() for n in cores)):
    raise RuntimeError("物理核不符")
for key in (keys if initial else keys[8:]):
    if (root / "models" / key).exists() or (root / f"train-{key}.lock").exists() or any(
            list((root / d).glob(key + ".*")) for d in ("training", "probes", "begun", "replays")):
        raise RuntimeError("存在已启动项")
if not initial:
    first = root / "logs" / "g4g_first"
    completed = 0
    for i, key in enumerate(keys[:8]):
        status = first / f"job-{i}.status"
        lines = (first / f"job-{i}.log").read_text().splitlines()
        if any(x.startswith(("Traceback ", "Error:", "Killed")) for x in lines):
            raise RuntimeError("前一批有异常")
        if status.exists():
            if (status.read_text().strip() != "0" or lines.count("verified " + key) != 1
                    or not all((root / d / (key + ".json")).is_file() for d in ("training", "probes"))):
                raise RuntimeError("退出状态或核验记录不符")
            completed += 1
    if completed < 2 or len(pids) + completed != 8:
        raise RuntimeError("释放的进程数与现场不符")
CHECK_GIN
}

run_item() {
  local i="$1" key="$2" first_core="$3" code
  if lab-run 1 taskset -c "$first_core-$((first_core + 4))" \
      python -B -u scripts/gin_transfer_run.py train "$key" > "$runlog/job-$i.log" 2>&1; then
    code=0
    grep -Fxq "verified $key" "$runlog/job-$i.log" || code=90
  else
    code=$?
  fi
  echo "$code" > "$runlog/job-$i.status"
  return "$code"
}

prepare_wave
pids=()
if [ "$wave" = first ]; then
  for i in 0 1 2 3 4; do
    run_item "$i" "plus-snorm-s$((801 + i))-T8" "$((60 + 5*i))" &
    pids+=("$!")
  done
  for i in 5 6 7; do
    run_item "$i" "plus-anorm-s$((796 + i))-T0" "$((60 + 5*i))" &
    pids+=("$!")
  done
else
  for i in 8 9; do
    run_item "$i" "plus-anorm-s$((796 + i))-T0" "$((60 + 5*i))" &
    pids+=("$!")
  done
fi
failures=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then failures=$((failures+1)); fi
done
echo "done $wave failures=$failures"
test "$failures" -eq 0
