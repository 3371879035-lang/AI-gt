#!/bin/bash
cd /root/autodl-tmp/kit || exit 1
PY=/root/miniconda3/bin/python
echo "=== smoke test (foreground) ==="
$PY dream_nas.py --scope iron --iters 1 --batch 2 --device cuda --epochs 30 --smoke --data data --out out_smoke 2>&1 | tail -n 4
echo "=== launch searches ==="
launch () {
  setsid nohup $PY dream_nas.py --scope $1 --iters 100000 --batch 12 --device cuda --hrs 18 \
      --search_folds dev0,dev1 --out $3 --seed $2 --epochs 300 > $3.log 2>&1 < /dev/null &
  echo "launched $1 seed=$2 pid=$! out=$3"
}
launch iron 101 out_ironA
launch iron 202 out_ironB
launch iron 303 out_ironC
launch time 404 out_timeA
launch both 505 out_bothA
sleep 40
echo "=== running ==="; pgrep -fa dream_nas | head -8
echo "=== logs ==="; for f in out_smoke out_ironA out_timeA out_bothA; do echo "--- $f"; tail -n 2 $f.log 2>/dev/null; done