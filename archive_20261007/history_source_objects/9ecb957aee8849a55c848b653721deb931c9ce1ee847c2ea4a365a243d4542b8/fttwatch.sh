#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
: > fttwatch.log
tail -n +1 -F nf_ftt_fix.log 2>/dev/null | while IFS= read -r l; do echo "$(date +%H:%M:%S) | $l" >> fttwatch.log; done &
T=$!
while pgrep -f "newfuncs.py ftt$" >/dev/null; do sleep 10; done
sleep 2
echo "[$(date +%H:%M:%S)] === FT full-budget DONE ===" >> fttwatch.log
grep -E "fold[0-9]|SUMMARY" nf_ftt_fix.log >> fttwatch.log 2>/dev/null
POS=$($PY - <<'PYEOF'
import re
t=open('/root/autodl-tmp/kit/nf_ftt_fix.log').read()
m=re.search(r"SUMMARY ftt (\{.*\})",t)
if not m: print("NOLOG"); raise SystemExit
d=eval(m.group(1))
ok=any(v[1]>0 for v in d.values())
print(("POSITIVE " if ok else "NEGATIVE ")+repr(d))
PYEOF
)
echo "[$(date +%H:%M:%S)] verdict: $POS" >> fttwatch.log
case "$POS" in
  POSITIVE*) echo "[$(date +%H:%M:%S)] -> auto start ftt_save.py" >> fttwatch.log
             OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 nohup $PY -u ftt_save.py fttsv > nf_ftt_save.log 2>&1 &
             ;;
esac
kill $T 2>/dev/null
