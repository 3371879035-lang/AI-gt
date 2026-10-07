#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
# ---------- 1) 生成带预测保存的 FT 复跑版 (ftt_save.py) ----------
$PY - <<'PYEOF'
src=open('newfuncs.py').read()
assert "WHICH=='ftt'" in src
src=src.replace("WHICH=='ftt'","WHICH in ('ftt','fttsv')")
old="            P=np.mean([pred_ftt(*fit_ftt(X[tr],Y[tr],seed=sd,epochs=300),X[va]) for sd in (11,22)],0)"
assert old in src, "old line not found"
new=old+"\n            np.save('fttsv_%s_f%d.npy'%(tname,f),P)"
src=src.replace(old,new)
open('ftt_save.py','w').write(src)
print("ftt_save.py written, lines:",len(src.splitlines()))
PYEOF
$PY -c "import ast;ast.parse(open('/root/autodl-tmp/kit/ftt_save.py').read());print('syntax OK')"
grep -n "fttsv" ftt_save.py | head
echo
# ---------- 2) dream_nas device 支持 ----------
grep -n "device" dream_nas.py | head -6
echo
# ---------- 3) 监控 + 自动判定 ----------
cat > fttwatch.sh <<'W'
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
W
chmod +x fttwatch.sh
setsid nohup bash fttwatch.sh > fttwatch_boot.log 2>&1 < /dev/null &
sleep 3
echo "watcher alive: $(pgrep -fc fttwatch.sh)  log: $(wc -l < fttwatch.log 2>/dev/null) lines"
echo
# ---------- 4) OOM 死掉的 dream worker 用 CPU 复活4路 ----------
for cfg in "iron 1" "iron 9" "time 2" "both 7"; do
  set -- $cfg; sc=$1; sd=$2
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nohup $PY -u dream_nas.py --scope $sc --iters 100000 --batch 12 --device cpu --hrs 3 --search_folds dev0 --out d3c_${sc}_${sd} --seed 700$sd --epochs 90 > d3c_${sc}_${sd}.log 2>&1 &
done
sleep 4
echo "dream workers now: $(pgrep -fc 'dream_nas.py')"
echo
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
echo "FT alive: $(pgrep -fc 'newfuncs.py ftt')"
echo "FT cpu-time: $(ps -o etime=,time= -p $(pgrep -f 'newfuncs.py ftt' | head -1) 2>/dev/null)"