#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
echo "nproc=$(nproc)"
# 生成"单折"版: 只跑指定折, 写同样的 fttsv_*_f<fold>.npy
$PY - <<'PYEOF'
src=open('ftt_save.py').read()
assert "for f in range(3):" in src
src=src.replace("for f in range(3):","for f in [int(sys.argv[2])]:")
open('ftt_fold.py','w').write(src)
print("ftt_fold.py ok")
PYEOF
$PY -c "import ast;ast.parse(open('ftt_fold.py').read());print('syntax OK')"
grep -n "sys.argv\[2\]\|fttsv_" ftt_fold.py | head -4
# 并行补 fold1 / fold2 (fold0 由原进程继续), 各2线程, GPU很空
for f in 1 2; do
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 setsid nohup $PY -u ftt_fold.py fttsv $f > nf_ftt_f$f.log 2>&1 < /dev/null &
done
sleep 3
echo "FT processes: $(pgrep -fc 'ftt_fold.py') + main $(pgrep -fc 'ftt_save.py fttsv')"
ps -eo pid,etimes,args | grep -E "ftt_(save|fold)" | grep -v grep | cut -c1-90