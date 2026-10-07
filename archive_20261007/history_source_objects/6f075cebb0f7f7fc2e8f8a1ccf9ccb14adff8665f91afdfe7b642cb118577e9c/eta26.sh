#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
$PY - <<'PYEOF'
# 8-seed OOF 版本
s=open('ftt_gpu.py').read()
assert "for sd in (11,22)" in s and "fttsv_%s_f%d.npy" in s
s=s.replace("for sd in (11,22)","for sd in (11,22,33,44,55,66,77,88)")
s=s.replace("fttsv_%s_f%d.npy","fttsv8_%s_f%d.npy")
open('ftt8.py','w').write(s)
# 分片全量版本(4片x2seed)
t=open('ftt_full.py').read()
a="P=np.mean([fit(sd) for sd in (11,22)],0)"
b="P=np.mean([fit(sd) for sd in [int(x) for x in os.environ['SEEDS'].split(',')]],0)"
c="np.save('fttfull_pred.npy',P)"
d="np.save(os.environ['OUTNPY'],P)"
assert a in t and c in t
t=t.replace(a,b).replace(c,d).replace('print("DONE %.0fs  iron mean %.4f  time mean %.4f"','print("DONE shard  %.0fs  iron mean %.4f  time mean %.4f"')
open('ftt8_full.py','w').write(t)
print("ftt8.py / ftt8_full.py ok")
PYEOF
$PY -c "import ast;[ast.parse(open(f).read()) for f in ('ftt8.py','ftt8_full.py')];print('syntax OK')"
: > relflag8
for f in 0 1 2; do OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 setsid nohup $PY -u ftt8.py fttsv8 $f > nf_ftt8_$f.log 2>&1 < /dev/null & done
i=0
for s in "11,22" "33,44" "55,66" "77,88"; do
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 SEEDS=$s OUTNPY=ftt8_shard$i.npy setsid nohup $PY -u ftt8_full.py > nf_ftt8full_$i.log 2>&1 < /dev/null &
  i=$((i+1))
done
sleep 4
echo "8seed OOF procs: $(pgrep -fc 'ftt8.py')  shards: $(pgrep -fc 'ftt8_full.py')"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
date +%H:%M:%S