#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
$PY - <<'PYEOF'
import numpy as np
a=np.load('fttsv_iron_f0.npy'); print("fttsv_iron_f0.npy shape",a.shape,a.dtype)
z=np.load('data/yardstick.npz')
for k in z.files: print(" ",k,z[k].shape if hasattr(z[k],'shape') else type(z[k]))
PYEOF
echo
echo "=== d3 目录最新候选(每30秒在涨?) ==="
for d in d3_both_11 d3c_iron_1 d3c_iron_9 d3c_time_2 d3c_both_7; do echo "$d: $(wc -l < $d/candidates.jsonl 2>/dev/null) 行"; done
echo
echo "=== 主OOF进程在训练哪个折/目标(看GPU上没日志, 看文件时间) ==="
ls -l --time-style=+%H:%M:%S fttsv_*.npy 2>/dev/null
echo
date +%H:%M:%S