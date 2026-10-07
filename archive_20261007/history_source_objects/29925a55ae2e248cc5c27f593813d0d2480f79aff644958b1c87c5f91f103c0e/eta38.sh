#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
echo "=== base.npz 内容与来源核查 ==="
$PY - <<'PYEOF'
import numpy as np
z=np.load('data/base.npz')
for k in z.files:
    a=z[k]
    print(" ",k,getattr(a,'shape',None),getattr(a,'dtype',None),"mean %.4f"%float(np.mean(a)) if a.dtype.kind in 'fi' else "")
ys=[k for k in z.files if k.endswith('y')]
if ys:
    print("  base.npz 是否含真实标签列:",ys)
PYEOF
echo
echo "=== grpo2.py 中出现的'初赛'上下文 ==="
grep -n "初赛" grpo2.py | head -5
echo
echo "=== eta37.sh 中的匹配只是脚本自身(审计脚本), 确认: ==="
grep -c "初赛" eta37.sh