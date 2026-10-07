#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
echo "=== ① data/ 清单与哈希(全部输入来源) ==="
for f in data/*; do echo "$(md5sum "$f" | cut -c1-32)  $(stat -c%s "$f" | tr -d '\n')B  $f"; done
echo
echo "=== ② test 文件是否含标签列 ==="
head -1 data/test_samples.csv; head -1 data/test_features.csv
echo
echo "=== ③ yardstick 是否只用第二轮训练集标签(抽样比对) ==="
$PY - <<'PYEOF'
import numpy as np, csv
from pathlib import Path
D=Path('data')
rows=list(csv.DictReader(open(D/'train_samples.csv',encoding='utf-8-sig')))
Y=np.array([[float(r['tap_iron']),float(r['tap_time_len'])] for r in rows])
z=np.load(D/'yardstick.npz')
idx=z['dev0_idx']
def ys(i): return np.array([float(rows[i]['tap_iron']),float(rows[i]['tap_time_len'])])
print("  dev0_idx 前5个索引:",idx[:5].tolist())
print("  dev0_y[0..2] :",z['dev0_y'][:3].tolist())
print("  由train_samples.csv按idx取:",[ys(int(i)).tolist() for i in idx[:3]])
ok=all(np.allclose(ys(int(i)),z['dev0_y'][k]) for k,i in enumerate(idx[:50]))
print("  抽样50行与第二轮训练集标签一致:",ok)
print("  yardstick 键:",list(z.files))
base=z['dev0_base']
print("  dev0_base 是否等于官方E235铁次列的前689个(如果是旧CV列则不是):", float(np.abs(base[:,0]-np.array([float(x) for x in open('inputs/e235_iron.txt').read().split()])[:689]).max()) if Path('inputs/e235_iron.txt').exists() else 'n/a')
PYEOF
echo
echo "=== ④ 是否有初赛/round1 数据痕迹 ==="
ls -a | grep -iE "round1|初赛|chousai" || echo "  无初赛文件"
grep -rilE "round1|初赛|chousai" --include="*.py" --include="*.sh" --include="*.json" . 2>/dev/null | head -5 || echo "  无引用"
echo
echo "=== ⑤ 是否有联网调用(规则禁止) ==="
grep -rlE "requests\.|urllib|http://|https://|openai|api_key" --include="*.py" . 2>/dev/null | head -5 || echo "  无联网代码"
echo
echo "=== ⑥ 是否加载过任何外部预训练权重 ==="
grep -rnE "load_state_dict|from_pretrained|torch\.load\(|\.pt\b|\.pth\b|\.ckpt" --include="*.py" . 2>/dev/null | grep -v "np.load\|yardstick\|ValueError\|#" | head -8 || echo "  仅自训练权重/无预训练权重加载"
echo
echo "=== ⑦ 训练只读第二轮 train, 从随机初始化开始(FT) ==="
grep -n "manual_seed\|FTT(" fttL.py | head -4