#!/bin/bash
cd /root/autodl-tmp/kit
echo "=== 今晚所有严格验证记录（2~3种子×3折） ==="
grep -h "STRICT\|FASTVERIFY" *.log 2>/dev/null | sed 's/ -> /|/' | awk -F'|' '{print $2}' | sort | uniq -c | head -20
echo "=== 有没有任何一条 mean > 0 ？ ==="
grep -h "STRICT" *.log 2>/dev/null | grep -o "mean [+-][0-9.]*" | awk '{if($2>0) print "POSITIVE:",$0; else n++} END{print "非正条数:",n}'
echo "=== 今晚产出的最优 dev0 奖励（未验证） ==="
/root/miniconda3/bin/python - <<'PYEOF'
import json,glob
b=[]
for q in glob.glob('*/candidates.jsonl'):
    for line in open(q):
        try: d=json.loads(line)
        except Exception: continue
        b.append((d.get('reward',-9),q.split('/')[0],json.dumps(d['cfg'],sort_keys=True)[:100]))
b.sort(reverse=True)
for r,w,c in b[:3]: print("   %+.5f %s %s"%(r,w,c))
PYEOF