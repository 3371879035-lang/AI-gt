#!/bin/bash
cd /root/autodl-tmp/kit
echo "attr procs: $(pgrep -fc attribute.py)  dream: $(pgrep -fc dream_nas.py)  ctl: $(pgrep -fc live_ctl3.sh)"
echo "=== ledger status ==="
[ -f attribution_ledger.json ] && /root/miniconda3/bin/python -c "
import json;d=json.load(open('attribution_ledger.json'));l=d['ledger']
l.sort(key=lambda x:-x['delta'])
print('parent %.5f  entries %d'%(d['parent_score'],len(l)))
print('TOP5:');[print('   %-10s %-20s %+.5f'%(e['gene'],json.dumps(e['value'])[:20],e['delta'])) for e in l[:5]]
print('BOT5:');[print('   %-10s %-20s %+.5f'%(e['gene'],json.dumps(e['value'])[:20],e['delta'])) for e in l[-5:]]" 2>/dev/null || echo "(ledger not written yet)"
echo "=== newest attr log tail ==="; ls -t attr_*.log | head -1 | xargs -r tail -2
echo "=== watcher/fastverify ==="; tail -2 VERIFY_SUMMARY.txt 2>/dev/null; tail -3 fast_ver2.log 2>/dev/null