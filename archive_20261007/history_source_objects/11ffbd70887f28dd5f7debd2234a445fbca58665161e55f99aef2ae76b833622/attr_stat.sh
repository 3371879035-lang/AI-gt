#!/bin/bash
cd /root/autodl-tmp/kit
echo "attr procs: $(pgrep -fc attribute.py)"
for f in attr_width.log attr_depth.log attr_act.log; do echo "--- $f"; tail -3 $f 2>/dev/null; done
echo "=== ledger if ready ==="
[ -f attribution_ledger.json ] && /root/miniconda3/bin/python -c "
import json;d=json.load(open('attribution_ledger.json'));l=d['ledger']
l.sort(key=lambda x:-x['delta']);print('parent %+.5f'%d['parent_score'])
print('TOP:');[print('   %-10s %-22s %+.5f'%(e['gene'],json.dumps(e['value'])[:22],e['delta'])) for e in l[:5]]
print('BOTTOM:');[print('   %-10s %-22s %+.5f'%(e['gene'],json.dumps(e['value'])[:22],e['delta'])) for e in l[-5:]]" 2>/dev/null || echo "(not ready)"