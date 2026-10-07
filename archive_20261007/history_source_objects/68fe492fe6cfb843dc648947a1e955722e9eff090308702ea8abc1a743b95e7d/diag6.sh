#!/bin/bash
cd /root/autodl-tmp/kit
echo "gpu=$(pgrep -fc 'device cuda') cpu=$(pgrep -fc 'device cpu')"
echo "== v3 gens: $(grep -h '^gen ' g_*.log c_*.log 2>/dev/null | wc -l)"
grep -h '^gen ' g_*.log c_*.log 2>/dev/null | tail -3
echo "== catboost RESULT lines =="
grep -h "RESULT" cat_iron_s*.log 2>/dev/null | head -8
echo "== catboost files =="; ls cat_iron/ 2>/dev/null | head