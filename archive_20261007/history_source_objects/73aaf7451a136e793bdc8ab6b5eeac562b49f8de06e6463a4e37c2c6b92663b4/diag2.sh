#!/bin/bash
cd /root/autodl-tmp/kit
echo "workers: $(pgrep -c -f dream_nas)"
echo "== recent gen lines =="
grep -h "^gen " out_g_*.log 2>/dev/null | tail -5
echo "== log sizes =="
ls -la out_g_iron_1.log out_g_time_2.log 2>/dev/null | awk '{print $5, $9}'
echo "== errors =="
grep -c "Error" out_g_*.log 2>/dev/null | grep -v ":0" | head -3
echo "== one log tail =="
tail -2 out_g_iron_1.log 2>/dev/null