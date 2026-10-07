#!/bin/bash
cd /root/autodl-tmp/kit
echo "workers: $(pgrep -c -f dream_nas)"
echo "== gen lines =="; grep -h "^gen " g_*.log c_*.log 2>/dev/null | tail -6
echo "== sizes =="; ls -la g_iron_1.log g_time_2.log g_both_3.log 2>/dev/null | awk '{print $5, $9}'
echo "== tail g_iron_1 =="; tail -3 g_iron_1.log 2>/dev/null
echo "== err count =="; grep -l Traceback g_*.log 2>/dev/null | wc -l