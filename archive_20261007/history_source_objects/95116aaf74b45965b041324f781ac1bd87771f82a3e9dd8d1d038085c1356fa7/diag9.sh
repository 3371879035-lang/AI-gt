#!/bin/bash
cd /root/autodl-tmp/kit
echo "=== log sizes ==="; ls -la g_iron_1.log g_time_2.log c_iron_3.log c_time_4.log 2>/dev/null | awk '{print $5,$9}'
echo "=== python proc states (first 6) ==="; ps -o pid,stat,etime,time,pcpu,comm -C python 2>/dev/null | head -8
echo "=== py-spy? ==="; which py-spy 2>/dev/null || echo "no py-spy"
echo "=== count by state ==="; ps -o stat -C python 2>/dev/null | sort | uniq -c | head
echo "=== one worker strace-ish: /proc/<pid>/status ==="; P=$(pgrep -f 'out g_iron_1' | head -1); echo "pid=$P"; cat /proc/$P/status 2>/dev/null | grep -E "State|Threads|VmRSS"