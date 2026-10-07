#!/bin/bash
cd /root/autodl-tmp/kit
echo "load: $(uptime | sed 's/.*load/load/')"
echo "=== python procs (top CPU) ==="
ps -eo pid,etime,time,pcpu,comm --sort=-pcpu | head -8
echo "=== a UCB worker cmdline ==="
pgrep -fa dream_nas.py | head -2
echo "=== files written last 5 min ==="
find . -maxdepth 2 -newermt '-5 minutes' -type f 2>/dev/null | head -8