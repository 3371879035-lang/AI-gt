#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' watch2.sh
nohup setsid bash watch2.sh > watch2.out 2>&1 < /dev/null &
sleep 6
echo "watch2 procs: $(pgrep -fc watch2.sh)"
echo "watch1 procs: $(pgrep -fc 'bash watch.sh')"
echo "--- WATCH.log tail ---"
tail -4 WATCH.log 2>/dev/null
echo "--- verified dir ---"
ls verified/ 2>/dev/null | head -8