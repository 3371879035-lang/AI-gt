#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' watch3.sh
W=$(pgrep -f watch2.sh || true)
if [ -n "$W" ]; then kill $W 2>/dev/null; fi
sleep 2
setsid nohup bash watch3.sh > watch3.out 2>&1 < /dev/null &
sleep 8
echo "watch3 procs: $(pgrep -fc watch3.sh)"
echo "watch2 procs: $(pgrep -fc watch2.sh)"
echo "search workers: $(pgrep -fc dream_nas.py)"