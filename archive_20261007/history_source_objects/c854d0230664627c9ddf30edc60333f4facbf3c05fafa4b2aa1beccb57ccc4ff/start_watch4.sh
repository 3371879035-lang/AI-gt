#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' watch4.sh
W=$(pgrep -f watch3.sh || true); if [ -n "$W" ]; then kill $W 2>/dev/null; fi
sleep 2
setsid nohup bash watch4.sh > watch4.out 2>&1 < /dev/null &
sleep 8
echo "watch4=$(pgrep -fc watch4.sh) workers=$(pgrep -fc dream_nas.py)"