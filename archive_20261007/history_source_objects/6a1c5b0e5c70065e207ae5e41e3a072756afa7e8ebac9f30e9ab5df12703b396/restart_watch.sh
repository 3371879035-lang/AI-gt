#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' watch2.sh
cp dream_nas_v7.py dream_nas.py      # watcher uses this for verify
W=$(pgrep -f watch2.sh); [ -n "$W" ] && kill $W; sleep 2
rm -f verified/*.done                # re-verify with the stronger 3-seed protocol
setsid nohup bash watch2.sh > watch2.out 2>&1 < /dev/null &
sleep 8; echo "watcher=$(pgrep -fc watch2.sh)  (search workers keep running)"