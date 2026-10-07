#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' live_ctl.sh
pkill -f live_ctl.sh 2>/dev/null; sleep 1
setsid nohup bash live_ctl.sh > live_ctl.out 2>&1 < /dev/null &
sleep 20
echo "live_ctl=$(pgrep -fc live_ctl.sh)"
tail -3 live_ctl.out 2>/dev/null