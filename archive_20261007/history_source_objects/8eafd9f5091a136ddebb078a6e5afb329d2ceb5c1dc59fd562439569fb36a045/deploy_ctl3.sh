#!/bin/bash
cd /root/autodl-tmp/kit
# deploy round-2 learned controller params (kill=0.60 clone=0.70 mut=0.20)
sed -e 's/KILL=0.40; CLONE=0.30; MUT=0.20/KILL=0.60; CLONE=0.70; MUT=0.20/' \
    -e 's/kill=.40 clone=.30 mut=.20/kill=.60 clone=.70 mut=.20/' live_ctl2.sh > live_ctl3.sh
sed -i -e 's/live_ctl2.sh/live_ctl3.sh/g' -e 's/ctl2.log/ctl3.log/g' live_ctl3.sh
sed -i 's/rng.random()<0.30/rng.random()<0.70/' live_ctl3.sh
pkill -f live_ctl2.sh 2>/dev/null; sleep 2
setsid nohup bash live_ctl3.sh > live_ctl3.out 2>&1 < /dev/null &
sleep 30
echo "live_ctl3=$(pgrep -fc live_ctl3.sh) dream=$(pgrep -fc dream_nas.py)"
tail -2 ctl3.log 2>/dev/null