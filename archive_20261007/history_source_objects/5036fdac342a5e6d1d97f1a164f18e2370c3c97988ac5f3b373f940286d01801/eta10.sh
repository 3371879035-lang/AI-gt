#!/bin/bash
cd /root/autodl-tmp/kit
echo "=== 4573xx 是什么 ==="
ps -eo pid,ppid,etimes,args | grep -E "^ *4573" | grep -v grep | cut -c1-120 | head -30
echo
echo "=== 4435xx/4434xx/4487xx 是什么 ==="
ps -eo pid,ppid,etimes,args | grep -E "^ *(4434|4435|4487)" | grep -v grep | cut -c1-120 | head -20
echo
echo "=== 437/kill 之外的编排脚本 ==="
pgrep -fa "live_ctl|watch|boost|ens40|schemes" | cut -c1-100
echo
echo "=== d3c 日志 ==="
for f in d3c_*.log; do echo "-- $f ($(stat -c%s $f)B): $(head -c 200 $f | tr '\n' ' ')"; done
echo
echo "=== FT 状态 ==="
ps -o pid=,etime=,time= -p $(pgrep -f 'ftt_save.py fttsv'|head -1)