#!/bin/bash
cd /root/autodl-tmp/kit
echo "=== GPU ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader
echo
echo "=== top CPU procs ==="
ps -eo pid,etimes,pcpu,time,args --sort=-pcpu | grep -E "python" | grep -v grep | head -8 | cut -c1-110
echo
echo "=== d3 processes ==="
pgrep -fa "d3_" | head -20
echo
echo "=== d3 logs (all, sorted by time) ==="
for f in $(ls -t d3_*.log 2>/dev/null); do echo "  $f  size=$(stat -c%s $f)  mtime=$(stat -c%y $f | cut -c12-19)"; done
echo
echo "=== FT process CPU-time growth check ==="
p=$(pgrep -f "newfuncs.py ftt" | head -1)
if [ -n "$p" ]; then t1=$(ps -o time= -p $p); sleep 20; t2=$(ps -o time= -p $p); echo "  cpu 20s窗口: $t1 -> $t2"; fi
echo
echo "=== 集成闭环 每轮耗时(从 IT 编号和文件时间推) ==="
for i in 1 2 3 4; do
  f=integ_$i.log
  [ -f "$f" ] || continue
  it=$(grep -o 'IT[0-9]*' $f | tail -1)
  echo "  worker$i  $it  最后写入 $(stat -c%y $f | cut -c12-19)"
done
echo
echo "=== 最新候选(闭环里 gain>0 的) ==="
grep -h "gain +" integ_*.log 2>/dev/null | tail -5