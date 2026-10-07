#!/bin/bash
cd /root/autodl-tmp/kit
echo "=== FT-Transformer (full budget) 进程实况 ==="
ps -o pid,etime,time,pcpu,cmd -C python | grep -E "newfuncs.py ftt" | head -2
echo "--- log:"; cat nf_ftt_full.log 2>/dev/null | tail -3; echo "(bytes: $(stat -c%s nf_ftt_full.log 2>/dev/null))"
echo
echo "=== 集成闭环：实测每次迭代耗时 ==="
grep -h "^IT" integ_*.log 2>/dev/null | sed 's/.*\[\([0-9.]*\)s\]/\1/' | sort -n | awk 'NR==1{min=$1} {sum+=$1; n++} END{printf "  n=%d  min=%.0fs  mean=%.0fs  max=%.0fs\n",n,min,sum/n,$1}'
echo "--- 最近 3 次迭代（含模型族）"
grep -h "^IT" integ_*.log 2>/dev/null | tail -3
echo
echo "=== 搜索舰队：最近一代时间戳 ==="
for f in $(ls -t u_*.log uc_*.log x_*.log 2>/dev/null | head -2); do echo "  $f: $(stat -c%y $f | cut -c12-19)"; done
echo "  now: $(date +%H:%M:%S)"
echo
echo "=== Dream 结构 worker ==="
echo "  alive: $(pgrep -fc 'out d2_')  logs: $(ls d2_*.log 2>/dev/null | wc -l)  with gens: $(grep -l '^gen' d2_*.log 2>/dev/null | wc -l)"