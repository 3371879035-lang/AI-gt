#!/bin/bash
cd /root/autodl-tmp/kit
echo "=== now: $(date +%H:%M:%S) ==="
echo
echo "=== ① FT-Transformer (fixed, full budget) ==="
ps -o etime,time,pcpu -C python 2>/dev/null | head -0
pgrep -fa "newfuncs.py ftt" | head -1
for p in $(pgrep -f "newfuncs.py ftt"); do ps -o etime=,time= -p $p; done
echo "  log bytes: $(stat -c%s nf_ftt_fix.log 2>/dev/null)  | 已完成折数: $(grep -c 'FTT\|fold' nf_ftt_fix.log 2>/dev/null)"
tail -3 nf_ftt_fix.log 2>/dev/null
echo
echo "=== ② Dream 结构 worker (d3_*) ==="
echo "  alive: $(pgrep -fc 'out d3_')"
for f in $(ls -t d3_*.log 2>/dev/null | head -2); do echo "  $f gen数=$(grep -c '^gen' $f) 修改时间=$(stat -c%y $f | cut -c12-19)"; done
echo
echo "=== ③ 集成闭环（持续产）==="
for i in 1 2 3 4; do echo "  worker$i 最后一行: $(tail -1 integ_$i.log 2>/dev/null | cut -c1-90)"; done
echo
echo "=== ④ 搜索舰队（40路）==="
echo "  最近 log 更新: $(ls -t u_*.log uc_*.log x_*.log zz_*.log 2>/dev/null | head -1 | xargs -r stat -c%y | cut -c12-19)"