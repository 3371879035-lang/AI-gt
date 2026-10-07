#!/bin/bash
cd /root/autodl-tmp/kit
# 1) 杀掉4路集成闭环(最高收益仅+0.00002, 是最有价值的FT全预算之最大cpu/gpu争抢源)
pids=$(pgrep -f "integrated_" | tr '\n' ' ')
echo "kill integrated pids: $pids"
for p in $pids; do kill $p 2>/dev/null; done
sleep 2
echo "integrated alive now: $(pgrep -fc 'integrated_')"
echo
# 2) 看FT输出与存盘逻辑
sed -n '60,100p' newfuncs.py
echo
echo "=== 现在只剩: FT + d3_both_11 ==="
pgrep -fa "newfuncs.py ftt|d3_" | cut -c1-80
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader