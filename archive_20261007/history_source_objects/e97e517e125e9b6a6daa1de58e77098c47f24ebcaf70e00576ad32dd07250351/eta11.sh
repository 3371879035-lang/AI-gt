#!/bin/bash
cd /root/autodl-tmp/kit
# 0) 先掐断编排器, 防止它再补活
for p in $(pgrep -f "live_ctl3.sh|watch4.sh"); do kill $p 2>/dev/null; done
sleep 1
# 1) 杀掉所有 --device cuda 的舰队worker, 只留 FT 和 d3_both_11(=448795)
keep="448795"
for p in $(pgrep -f "dream_nas.py --scope .* --device cuda"); do
  [ "$p" = "$keep" ] && continue
  kill $p 2>/dev/null
done
sleep 4
alive=$(pgrep -fc "dream_nas.py --scope .* --device cuda")
echo "cuda fleet left: $alive  (应为1: d3_both_11)"
echo "d3c cpu workers: $(pgrep -fc 'd3c_')"
echo
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
echo
echo "=== 等90秒看FT折节奏 ==="
sleep 90
echo "now: $(date +%H:%M:%S)"
ps -o pid=,etime=,time= -p $(pgrep -f 'ftt_save.py fttsv'|head -1)
echo "log: $(stat -c%s nf_ftt_save.log)B"
cat fttwatch.log 2>/dev/null | head -10
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader