#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
# 1) 停掉"只判分不存预测"的那一轮, 换成一次跑完=判分+存预测 (省一轮~20分钟)
old=$(pgrep -f "newfuncs.py ftt$" | head -1)
[ -n "$old" ] && kill $old && echo "killed old FT pid $old"
pkill -f fttwatch.sh 2>/dev/null; sleep 1
# 2) 启动 ftt_save (fttsv): 每折每个目标存 fttsv_<target>_f<fold>.npy
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 setsid nohup $PY -u ftt_save.py fttsv > nf_ftt_save.log 2>&1 < /dev/null &
sleep 3
echo "new FT pid: $(pgrep -f 'ftt_save.py fttsv')  log=$(stat -c%s nf_ftt_save.log) bytes"
# 3) 重挂监控(这次preds已自动存盘, 监控只报时点和判分)
cat > fttwatch2.sh <<'W'
#!/bin/bash
cd /root/autodl-tmp/kit
: > fttwatch.log
tail -n +1 -F nf_ftt_save.log 2>/dev/null | while IFS= read -r l; do echo "$(date +%H:%M:%S) | $l" >> fttwatch.log; done &
T=$!
while pgrep -f "ftt_save.py fttsv" >/dev/null; do sleep 10; done
echo "[$(date +%H:%M:%S)] === fttsv DONE; preds: $(ls fttsv_*.npy 2>/dev/null | wc -l) files ===" >> fttwatch.log
grep -E "SUMMARY" nf_ftt_save.log >> fttwatch.log
kill $T 2>/dev/null
W
chmod +x fttwatch2.sh
setsid nohup bash fttwatch2.sh >/dev/null 2>&1 < /dev/null &
sleep 2
echo "watcher2 alive: $(pgrep -fc fttwatch2.sh)"
echo
echo "=== 复活的CPU dream worker 是否正常 ==="
for f in d3c_*.log; do echo "-- $f: $(tail -1 $f | cut -c1-100)"; done
echo
echo "=== GPU 计算进程 ==="
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
echo "dream_nas 进程数: $(pgrep -fc dream_nas.py)   FT: $(pgrep -fc 'ftt_save.py')"