#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' schemes.py
for i in $(seq 0 11); do OMP_NUM_THREADS=4 setsid nohup /root/miniconda3/bin/python -u schemes.py $i 12 > sch_$i.log 2>&1 < /dev/null & done
sleep 270
echo "=== scheme exploration (60 schemes, full space) ==="
grep -h "SCHEME\|BEST" sch_*.log 2>/dev/null | sort -t' ' -k1 | head -20
echo "--- positive-gain schemes:"
grep -h "SCHEME" sch_*.log 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="gain" && $(i+1)+0>0) print}' | head -8