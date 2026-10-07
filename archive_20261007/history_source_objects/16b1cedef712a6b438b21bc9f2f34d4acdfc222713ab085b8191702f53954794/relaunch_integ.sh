#!/bin/bash
cd /root/autodl-tmp/kit
for p in $(pgrep -f integrated_1.py; pgrep -f integrated_2.py; pgrep -f integrated_3.py; pgrep -f integrated_4.py); do kill $p 2>/dev/null; done
sleep 2
sed -i 's/\r$//' integrated.py
for i in 1 2 3 4; do sed "s/random.Random(2000+it)/random.Random($((5000+i))+it)/" integrated.py > integrated_$i.py; TORCH_THREADS=4 setsid nohup /root/miniconda3/bin/python -u integrated_$i.py > integ_$i.log 2>&1 < /dev/null & done
sleep 200
echo "=== integrated loop workers: $(pgrep -fc 'integrated_') ==="
for i in 1 2 3 4; do echo "--- $i"; tail -3 integ_$i.log 2>/dev/null; done
echo "=== positive gains so far ==="
grep -h "gain +0.000" integ_*.log 2>/dev/null | tail -6