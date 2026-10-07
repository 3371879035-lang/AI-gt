#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' integrated.py
for i in 1 2 3 4; do sed "s/random.Random(2000+it)/random.Random($((3000+i))+it)/" integrated.py > integrated_$i.py; TORCH_THREADS=4 setsid nohup /root/miniconda3/bin/python -u integrated_$i.py > integ_$i.log 2>&1 < /dev/null & done
sleep 270
echo "=== INTEGRATED LOOP (DreamRSI+RRSI+GRPO+PC+Transformer) ==="
for i in 1 2 3 4; do echo "--- worker $i"; tail -4 integ_$i.log 2>/dev/null; done
echo "--- any positive gain?"; grep -h "gain +" integ_*.log 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="gain" && $(i+1)+0>0) print}' | head -5