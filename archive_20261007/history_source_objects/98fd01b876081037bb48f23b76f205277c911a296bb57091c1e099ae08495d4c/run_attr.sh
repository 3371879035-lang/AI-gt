#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' attribute.py
for g in width depth lr wd batch input_noise mixup t_off t_scale act target arch loss feat ftrans; do
  OMP_NUM_THREADS=2 setsid nohup /root/miniconda3/bin/python -u attribute.py $g > attr_$g.log 2>&1 < /dev/null &
done
sleep 240; grep -h "POSITIVE\|NEGATIVE" -A3 attr_*.log 2>/dev/null | head -20