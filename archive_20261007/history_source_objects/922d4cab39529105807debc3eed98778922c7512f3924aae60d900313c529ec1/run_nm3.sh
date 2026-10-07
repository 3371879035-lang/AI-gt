#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' newmethods3.py
for m in tta8 curriculum auxmask base; do
  TORCH_THREADS=4 setsid nohup /root/miniconda3/bin/python -u newmethods3.py > nm3_$m.log 2>&1 < /dev/null &
done
sleep 240; for f in nm3_*.log; do echo "--- $f"; grep -E "SUMMARY|fold2" $f | tail -2; done
echo "=== live ctl:"; tail -2 ctl2.log 2>/dev/null