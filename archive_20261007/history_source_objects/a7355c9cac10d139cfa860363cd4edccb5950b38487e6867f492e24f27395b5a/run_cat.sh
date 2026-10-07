#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
PIP=/root/miniconda3/bin/pip
$PY -c "import catboost" 2>/dev/null || $PIP -q install catboost
$PY -c "import catboost;print('catboost',catboost.__version__)"
for i in 0 1 2 3 4 5; do
  TC=4 NSEED=6 setsid nohup $PY cat_iron.py $i 6 > cat_iron_s$i.log 2>&1 < /dev/null &
done
sleep 60
echo "cat procs: $(pgrep -fc cat_iron.py)"
tail -2 cat_iron_s0.log 2>/dev/null