#!/bin/bash
cd /root/autodl-tmp/kit
/root/miniconda3/bin/pip -q install scikit-learn 2>&1 | tail -1
/root/miniconda3/bin/python -c "import sklearn,lightgbm;print('sklearn',sklearn.__version__,'lgb',lightgbm.__version__)"
sed -i 's/\r$//' retrieval.py 2>/dev/null
setsid nohup /root/miniconda3/bin/python retrieval.py > retrieval.log 2>&1 < /dev/null &
sleep 90; tail -6 retrieval.log