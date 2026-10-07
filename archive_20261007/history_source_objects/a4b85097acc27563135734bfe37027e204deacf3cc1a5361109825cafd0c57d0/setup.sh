#!/bin/bash
set -e
cd /root/autodl-tmp
rm -rf kit
/root/miniconda3/bin/python - <<'PYEOF'
import zipfile
zipfile.ZipFile('/root/autodl-tmp/GPU_KIT2.zip').extractall('/root/autodl-tmp/kit')
print("extracted")
PYEOF
echo "--- kit:"; ls /root/autodl-tmp/kit
echo "--- data:"; ls /root/autodl-tmp/kit/data