#!/bin/bash
set -e
cd /
rm -f /root/CLOUD_ALL_20261005.tar.gz
# 环境快照（可重建 conda 环境，不必搬 6.3G 的 miniconda）
/root/miniconda3/bin/pip freeze > /root/ENV_pip_freeze.txt 2>/dev/null || true
/root/miniconda3/bin/conda list > /root/ENV_conda_list.txt 2>/dev/null || true
# 全量文件清单 + 每个文件的 md5（用于本地完整性校验）
find /root/autodl-tmp -type f -exec md5sum {} + > /root/INVENTORY_md5.txt
echo "清单行数: $(wc -l < /root/INVENTORY_md5.txt)"
tar czf /root/CLOUD_ALL_20261005.tar.gz \
  root/autodl-tmp \
  root/tf-logs \
  root/ENV_pip_freeze.txt root/ENV_conda_list.txt root/INVENTORY_md5.txt \
  root/survey.sh root/probe_side.sh 2>/dev/null || \
tar czf /root/CLOUD_ALL_20261005.tar.gz root/autodl-tmp root/tf-logs root/ENV_pip_freeze.txt root/ENV_conda_list.txt root/INVENTORY_md5.txt root/survey.sh
ls -l /root/CLOUD_ALL_20261005.tar.gz
md5sum /root/CLOUD_ALL_20261005.tar.gz