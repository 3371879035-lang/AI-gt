#!/bin/bash
cd /root
echo "== 云端进程（应无我方） =="
pgrep -fa "[r]si_trees|[d]ream_nas|[f]tt|[o]ptuna" || echo "  无"
echo
echo "== 全量文件数/总大小 =="
find /root/autodl-tmp -type f | wc -l
du -sh /root/autodl-tmp
echo
echo "== 生成最终 md5 清单 =="
find /root/autodl-tmp -type f -exec md5sum {} + | sort -k2 > /root/CHECK_md5_final.txt
wc -l < /root/CHECK_md5_final.txt
echo
echo "== 打包零散文件（脚本/环境/历史） =="
tar czf /root/extras_FINAL.tar.gz \
  $(ls /root/*.sh /root/*.txt 2>/dev/null) \
  /root/tf-logs /root/.jupyter /root/.ssh/known_hosts /root/.bash_history 2>/dev/null
ls -l /root/extras_FINAL.tar.gz
echo
echo "== 关键目录列表 =="
ls -d /root/autodl-tmp/* | head -20
echo
echo "== 每个 zip/npy 的最大时间戳（确认没有新写入） =="
find /root/autodl-tmp -type f -newermt "2026-10-05 20:57" | head -10
echo "(以上为空表示 20:57 之后无新文件)"