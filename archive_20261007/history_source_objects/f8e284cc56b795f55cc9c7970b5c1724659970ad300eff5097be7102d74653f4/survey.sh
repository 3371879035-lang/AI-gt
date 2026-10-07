#!/bin/bash
echo "== /root 下各目录大小 =="
du -sh /root/* /root/.[!.]* 2>/dev/null | sort -h
echo
echo "== 10-05 改动过的文件按目录汇总（排除系统/conda/缓存/tmp） =="
find / -xdev -newermt "2026-10-05 00:00" -type f 2>/dev/null \
 | grep -vE "^/(proc|sys|dev|run|usr|var|etc|lib|lib64|bin|sbin|boot|opt|srv|mnt|media)/" \
 | grep -vE "miniconda3|/\.cache/|/\.local/|/tmp/" \
 | awk -F/ '{OFS="/"; NF--; print}' | sort | uniq -c | sort -rn | head -30
echo
echo "== /root 顶层 =="
ls -la /root/ | sed -n '1,25p'
echo
echo "== 磁盘 =="
du -sh /root 2>/dev/null; df -h / | tail -1