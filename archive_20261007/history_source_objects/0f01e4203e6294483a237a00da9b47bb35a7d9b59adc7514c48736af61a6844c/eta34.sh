#!/bin/bash
cd /root/autodl-tmp/kit
echo "now $(date +%H:%M:%S)"
for f in 0 1 2; do echo "-- L OOF$f: $(cat nf_fttL_$f.log 2>/dev/null | tail -2 | tr '\n' ' ')"; done
for i in 0 1 2 3; do echo "-- L shard$i: $(tail -1 nf_fttLfull_$i.log 2>/dev/null)"; done
echo
echo "=== /root/autodl-tmp 顶层大小 ==="
du -sh /root/autodl-tmp/* 2>/dev/null | sort -h | tail -12
echo
echo "=== kit 内最大的10个文件 ==="
find /root/autodl-tmp/kit -type f -size +1M -printf "%s %p\n" 2>/dev/null | sort -rn | head -10 | awk '{printf "%.1fMB %s\n",$1/1048576,$2}'
echo
echo "=== 文件总数/总大小 ==="
find /root/autodl-tmp/kit -type f | wc -l
du -sh /root/autodl-tmp/kit
echo "磁盘剩余: $(df -h /root/autodl-tmp | tail -1 | awk '{print $4}')"