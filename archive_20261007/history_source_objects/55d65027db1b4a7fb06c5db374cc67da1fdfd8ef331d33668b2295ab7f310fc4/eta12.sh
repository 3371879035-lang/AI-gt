#!/bin/bash
cd /root/autodl-tmp/kit
echo "=== d3_both_11 目录 ==="
ls -lt d3_both_11/ 2>/dev/null | head -8
for f in d3_both_11/*.jsonl; do [ -f "$f" ] && echo "$f: $(wc -l < $f) 行 | 最后: $(tail -1 $f | cut -c1-120)"; done
echo
echo "=== d3_both_11.log 全文 ==="
cat d3_both_11.log | head -30
echo
echo "=== d3c_* 目录/日志 ==="
for d in d3c_iron_1 d3c_time_2 d3c_both_7 d3c_iron_9; do
  echo "-- $d: jsonl=$(cat $d/*.jsonl 2>/dev/null | wc -l) 行, log=$(stat -c%s $d.log)B"
done
echo
echo "=== rsi_trees 还在吗 ==="
pgrep -fa "rsi_trees.py" | cut -c1-70
echo
echo "=== FT ==="
ps -o pid=,etime=,time= -p $(pgrep -f 'ftt_save.py fttsv'|head -1)
tail -3 fttwatch.log 2>/dev/null