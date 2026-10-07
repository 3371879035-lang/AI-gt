#!/bin/bash
cd /root/autodl-tmp/kit
echo "=== d3_iron_8.log tail ==="
tail -6 d3_iron_8.log
echo "=== d3_both_11.log (alive one) tail ==="
tail -6 d3_both_11.log
echo
echo "=== 谁在吃显存 ==="
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
echo
echo "=== newfuncs.py 打印节奏 ==="
grep -n "print" newfuncs.py | tail -12
echo
echo "=== FT 是否保存过中间文件 ==="
ls -lt --time-style=+%H:%M:%S *.npz *.npy ftt* 2>/dev/null | head -5