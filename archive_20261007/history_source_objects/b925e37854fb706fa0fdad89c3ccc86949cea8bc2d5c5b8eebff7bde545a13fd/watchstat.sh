#!/bin/bash
cd /root/autodl-tmp/kit
echo "=== WATCH.log (verify results) ==="; grep -E "VERIFY|verify|done" WATCH.log 2>/dev/null | tail -12
echo "=== verified done: $(ls verified/*.done 2>/dev/null | wc -l) ==="
echo "=== per-scope best ==="; bash poll2.sh 2>/dev/null | grep -A2 "== iron\|== time"