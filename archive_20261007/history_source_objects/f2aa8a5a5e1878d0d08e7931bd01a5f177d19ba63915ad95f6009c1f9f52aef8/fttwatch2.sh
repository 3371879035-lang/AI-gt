#!/bin/bash
cd /root/autodl-tmp/kit
: > fttwatch.log
tail -n +1 -F nf_ftt_save.log 2>/dev/null | while IFS= read -r l; do echo "$(date +%H:%M:%S) | $l" >> fttwatch.log; done &
T=$!
while pgrep -f "ftt_save.py fttsv" >/dev/null; do sleep 10; done
echo "[$(date +%H:%M:%S)] === fttsv DONE; preds: $(ls fttsv_*.npy 2>/dev/null | wc -l) files ===" >> fttwatch.log
grep -E "SUMMARY" nf_ftt_save.log >> fttwatch.log
kill $T 2>/dev/null
