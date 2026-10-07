#!/bin/bash
cd /root/autodl-tmp/kit
echo "watch4 procs=$(pgrep -fc watch4.sh)"
echo "--- watch4.out tail"; tail -5 watch4.out 2>/dev/null
echo "--- newest verify dirs"; ls -lt --time-style=+%H:%M -d verified/*/ 2>/dev/null | head -4 | awk '{print $6,$7}'
echo "--- newest verify log"; ls -t verified/*.log 2>/dev/null | head -1 | xargs -r tail -3
echo "--- candidate count"; cat */candidates.jsonl 2>/dev/null | wc -l