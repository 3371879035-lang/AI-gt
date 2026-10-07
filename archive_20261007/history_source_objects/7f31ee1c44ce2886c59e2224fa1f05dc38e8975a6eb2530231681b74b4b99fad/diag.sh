#!/bin/bash
cd /root/autodl-tmp/kit
echo "workers: $(pgrep -c -f dream_nas)"
for f in $(ls -t out_*_g*.log 2>/dev/null | head -4); do
  echo "== $f ($(stat -c%s $f) bytes)"
  tail -3 "$f"
done
echo "== tracebacks:"
grep -l "Traceback" out_*_g*.log 2>/dev/null | head -3