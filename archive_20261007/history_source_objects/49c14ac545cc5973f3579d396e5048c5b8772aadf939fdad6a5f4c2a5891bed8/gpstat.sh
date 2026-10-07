#!/bin/bash
cd /root/autodl-tmp/kit
for s in 1 2 3 4; do echo "--- gpfs iron seed $s"; tail -3 gpfs_iron_$s.log 2>/dev/null; done
echo "=== workers: $(pgrep -fc gpfs.py) dream_search: $(pgrep -fc dream_nas.py) ==="