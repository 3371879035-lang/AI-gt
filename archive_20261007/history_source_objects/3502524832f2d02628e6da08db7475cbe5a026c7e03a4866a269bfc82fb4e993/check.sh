#!/bin/bash
cd /root/autodl-tmp/kit
echo "--- VERIFY_SUMMARY.txt ---"; tail -6 VERIFY_SUMMARY.txt 2>/dev/null || echo "(none yet)"
echo "--- FLAGGED ---"; cat FLAGGED.txt 2>/dev/null || echo "(none)"
echo "--- workers: $(pgrep -fc dream_nas.py) watcher: $(pgrep -fc watch3.sh)"