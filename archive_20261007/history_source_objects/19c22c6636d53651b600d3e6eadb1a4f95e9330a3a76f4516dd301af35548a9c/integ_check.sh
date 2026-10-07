#!/bin/bash
cd /root/autodl-tmp/kit
echo "=== integrated workers alive: $(pgrep -fc integrated_) ==="
echo "=== any tracebacks? ==="
grep -l Traceback integ_*.log 2>/dev/null | head -3
grep -h -A3 Traceback integ_*.log 2>/dev/null | tail -6
echo "=== model families actually executed (count by model) ==="
grep -h "^IT" integ_*.log 2>/dev/null | sed 's/.*"model": "\([a-z]*\)".*/\1/' | sort | uniq -c
echo "=== FT (transformer) lines ==="
grep -h '"model": "ft"' integ_*.log 2>/dev/null | tail -4
echo "=== total iterations ==="
grep -hc "^IT" integ_*.log 2>/dev/null | paste -sd+ | bc