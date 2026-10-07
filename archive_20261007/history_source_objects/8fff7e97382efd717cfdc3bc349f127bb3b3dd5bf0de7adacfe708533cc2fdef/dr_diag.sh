#!/bin/bash
cd /root/autodl-tmp/kit
echo "dr workers alive: $(pgrep -fc 'out dr_')"
echo "--- dr log sizes"; ls -la dr_*.log 2>/dev/null | awk '{print $5,$9}' | head -6
echo "--- one dr log head"; head -5 dr_iron_0.log 2>/dev/null
echo "--- seedcfgs present: $(ls dr_*.seedcfg 2>/dev/null | wc -l)"
echo "--- any traceback?"; grep -l Traceback dr_*.log 2>/dev/null | head -3