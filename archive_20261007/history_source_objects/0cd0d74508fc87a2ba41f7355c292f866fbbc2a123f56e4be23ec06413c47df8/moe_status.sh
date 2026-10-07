#!/bin/bash
cd /root/autodl-tmp/kit
echo "--- moe log (full tail)"; tail -8 dreamed_moe.log 2>/dev/null
echo "--- moe procs: $(pgrep -fc dreamed_structs.py)"
echo "--- boost log"; tail -3 dreamed_boost.log 2>/dev/null