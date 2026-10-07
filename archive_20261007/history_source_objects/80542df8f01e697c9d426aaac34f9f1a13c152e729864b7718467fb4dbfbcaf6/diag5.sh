#!/bin/bash
cd /root/autodl-tmp/kit
echo "== smoke v3 log =="; tail -4 out_smoke_v3.log 2>/dev/null
echo "== gens =="; grep -h "^gen " out_smoke_v3*.log 2>/dev/null | tail -2
echo "== workers =="; echo "dream=$(pgrep -fc dream_nas.py) cat=$(pgrep -fc cat_iron.py)"
echo "== best so far =="; bash top.sh 2>/dev/null | head -5
echo "== catboost =="; grep -h "RESULT\|MAE" cat_iron_s*.log 2>/dev/null | tail -3