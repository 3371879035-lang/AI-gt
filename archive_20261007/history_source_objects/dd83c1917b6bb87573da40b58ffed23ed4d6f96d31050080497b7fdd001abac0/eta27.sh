#!/bin/bash
cd /root/autodl-tmp/kit
for f in 0 1 2; do echo "== nf_ftt8_$f.log =="; cat nf_ftt8_$f.log 2>/dev/null | tail -5; done
echo; echo "== ftt8_full logs =="; for i in 0 1 2 3; do echo "-- $i: $(tail -1 nf_ftt8full_$i.log 2>/dev/null)"; done
echo; pgrep -fa "ftt8*" | cut -c1-80