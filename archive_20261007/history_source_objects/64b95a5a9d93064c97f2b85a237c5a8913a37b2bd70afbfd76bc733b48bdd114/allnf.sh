#!/bin/bash
cd /root/autodl-tmp/kit
for f in nf_ftt.log nf_tabm.log nf_quant.log krr.log transformer_8a97da.log transformer_c4484c.log; do
  echo "=== $f ($(stat -c%s $f 2>/dev/null) bytes)"
  tail -5 "$f" 2>/dev/null
done
echo "=== running now ==="
echo "nf procs: $(pgrep -fc newfuncs.py) | krr: $(pgrep -fc krr.py) | transformer: $(pgrep -fc transformer.py)"