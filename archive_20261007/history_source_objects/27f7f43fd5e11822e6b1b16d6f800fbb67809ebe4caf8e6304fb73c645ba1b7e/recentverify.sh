#!/bin/bash
cd /root/autodl-tmp/kit
for t in c_iron_5_v3 g_iron_13_v2 g_iron_4_v3; do
  echo "=== $t ==="
  grep -h "VERIFY" verified/$t.log 2>/dev/null
done
echo "=== newest 3 verify dirs by time ==="
ls -lt --time-style=+%H:%M -d verified/*/ 2>/dev/null | head -4 | awk '{print $6,$7}'