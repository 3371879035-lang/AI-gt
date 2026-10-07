#!/bin/bash
cd /root/autodl-tmp/kit
echo "=== g_iron_12_v1 verify.json ==="
cat verified/g_iron_12_v1/verify.json 2>/dev/null || echo "(missing)"
echo "=== full log ==="
grep -h "VERIFY" verified/g_iron_12_v1.log 2>/dev/null
echo "=== exported tests ==="
ls -la verified/g_iron_12_v1/ 2>/dev/null | head