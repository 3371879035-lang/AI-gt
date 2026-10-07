#!/bin/bash
cd /root/autodl-tmp/kit
echo "=== cat_iron_s0.log tail ==="; tail -6 cat_iron_s0.log 2>/dev/null
echo "=== cat_iron dir ==="; ls -la cat_iron 2>&1 | head -5
echo "=== g_iron_1.log tail ==="; tail -4 g_iron_1.log 2>/dev/null
echo "=== c_iron_2.log tail ==="; tail -4 c_iron_2.log 2>/dev/null
echo "=== log sizes ==="; ls -la g_iron_1.log c_iron_2.log 2>/dev/null | awk '{print $5,$9}'