#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' transformer.py newspaces.py
for cfg in '{"d":96,"layers":3,"epochs":300}' '{"d":192,"layers":4,"epochs":500}'; do
  nohup setsid /root/miniconda3/bin/python -u transformer.py "$cfg" > "transformer_$(echo $cfg|md5sum|cut -c1-6).log" 2>&1 < /dev/null &
done
nohup setsid /root/miniconda3/bin/python -u newspaces.py > newspaces.log 2>&1 < /dev/null &
sleep 60; ls -la transformer_*.log newspaces.log 2>/dev/null | awk '{print $5,$9}'