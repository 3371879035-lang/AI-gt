#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' newspaces.py
setsid nohup /root/miniconda3/bin/python -u newspaces.py > newspaces.log 2>&1 < /dev/null &
sleep 200; tail -12 newspaces.log