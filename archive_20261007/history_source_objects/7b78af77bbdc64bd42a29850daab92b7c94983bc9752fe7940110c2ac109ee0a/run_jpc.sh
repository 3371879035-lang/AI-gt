#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' joint_pc.py run_jpc.py
timeout 280 /root/miniconda3/bin/python -u run_jpc.py 2>&1 | tail -12