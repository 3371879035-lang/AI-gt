#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' run_jpc2.py
declare -a CFGS=(
 '{"origin":"parent","dim":64,"heads":4,"steps":3,"lr":0.002,"max_epochs":150}' A
 '{"origin":"parent","dim":128,"heads":8,"steps":4,"lr":0.001,"max_epochs":200,"parent_context":true}' B
 '{"origin":"independent","dim":64,"heads":4,"steps":3,"lr":0.002,"max_epochs":150}' C
 '{"origin":"parent","dim":32,"heads":4,"steps":2,"lr":0.005,"max_epochs":120,"weight_decay":0.001}' D
)
for i in 0 2 4 6; do
  cfg=${CFGS[$i]}; tag=${CFGS[$((i+1))]}
  setsid nohup /root/miniconda3/bin/python -u run_jpc2.py "$cfg" "$tag" > jpc_$tag.log 2>&1 < /dev/null &
done
sleep 170; for t in A B C D; do echo "--- $t"; tail -3 jpc_$t.log 2>/dev/null; done