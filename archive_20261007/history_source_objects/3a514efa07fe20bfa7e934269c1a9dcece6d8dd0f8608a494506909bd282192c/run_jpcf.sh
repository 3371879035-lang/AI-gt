#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' jpc_fixed.py
declare -a C=( '{"dim":64,"heads":4,"steps":3,"lr":0.002,"epochs_fixed":40}' e40
 '{"dim":64,"heads":4,"steps":3,"lr":0.002,"epochs_fixed":120}' e120
 '{"dim":128,"heads":8,"steps":4,"lr":0.001,"epochs_fixed":80,"parent_context":true}' e80pc
 '{"dim":32,"heads":4,"steps":2,"lr":0.005,"epochs_fixed":60,"weight_decay":0.001}' e60
 '{"dim":96,"heads":6,"steps":3,"lr":0.001,"epochs_fixed":200,"batch_size":64}' e200
 '{"dim":64,"heads":4,"steps":1,"lr":0.003,"epochs_fixed":80}' e80s1 )
for i in 0 2 4 6 8 10; do
  cfg=${C[$i]}; tag=${C[$((i+1))]}
  OMP_NUM_THREADS=2 setsid nohup /root/miniconda3/bin/python -u jpc_fixed.py "$cfg" "$tag" > jpcf_$tag.log 2>&1 < /dev/null &
done
sleep 200; for t in e40 e120 e80pc e60 e200 e80s1; do echo "--- $t"; tail -3 jpcf_$t.log 2>/dev/null; done