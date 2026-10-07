import sys
sys.path.insert(0, r'D:\\AI+钢铁\\research\\gpu_breakthrough_20261003')
import remote
root='/home/ubuntu/ai_gt_gpu_20261003/staged_operator_20261004_v4/oof_phase_v1'
cmd=f'''cd {root} && rm -f strict_v1/LAUNCH.log &&
for f in 0 1 2; do for a in learned_L500 fixed_product_Lpairs fixed_spline_residual_Lpairs; do
mkdir -p strict_v1/fold$f/$a;
/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -X utf8 -B oof_strict_phase.py --mode train --phase {root}/strict_v1 --fold $f --arm $a --runtime-dir {root}/runtime --genotype {root}/strict_v1/genotypes/$a.json --output {root}/strict_v1/fold$f/$a --steps 500 > strict_v1/fold$f/$a/STDOUT.log 2> strict_v1/fold$f/$a/STDERR.log & echo $f,$a,$! >> strict_v1/LAUNCH.log;
done; done; echo launched'''
remote.run(cmd,timeout=60)
