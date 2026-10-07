# calibrated_blend_v22

New decision family: a bounded residual and a direct-log candidate are trained
on fit-A; fit-B then learns per-target convex simplex weights over parent,
residual, and direct candidates. The parent weight can dominate, which tests
whether fixed residual scaling was the failure mechanism.

The current parent capsule is non-nested, so outputs are diagnostic only until
nested OOF is rebuilt. GPU run:
`python train_gpu.py --caps <caps> --dev 0 --fold 0 --out runs/dev0_fold0 --epochs 60 --cal-steps 200 --device cuda`.
