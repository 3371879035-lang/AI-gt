"""Actual-fold raw control identity before independently freezing this stage."""
from pathlib import Path
import numpy as np
import torch
from common import ROOT,read,write
from local_context_model import LocalModel,optimize as old_optimize
from channel_context_model import ChannelModel,optimize
ready=read(ROOT.parent/'gauge_signature_cache_v16/READY.json');checks=[]
for f in ready['folds']:
    with np.load(f['data'],allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
    training={k:v for k,v in d.items() if k.startswith(('fit_','aug_','e0_','e1_','e2_')) or k in ('episode_count','signature_names')}
    a=LocalModel(dict(family='table_product',target='residual',pc=True),training,20261001)
    b=ChannelModel(dict(family='table_product',target='residual',view='raw'),training,20261001)
    old_optimize(a,10,seed=20261001);optimize(b,10,seed=20261001)
    for k,v in a.net.state_dict().items():torch.testing.assert_close(v,b.net.state_dict()[k],rtol=0,atol=0)
    p=a.correction(d['query_x'],d['query_parent'],d['query_parts'])
    q=b.correction(d['query_x'],d['query_parent'],d['query_parts'],signature=d['query_signature'])
    np.testing.assert_array_equal(p,q)
    checks.append(dict(fold=f['fold'],exact_weights=True,exact_prediction=True,steps=10,rows=len(q)))
write(ROOT/'ENGINEERING_CHECKS.json',dict(unit_checks_passed=5,actual_control_checks=checks,pre_freeze_pc_schema_error_repaired=True,no_actual_training_launched_before_repair=True,scientific_gain_not_established=True))
print(checks)
