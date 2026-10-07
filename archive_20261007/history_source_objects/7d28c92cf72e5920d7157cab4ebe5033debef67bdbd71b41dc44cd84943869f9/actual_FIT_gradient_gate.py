"""Actual lawful FIT initial gradient check only; no optimizer construction."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json,hashlib
import numpy as np
import torch
from association_model import create,configs
from column_runtime import state_hash
P=Path(__file__).resolve().parent;O=P.parent/'representation_recovery_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    s=json.loads((O/'SESSION.json').read_text(encoding='utf-8'));rows=[]
    for fold in ('dev0','dev1','dev2'):
        plan=s['plans'][fold];assert sha(plan['blind_inner'])==plan['blind_inner_sha256']
        d=dict(np.load(plan['blind_inner'],allow_pickle=False));assert set(d)=={'fit_x','fit_y','fit_ids','query_x','query_ids'}
        a=create(configs()[0]);b=create(configs()[1]);a.bind_ids(d['fit_ids'],d['query_ids']);b.bind_ids(d['fit_ids'],d['query_ids'])
        a.initialize(d['fit_x'],d['fit_y'],s['seed']);b.initialize(d['fit_x'],d['fit_y'],s['seed']);a.net.train();b.net.train()
        before=state_hash(a.net.state_dict());assert before==state_hash(b.net.state_dict())
        q=np.arange(32);support=np.arange(32,128);la,*_=a.paired_episode(q,support,1);lb,*_=b.paired_episode(q,support,1)
        ga=torch.autograd.grad(la,tuple(a.net.parameters()),allow_unused=True);gb=torch.autograd.grad(lb,tuple(b.net.parameters()),allow_unused=True)
        assert all((x is None)==(y is None) for x,y in zip(ga,gb))
        aa=torch.cat([x.reshape(-1) for x in ga if x is not None]);bb=torch.cat([x.reshape(-1) for x in gb if x is not None]);extra=bb-aa
        assert torch.isfinite(extra).all() and extra.norm()>0
        assert before==state_hash(a.net.state_dict())==state_hash(b.net.state_dict())
        rows.append(dict(fold=fold,data_sha256=plan['blind_inner_sha256'],same_initial_parameter_sha256=before,
            ordinary_primary_gradient_norm=float(aa.norm()),margin_extra_gradient_norm=float(extra.norm()),
            margin_extra_vs_primary_gradient_ratio=float(extra.norm()/aa.norm()),
            correct_and_margin_objective_values=[float(la.detach()),float(lb.detach())],
            margin_gradient_nonzero_and_finite=True,model_tensors_unchanged=True,FIT_query_support_disjoint=True,
            diagnostic_episode_scope='Fixed first32 sorted FIT queries and next96 sorted FIT supports; no external query targets'))
    receipt=dict(passed=True,actual_folds=3,optimizer_constructed=False,optimizer_updates=0,query_truth_or_outer_truth_read=False,
        source_hashes={n:sha(P/n) for n in ('association_model.py','recovery_model.py','deep_model.py','column_runtime.py','common.py')},
        checked_initial_margin_gradient_not_general_training_sufficiency=True,checks=rows)
    (P/'ACTUAL_FIT_GRADIENT_GATE.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(receipt,ensure_ascii=False))
if __name__=='__main__':main()
