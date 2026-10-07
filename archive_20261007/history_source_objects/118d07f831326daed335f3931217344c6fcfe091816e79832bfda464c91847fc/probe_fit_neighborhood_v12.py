"""One fixed-radius FIT-only diagnostic; never another outer selection test."""
import hashlib
import pickle
import sys
import numpy as np
import torch
from common import ROOT,read,write,sha,offline

phase=ROOT/'function_origin_v12'
if not (phase/'FEEDBACK_REVIEW.json').exists():raise RuntimeError('Complete actual review required')
sys.path.insert(0,str(phase/'snapshot'))
import warm_model
offline()
rho=.05
rows=[]
for path in sorted((phase/'results').glob('inner_N_*/RESULT.json')):
    result=read(path);job=read(phase/'jobs'/(result['id']+'.json'))
    if sha(path.parent/'model.pkl')!=result['model_sha256'] or sha(job['data'])!=job['data_sha256']:
        raise ValueError('Source-bound artifact changed')
    model=pickle.loads((path.parent/'model.pkl').read_bytes())
    # Only the FIT entries are read; no selection/query arrays or truth are used.
    with np.load(job['data'],allow_pickle=False) as data:
        x=data['fit_x'];y=data['fit_y'][:,1]
    z=[m.encode(x[:,:22]) for m in model.models]
    base=torch.tensor(x[:,23],dtype=torch.float64);target=torch.tensor(y,dtype=torch.float64)
    def loss():
        d=model._delta(z)
        p=base+.25*d[:,6]-.25*d[:,0]+.5*d[:,:6].mean(1)
        return torch.mean(torch.abs(p-target))/float(y.mean())
    state={n:v.detach().clone() for n,v in model.models.state_dict().items()}
    before=loss();model.models.zero_grad();before.backward()
    active=[p for p in model.models.parameters() if p.grad is not None]
    norm=torch.sqrt(sum(p.grad.detach().square().sum() for p in active))
    with torch.no_grad():
        for p in active:p.add_(p.grad*(rho/(float(norm)+1e-12)))
        after=float(loss())
        for n,v in model.models.state_dict().items():v.copy_(state[n])
    if not all(torch.equal(v,state[n]) for n,v in model.models.state_dict().items()):
        raise ValueError('Diagnostic failed exact state restoration')
    restored=float(loss().detach())
    if restored!=float(before.detach()):raise ValueError('FIT function not restored')
    rows.append(dict(job=result['id'],selected_epoch=result['steps'],kind=result['config']['kind'],
        saved_model_sha256=result['model_sha256'],rho=rho,unperturbed_FIT_normalized_MAE=float(before.detach()),
        one_gradient_neighbor_FIT_normalized_MAE=after,neighbor_loss_increase=after-float(before.detach()),
        gradient_L2_norm=float(norm),active_parameter_tensors=len(active),state_restore_exact=True))
write(ROOT/'FINITE_FIT_NEIGHBOR_DIAGNOSTIC.json',dict(rows=rows,rho_fixed_before_probing=.05,
    query_or_selection_arrays_not_read=True,original_689_not_read=True,model_artifacts_unchanged=True,
    not_true_max_neighborhood_loss=True,not_proven_cause_of_generalization_gap=True,
    not_optimizer_or_policy_reward=True,official_score_used=False))
print(rows)
