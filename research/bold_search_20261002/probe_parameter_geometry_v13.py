"""FIT-only diagnostic of actual parameter scales; no models are updated."""
import importlib
import pickle
import sys
import numpy as np
import torch
from common import ROOT,read,write,sha

phase=ROOT/'neighborhood_origin_v13'
if not (phase/'FEEDBACK_REVIEW.json').exists():raise RuntimeError('Reviewed actual models required')
sys.path.insert(0,str(phase/'snapshot'))
for name in ('risk_model','warm_model'):importlib.import_module(name)
rows=[]
for folder in sorted((phase/'results').glob('inner_S_*')):
    result=read(folder/'RESULT.json');job=read(phase/'jobs'/(result['id']+'.json'))
    model_hash=sha(folder/'model.pkl');data_hash=sha(job['data'])
    if model_hash!=result['model_sha256'] or data_hash!=result['data_sha256']:raise ValueError('Changed actual source')
    model=pickle.loads((folder/'model.pkl').read_bytes())
    with np.load(job['data'],allow_pickle=False) as bank:
        x=bank['fit_x'];y=bank['fit_y']
    raw=x[:,:22];encoded=[m.encode(raw) for m in model.models]
    d=model._delta(encoded)
    prediction=torch.tensor(x[:,23],dtype=torch.float64)+.25*d[:,6]-.25*d[:,0]+.5*d[:,:6].mean(1)
    loss=torch.mean(torch.abs(prediction-torch.tensor(y[:,1],dtype=torch.float64)))/float(y[:,1].mean())
    model.models.zero_grad();loss.backward()
    params=[(n,p) for n,p in model.models.named_parameters() if p.grad is not None]
    flatg=torch.cat([p.grad.detach().double().flatten() for _,p in params])
    flatw=torch.cat([p.detach().double().flatten() for _,p in params])
    scale=flatw.abs()+.01
    gn=torch.linalg.vector_norm(flatg);scaled_norm=torch.linalg.vector_norm(scale*flatg)
    sam=.05*flatg/gn;adaptive=.05*scale.square()*flatg/scaled_norm
    groups={};offset=0
    for name,p in params:
        size=p.numel();w=flatw[offset:offset+size];g=flatg[offset:offset+size]
        ds=sam[offset:offset+size];da=adaptive[offset:offset+size];offset+=size
        if any(s in name for s in ('fresh_','old_to_fresh','fresh_to_old')):group='new_field_states'
        elif 'median_head' in name:group='old_output_head'
        elif 'input_' in name or 'coordinate_weight' in name:group='old_input_encoding'
        else:group='old_hidden_transform'
        groups.setdefault(group,[]).append((w,g,ds,da))
    summaries=[]
    for name,parts in groups.items():
        w,g,ds,da=[torch.cat([part[j] for part in parts]) for j in range(4)]
        summaries.append(dict(group=name,parameters=len(w),parameter_RMS=float(w.square().mean().sqrt()),
            gradient_energy_fraction=float(g.square().sum()/gn.square()),
            SAM_median_abs_relative_delta=float((ds.abs()/(w.abs()+.01)).median()),
            adaptive_median_abs_relative_delta=float((da.abs()/(w.abs()+.01)).median()),
            SAM_parameter_delta_L2=float(torch.linalg.vector_norm(ds)),
            adaptive_parameter_delta_L2=float(torch.linalg.vector_norm(da))))
    if sha(folder/'model.pkl')!=model_hash or sha(job['data'])!=data_hash:raise ValueError('Diagnostic changed artifacts')
    rows.append(dict(job=result['id'],groups=summaries,FIT_loss=float(loss.detach()),
        SAM_vs_adaptive_direction_cosine=float(torch.dot(sam,adaptive)/(torch.linalg.vector_norm(sam)*torch.linalg.vector_norm(adaptive))),
        adaptive_normalized_radius=float(torch.linalg.vector_norm(adaptive/scale)),
        model_sha256=model_hash,data_sha256=data_hash,query_or_selection_targets_read=False))
write(ROOT/'PARAMETER_GEOMETRY_DIAGNOSTIC.json',dict(rows=rows,FIT_only=True,
    diagnostic_radius_fixed=.05,eta_fixed=.01,no_weights_updated=True,no_private_vectors_copied=True,
    not_proof_of_failure_cause=True,not_proof_of_scale_symmetry_for_GELU=True,
    original689_or_official_scores_not_read=True))
print(rows)
