"""Read completed pilots and fit-only gradient conflicts; never fit a model."""
import hashlib
import json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import torch
import attention_equilibrium_pc as pc
from model_common import threads

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metric(y,p):
    w = np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return dict(wmape=w.tolist(),score=float(100.-50.*w.sum()))


def summarize_curve(curve):
    epochs = [r for r in curve if 'epoch' in r]
    checkpoint = [r['chosen_checkpoint_mechanism'] for r in curve if 'chosen_checkpoint_mechanism' in r]
    return dict(first=epochs[0] if epochs else None,last=epochs[-1] if epochs else None,
        chosen_checkpoint=checkpoint[-1] if checkpoint else None,
        selected_min=min([r['selection_wmape'] for r in epochs if 'selection_wmape' in r],default=None))


def pc_readonly_diagnostics(item,x,y,indices):
    threads()
    path = Path(item['model_path'])
    if sha(path) != item['model_sha256']:
        raise ValueError('Stored model artifact changed')
    model = pc.AttentionEquilibriumModel.load(path)
    model.net.eval()
    ix = indices['train_idx'][:512]
    tx = torch.from_numpy(model.prep.transform(x[ix]))
    ty = torch.from_numpy(y[ix].astype('float32'))
    denominator = torch.from_numpy(y[indices['train_idx']].mean(0).astype('float32'))
    params = [p for name,p in model.net.named_parameters()
              if name.startswith(('maps.','category.','blocks.','anchor.','precision.'))]
    conflicts = []
    for start in range(0,len(tx),128):
        p,_ = model.net(tx[start:start+128])
        risks = ((model.physical_tensor(p)-ty[start:start+128]).abs()/denominator).mean(0)
        vectors = []
        for target in range(2):
            g = torch.autograd.grad(risks[target],params,retain_graph=True,allow_unused=True)
            vectors.append(torch.cat([(torch.zeros_like(v) if grad is None else grad).reshape(-1)
                                       for v,grad in zip(params,g)]))
        a,b = vectors
        cosine = float((a@b/(a.norm()*b.norm()).clamp_min(1e-12)).detach())
        conflicts.append(dict(batch=start//128,encoder_gradient_cosine=cosine,
            Iron_encoder_gradient_norm=float(a.norm()),Time_encoder_gradient_norm=float(b.norm()),
            fit_risk=risks.detach().tolist()))
    va = indices['valid_idx']
    encoded = torch.from_numpy(model.prep.transform(x[va]))
    predictions = dict(exact=[],feedforward_same_checkpoint=[],coupling_cut_same_checkpoint=[])
    with torch.no_grad():
        for start in range(0,len(encoded),128):
            p,t = model.net(encoded[start:start+128],force_joint=True)
            predictions['exact'].append(model.physical_tensor(p).numpy())
            init = model.net.initial(t['a'])[:,-2:]
            predictions['feedforward_same_checkpoint'].append(model.physical_tensor(init).numpy())
            h = t['H'].clone()
            h[:,:-2,-2:] = 0.
            h[:,-2:,:-2] = 0.
            separated = model.net.solve_free(h,t['b'])[:,-2:]
            predictions['coupling_cut_same_checkpoint'].append(model.physical_tensor(separated).numpy())
    predictions = {k:np.concatenate(v) for k,v in predictions.items()}
    return dict(fit_only_encoder_gradient_conflicts=conflicts,
        negative_cosine_batches=sum(r['encoder_gradient_cosine']<0 for r in conflicts),
        batches=len(conflicts),
        average_gradient_cosine=float(np.mean([r['encoder_gradient_cosine'] for r in conflicts])),
        same_checkpoint_outer_diagnostics={k:metric(y[va],p) for k,p in predictions.items()},
        outer_diagnostics_not_used_for_variant_selection=True,
        no_optimizer_step=True,model_artifact_sha256=sha(path))


def main():
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as data:
        x,y = data['X'].astype(float),data['y'].astype(float)
    observed = []
    for path in sorted((ROOT/'results').glob('MECH_*.json')):
        item = json.loads(path.read_text('utf-8'))
        curve = json.loads(Path(item['curves_path']).read_text('utf-8'))
        row = dict(job_id=item['job_id'],result_sha256=sha(path),
            source_hash=item['source_hash'],fold=item['fold'],
            metrics=item['metrics'],train_metrics=item['train_metrics'],
            selected_epoch=item['selected_settings']['epochs'],
            parent_delta=item['score_delta_vs_same_local_parent'],
            curves={k:summarize_curve(curve[k]) for k in ('selection','refit')})
        if item['module']=='attention_equilibrium_pc.py' and item['config']['use_joint']:
            with np.load(ROOT/'data/parents_w07'/item['fold']/'predictions.npz',allow_pickle=False) as pp:
                indices = {k:pp[k] for k in ('train_idx','valid_idx')}
            row['read_only_diagnostics'] = pc_readonly_diagnostics(item,x,y,indices)
        observed.append(row)
    comparisons = []
    for fold in ('dev0','dev1'):
        for active,control in [('MECH_A1_AttentionExactJointPC','MECH_A0_AttentionNoInference'),
                               ('MECH_B1_LocalAffineTrueDifference','MECH_B0_LocalAffinePointRisk')]:
            a = next((r for r in observed if r['job_id']==active+'_'+fold),None)
            b = next((r for r in observed if r['job_id']==control+'_'+fold),None)
            if a and b:
                comparisons.append(dict(fold=fold,active=active,control=control,
                    score_delta_vs_exact_control=a['metrics']['score']-b['metrics']['score'],
                    Iron_WMAPE_delta=a['metrics']['wmape_iron']-b['metrics']['wmape_iron'],
                    Time_WMAPE_delta=a['metrics']['wmape_time']-b['metrics']['wmape_time']))
    value = dict(time=datetime.now(timezone.utc).isoformat(),observed=observed,
                 matched_comparisons=comparisons,training_launched=False)
    (OUT/'PILOT_CAUSAL_DIAGNOSTICS.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n','utf-8')
    compact = dict(comparisons=comparisons,
        pc_diagnostics=[dict(job_id=r['job_id'],details=r['read_only_diagnostics']) for r in observed if 'read_only_diagnostics' in r])
    print(json.dumps(compact,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
