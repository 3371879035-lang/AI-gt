"""Fit-only read-only B05 gradient decomposition; no optimizer or fitting."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import sys
import time
import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
sys.path.insert(0,str(ROOT))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_source(job):
    source = Path(job['source_directory'])/job['module']
    if sha(source)!=job['source_files'][job['module']]:
        raise ValueError('Frozen model source changed')
    spec = importlib.util.spec_from_file_location('_frozen_b05_auxiliary',source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def initial_model(module,job,entry,x,y,names):
    fit = np.asarray(entry['fit_idx'])
    query = np.asarray(entry['query_idx'])
    c = {**module.DEFAULTS,**job['config']}
    cps,sources,coef,provenance = module.load_verified({**c,'warm_entries':entry['entries'],
        'fit_idx':fit.tolist(),'query_idx':query.tolist()},x[fit],x[query],names)
    ci = names.index('spout_no')
    ni = [i for i in range(22) if i!=ci]
    center = x[fit][:,ni].mean(0)
    scale = np.maximum(x[fit][:,ni].std(0),1e-5)
    levels = np.unique(x[fit,ci])
    rate_center = float(np.log(np.median(y[fit,0]/y[fit,1])))
    return module.FullFunctionModel(c,names,job['seed'],cps,sources,coef,provenance,
                                    center,scale,levels,rate_center)


def gradient_stats(model,x,y,fit_idx,batches=4):
    model.net.eval()
    # Use the exact epoch1 fit permutation to include the initial minibatch
    # that actually drove these models, without any query labels.
    order = np.random.default_rng(model.seed).permutation(len(fit_idx))
    means = torch.tensor(y[fit_idx].mean(0),dtype=torch.float64)
    params = [(name,p) for name,p in model.net.named_parameters()
              if p.requires_grad and not name.startswith('rate.')]
    rate_params = [p for p in model.net.rate.parameters() if p.requires_grad]
    rows = []
    for batch in range(batches):
        ids = fit_idx[order[batch*128:(batch+1)*128]]
        if not len(ids):
            break
        q = x[ids]
        truth = torch.tensor(y[ids],dtype=torch.float64)
        t,r,trace = model.net(model.net.inputs(q),model.raw(q),model.rate_center)
        loss_time = (t-truth[:,1]).abs().mean()/means[1]
        loss_iron = (t*r-truth[:,0]).abs().mean()/means[0]
        gt = torch.autograd.grad(loss_time,[p for _,p in params],retain_graph=True,allow_unused=True)
        gi = torch.autograd.grad(loss_iron,[p for _,p in params],retain_graph=True,allow_unused=True)
        gr = torch.autograd.grad(loss_iron,rate_params,retain_graph=False,allow_unused=True)
        vt = torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for (_,p),g in zip(params,gt)])
        vi = torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for (_,p),g in zip(params,gi)])
        vr = torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p,g in zip(rate_params,gr)])
        dot = float((vt@vi).detach())
        nt,ni = float(vt.norm()),float(vi.norm())
        cosine = dot/max(nt*ni,1e-20)
        by_group = {}
        for group,prefixes in [('expert_bodies',('experts.',)),('message_paths',('project.','message.','lift.'))]:
            columns = [i for i,(name,_) in enumerate(params) if name.startswith(prefixes)]
            if group=='expert_bodies':
                columns = [i for i in columns if '.backbone.' in params[i][0]]
            if not columns:
                continue
            a = torch.cat([(torch.zeros_like(params[i][1]) if gt[i] is None else gt[i]).reshape(-1) for i in columns])
            b = torch.cat([(torch.zeros_like(params[i][1]) if gi[i] is None else gi[i]).reshape(-1) for i in columns])
            by_group[group] = dict(Time_gradient_norm=float(a.norm()),Iron_aux_gradient_norm=float(b.norm()),
                gradient_cosine=float((a@b)/(a.norm()*b.norm()).clamp_min(1e-20)))
        scalar_t = (t-truth[:,1]).sign()/means[1]
        scalar_i = (t*r-truth[:,0]).sign()*r/means[0]
        oppose = (scalar_t*scalar_i<0).double().mean()
        observed_ratio = truth[:,0]/truth[:,1]
        rows.append(dict(batch=batch,fit_rows=len(ids),Time_WMAPE=float(loss_time.detach()),
            auxiliary_product_Iron_WMAPE=float(loss_iron.detach()),
            loss_magnitude_ratio=float((loss_iron/loss_time).detach()),
            Time_body_gradient_norm=nt,auxiliary_Iron_body_gradient_norm=ni,
            auxiliary_to_primary_gradient_norm_ratio=ni/max(nt,1e-20),
            gradient_cosine=cosine,gradient_dot=dot,
            combined_gradient_Time_direction_multiplier=(nt*nt+dot)/max(nt*nt,1e-20),
            combined_gradient_reverses_primary_descent_direction=(nt*nt+dot)<0,
            row_level_Time_derivative_opposition_fraction=float(oppose),
            predicted_rate_mean=float(r.detach().mean()),
            predicted_rate_std=float(r.detach().std(unbiased=False)),
            observed_actual_fit_Iron_Time_ratio_std=float(observed_ratio.std(unbiased=False)),
            log_observed_rate_MAE=float((r.log()-observed_ratio.log()).abs().mean().detach()),
            rate_parameter_gradient_norm=float(vr.norm()),groups=by_group))
    return dict(batches=rows,mean_aux_to_Time_norm_ratio=float(np.mean([r['auxiliary_to_primary_gradient_norm_ratio'] for r in rows])),
        mean_gradient_cosine=float(np.mean([r['gradient_cosine'] for r in rows])),
        negative_cosine_batches=sum(r['gradient_cosine']<0 for r in rows),
        primary_direction_reversed_batches=sum(r['combined_gradient_reverses_primary_descent_direction'] for r in rows),
        no_query_targets=True,no_optimizer_created=True)


def main():
    tick = time.monotonic()
    torch.set_num_threads(1)
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as d:
        x,y,names = d['X'].astype(float),d['y'].astype(float),d['names'].tolist()
    observed = []
    for fold in ('dev0','dev1'):
        result_path = ROOT/'results'/('WARM_D4_JointIronSupervision_'+fold+'.json')
        job_path = ROOT/'jobs'/result_path.name
        result = json.loads(result_path.read_text('utf-8'))
        job = json.loads(job_path.read_text('utf-8'))
        module = load_source(job)
        manifest_path = ROOT/'data/warm_experts'/fold/'manifest.json'
        if sha(manifest_path)!=result['warm_manifest_sha256']:
            raise ValueError('Stage manifest changed')
        manifest = json.loads(manifest_path.read_text('utf-8'))
        state_path = Path(result['model_path'])
        if sha(state_path)!=result['model_sha256']:
            raise ValueError('Chosen checkpoint changed')
        initial = initial_model(module,job,manifest['selection'],x,y,names)
        fit = np.asarray(manifest['selection']['fit_idx'])
        selection_initial = gradient_stats(initial,x,y,fit)
        refit_initial = initial_model(module,job,manifest['refit'],x,y,names)
        fit_refit = np.asarray(manifest['refit']['fit_idx'])
        refit_initial_diag = gradient_stats(refit_initial,x,y,fit_refit)
        final = module.FullFunctionModel.load(state_path)
        chosen = gradient_stats(final,x,y,fit_refit)
        curve_path = Path(result['curves_path'])
        curves = json.loads(curve_path.read_text('utf-8'))
        observed.append(dict(fold=fold,source_hash=job['source_hash'],source_files=job['source_files'],
            result_sha256=sha(result_path),model_sha256=sha(state_path),curves_sha256=sha(curve_path),
            selected_epoch=result['selected_settings']['epochs'],
            selection_first=curves['selection'][0],selection_last=curves['selection'][-1],
            selection_initial_gradient=selection_initial,
            refit_initial_gradient=refit_initial_diag,chosen_refit_gradient=chosen))
    value = dict(time=datetime.now(timezone.utc).isoformat(),seconds=time.monotonic()-tick,
        observed=observed,training_started=False,query_labels_used_for_gradients=False,
        method='Exact loss component autograd on original epoch1 permutation, first four minibatches; gradients on all trainable Time/body/message parameters excluding rate parameters, plus separate rate gradients. Source and stage states hash-bound. No fitting or optimizer.',
        interpretation_pending=True)
    (OUT/'GRADIENT_EVIDENCE.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps(dict(seconds=value['seconds'],
        summaries=[dict(fold=r['fold'],initial=r['selection_initial_gradient'],chosen=r['chosen_refit_gradient'])
                   for r in observed]),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
