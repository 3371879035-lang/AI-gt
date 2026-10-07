"""Independently re-evaluate OOF coefficients, lineage, and external-fold scores."""
import importlib.util
from pathlib import Path
import numpy as np
import sys
import shutil
H=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('_summary',H/'summarize.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
N=m.WORK/'structural_dream_20260927_r19b_oof_mix'
s=importlib.util.spec_from_file_location('_r19b',N/'neural.py');n=importlib.util.module_from_spec(s);s.loader.exec_module(n)

def main():
    exe=m.read(H/'runs/r19b/EXECUTION.json')
    if exe['status']!='completed':raise ValueError('Wait for completed execution')
    for path,h in exe['input_sha256'].items():
        if m.sha(m.REPO/path)!=h:raise ValueError('Input hash differs')
    sys.path.insert(0,str(m.WORK/'v20y_final_20260926'));import core
    d=core.read_train(m.WORK/'v20y_final_20260926/data');rows=[];ys=[];bases=[];candidates=[];receipts={}
    for fold in ('dev0','dev1'):
        run=N/'runs'/fold;p=m.read(run/'PROTOCOL.json');b=m.read(run/'BATCH.json');raw={};records={}
        for j in b['jobs']:
            out=run/'jobs'/j['id'];z=m.read(out/'result.json');a=np.load(out/'prediction.npz')
            if z['status']!='completed' or z['proposal']!=j or m.sha(out/'prediction.npz')!=z['prediction_sha256']:raise ValueError('Result identity changed')
            if a['train'].tolist()!=p['fold']['train'] or a['valid'].tolist()!=p['fold']['valid']:raise ValueError('Rows differ')
            raw[j['id']]={k:a[k].copy() for k in a.files};records[j['id']]=z
            receipts[str((out/'prediction.npz').relative_to(m.REPO))]=m.sha(out/'prediction.npz')
            dest=H/'evidence/r19b'/fold/'jobs'/j['id'];dest.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(out/'result.json',dest/'result.json');shutil.copyfile(out/'prediction.npz',dest/'prediction.npz')
        tr,va=np.array(p['fold']['train']),np.array(p['fold']['valid']);y=d.iloc[va][n.TARGETS].to_numpy(float)
        cache=np.load(p['fold']['path']);mdv2=cache['pred']
        if cache['train'].tolist()!=tr.tolist() or cache['valid'].tolist()!=va.tolist():raise ValueError('MDV2 rows differ')
        base=m.strong(mdv2,np.mean([raw[f'champion_expert_{seed}']['raw'] for seed in (260927,260928)],0))
        control=raw['fresh_iron_control']['raw'];mix=raw['iron_oof_mix'];meta=records['iron_oof_mix']['learner']
        # Historical text-rounding can cause subnanounit baseline differences; record rather than hide.
        difference=float(np.max(np.abs(control[:,0]-mdv2[:,0])))
        if difference>1e-8 or not np.array_equal(control,mix['baseline_predictions']):raise ValueError('Fresh baseline replay differs')
        seen=[]
        for part in meta['oof_parts']:
            fit,hold=part['train'],part['valid']
            if set(fit)&set(hold) or set(fit)|set(hold)!=set(range(len(tr))):raise ValueError('Invalid inner OOF partition')
            seen.extend(hold)
        if sorted(seen)!=list(range(len(tr))):raise ValueError('OOF coverage differs')
        alpha=n.weight(d.iloc[tr].tap_iron.to_numpy(),mix['oof_baseline'][:,0],mix['oof_candidate'][:,0])
        if alpha!=meta['alpha']:raise ValueError('OOF coefficient differs')
        expected=(1-alpha)*control[:,0]+alpha*mix['candidate_predictions'][:,0]
        np.testing.assert_array_equal(expected,mix['raw'][:,0])
        # The full-data tree inside this pipeline must equal the prior identical-seed independent root.
        old=m.WORK/'structural_dream_20260927_r17_roots/runs'/fold/'jobs'
        prev=np.mean([np.load(old/f'tree_separate_{seed}'/'prediction.npz')['raw'] for seed in (260927,260928)],0)
        np.testing.assert_array_equal(prev,mix['candidate_predictions'])
        pred=base.copy();pred[:,0]=mix['raw'][:,0]
        bscore=m.metric(y,base);pscore=m.metric(y,pred)
        rows.append(dict(fold=fold,alpha=alpha,baseline=bscore,candidate=pscore,delta=pscore['score']-bscore['score'],
            fresh_baseline_max_abs_difference=difference,oof_baseline_mae=meta['oof_baseline_loss'],oof_calibrated_mae=meta['oof_alpha_loss'],
            baseline_pipeline_fits=meta['baseline_pipeline_fits'],tree_pipeline_fits=meta['tree_pipeline_fits']))
        ys.append(y);bases.append(base);candidates.append(pred)
        for name in ('BATCH.json','PROTOCOL.json','FEEDBACK.json'):m.write(H/'evidence/r19b'/fold/name,m.read(run/name))
    y=np.concatenate(ys);base=m.metric(y,np.concatenate(bases));candidate=m.metric(y,np.concatenate(candidates))
    samples=sum([m.read(p) for p in (H/'runs/r19b/scheduler/resource_samples').glob('*.json')],[])
    report=dict(rows=rows,baseline=base,candidate=candidate,delta=candidate['score']-base['score'],
        resources=dict(peak_active=max(len(v['active']) for v in samples),min_available_gib=min(v['resources']['available_gib'] for v in samples)),
        prediction_sha256=receipts,limitations='Branch selected using reused outer diagnostics; weights trained only on inner OOF. These folds are not fresh confirmation. Composite baseline fit counts are not primitive model counts.')
    m.write(H/'R19B_RESULTS.json',report)
    for name in ('PLAN.json','EXECUTION.json'):m.write(H/'evidence/r19b'/name,m.read(H/'runs/r19b'/name))
    import json;print(json.dumps(report,indent=2))

if __name__=='__main__':main()
