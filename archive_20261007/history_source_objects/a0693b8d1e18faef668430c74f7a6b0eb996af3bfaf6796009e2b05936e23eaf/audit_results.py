"""Reconstruct frozen deployment recipes; pool disjoint development rows."""
import json
import sys
import numpy as np
import research as r


def main():
    sys.path.insert(0,str(r.DATA.parent));import core
    all_y=core.read_train(r.DATA)[['tap_iron','tap_time_len']].to_numpy(float)
    truth=[];baselines=[];predictions={};curves={};folds=[];indices=[]
    for fold in ('dev0','dev1','dev2'):
        path=r.HERE/'runs'/fold;p=r.read(path/'PROTOCOL.json');batch=r.read(path/'BATCH.json')
        r.verify_hashes(p['inputs']);r.verify_hashes(batch['source_hashes'])
        valid=p['fold']['valid'];y=all_y[valid];indices+=valid;truth.append(y)
        with np.load(p['fold']['path']) as z:mdv2=z['pred'].copy()
        raw={}
        for job in batch['jobs']:
            result=r.read(path/'jobs'/job['id']/'result.json')
            raw[job['id']]=r.verify_result(job,result,p,path/'jobs'/job['id']/'prediction.npz')
            if job.get('kind')!='reference':
                m=result['learner']
                curves[fold+'/'+job['id']]=dict(selected_epochs=m['selected_epochs'],
                    parameters=m['trainable_parameters'],inner_curve=m['inner']['curve'],final_curve=m['curve'],
                    active_target_diagnostics=result['active_target_diagnostics'])
        base=mdv2.copy()
        base[:,1]=.5*mdv2[:,1]+.5*np.mean([raw[f'champion_expert_{s}'] for s in p['baseline_expert_seeds']],axis=0)[:,1]
        baselines.append(base);fp={}
        for ident,values in raw.items():
            if ident.startswith('E_'):fp[ident]=r.deploy(values,base,mdv2,'time')
        for kind in ('product','product_augmented'):
            fp['E_'+kind+'_two_seed']=np.mean([fp[f'E_{kind}_s{s}'] for s in (260927,260928)],axis=0)
        for ident,values in fp.items():predictions.setdefault(ident,[]).append(values)
        folds.append(dict(fold=fold,baseline=r.metric(y,base),rows={i:r.metric(y,v) for i,v in fp.items()}))
        for name in ('BATCH.json','PROTOCOL.json','FEEDBACK.json'):
            target=r.HERE/'evidence'/fold/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((path/name).read_bytes())
    assert len(indices)==len(set(indices))==2065
    y=np.concatenate(truth);base=np.concatenate(baselines);bm=r.metric(y,base)
    rows=[]
    for ident,arrays in predictions.items():
        m=r.metric(y,np.concatenate(arrays));suffix='two_seed' if ident.endswith('two_seed') else ident.rsplit('_',1)[1]
        control=r.metric(y,np.concatenate(predictions['E_product_'+suffix]))
        rows.append(dict(id=ident,metrics=m,delta=m['score']-bm['score'],control_delta=m['score']-control['score'],
            fold_deltas=[f['rows'][ident]['score']-f['baseline']['score'] for f in folds]))
    path=r.HERE/'runs/scheduler';state=r.read(path/'STATE.json');events=r.read(path/'EVENTS.json')
    samples=[s for file in (path/'resource_samples').glob('*.json') for s in r.read(file)]
    report=dict(baseline=bm,rows=rows,folds=folds,official_best=96.5011,
        evidence='Repeated historical development data; two candidate seeds. No new confirmation or official evaluation.',
        scheduler=dict(status=state['status'],counts=state['counts'],peak_workers=max(e.get('concurrent_workers',0) for e in events),
            seconds=state['updated_at']-state['started_at'],minimum_available_gib=min(s['resources']['available_gib'] for s in samples),
            peak_own_rss_gib=max(s['resources']['own_rss_gib'] for s in samples),max_workers=state['policy']['max_workers']))
    r.write(r.HERE/'POOLED_REVIEW.json',report);r.write(r.HERE/'CURVES.json',curves)
    plot(curves)
    print(json.dumps(dict(baseline=bm,rows=rows,scheduler=report['scheduler']),indent=2))


def plot(curves):
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    for i,seed in enumerate((260927,260928)):
        for j,fold in enumerate(('dev0','dev1','dev2')):
            ax=axes[i,j]
            for kind,color in (('product','C0'),('product_augmented','C1')):
                m=curves[f'{fold}/E_{kind}_s{seed}'];c=m['inner_curve']
                # Omit early large losses visually so the late generalization
                # behavior is visible. Complete epoch-zero curves stay in JSON.
                c=[v for v in c if v['epoch']>=50]
                ax.plot([v['epoch'] for v in c],[v['inner_stop_normalized_mae'] for v in c],color=color,label=kind)
                ax.plot([v['epoch'] for v in c],[v['train_normalized_mae'] for v in c],color=color,ls='--',alpha=.5)
                ax.axvline(m['selected_epochs'],color=color,ls=':',alpha=.5)
            ax.set_title(f'{fold}, seed {seed}');ax.set_xlabel('Epoch');ax.set_ylabel('Normalized MAE');ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.savefig(r.HERE/'training_curves.png',dpi=140);plt.close(fig)


if __name__=='__main__':main()
