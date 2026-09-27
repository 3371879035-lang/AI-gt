"""Post-training audit of the 2x2 matched-seed structural experiment."""
import sys,json
import numpy as np
import research as r
KINDS=['product_frozen','product_augmented_frozen','product_joint','product_augmented_joint']
SEEDS=[260927,260928]
FOLDS=['dev0','dev1','dev2']

def main():
    sys.path.insert(0,str(r.DATA.parent));import core
    all_y=core.read_train(r.DATA)[['tap_iron','tap_time_len']].to_numpy(float)
    truth=[];refs=[];predictions={};folds=[];curves={};indices=[];main_predictions={}
    for fold in FOLDS:
        path=r.HERE/'runs'/fold;p=r.read(path/'PROTOCOL.json');batch=r.read(path/'BATCH.json')
        r.verify_hashes(p['inputs']);r.verify_hashes(batch['source_hashes'])
        va=p['fold']['valid'];y=all_y[va];truth.append(y);indices+=va
        with np.load(p['fold']['path']) as z:mdv2=z['pred'].copy()
        raw={}
        for j in batch['jobs']:
            d=r.read(path/'jobs'/j['id']/'result.json');raw[j['id']]=r.verify_result(j,d,p,path/'jobs'/j['id']/'prediction.npz')
            if j['kind']=='reference':
                prior=r.HERE.parent/'structural_dream_20260927_r03_hybrid/runs'/fold/'jobs'/f'E_product_augmented_s{j["seed"]}'/'prediction.npz'
                with np.load(prior) as a:np.testing.assert_array_equal(a['raw'],raw[j['id']])
            else:
                m=d['learner'];inner=m['inner']
                if j['recipe']['freeze_main_after_warmup']:
                    assert m['main_state_after_warmup']==m['main_state_after_training']
                    assert inner['main_state_after_warmup']==inner['main_state_after_training']
                curves[fold+'/'+j['id']]=dict(inner=inner,post_warmup_epochs=m['post_warmup_epochs'],actual_epochs=m['actual_epochs'],
                    active_target_diagnostics=d['active_target_diagnostics'],main_frozen=m['main_frozen_after_warmup'],
                    main_state_after_warmup=m['main_state_after_warmup'],main_state_after_training=m['main_state_after_training'])
        base=mdv2.copy();base[:,1]=.5*mdv2[:,1]+.5*np.mean([raw[f'champion_expert_{s}'] for s in SEEDS],axis=0)[:,1];refs.append(base)
        fp={i:r.deploy(a,base,mdv2,'time') for i,a in raw.items() if i.startswith('F_')}
        for k in KINDS:fp[f'F_{k}_two_seed']=np.mean([fp[f'F_{k}_s{s}'] for s in SEEDS],axis=0)
        for mode in ('product','product_augmented'):
            parts=[]
            for seed in SEEDS:
                with np.load(path/'jobs'/f'F_{mode}_frozen_s{seed}'/'prediction.npz') as z:
                    parts.append(r.deploy(z['main_eval_predictions'],base,mdv2,'time'))
            main_predictions.setdefault(mode,[]).append(np.mean(parts,axis=0))
        for i,a in fp.items():predictions.setdefault(i,[]).append(a)
        folds.append(dict(fold=fold,reference=r.metric(y,base),rows={i:r.metric(y,a) for i,a in fp.items()}))
        for name in ('BATCH.json','PROTOCOL.json','FEEDBACK.json'):
            target=r.HERE/'evidence'/fold/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((path/name).read_bytes())
    assert len(indices)==len(set(indices))==2065
    y=np.concatenate(truth);base=np.concatenate(refs);bm=r.metric(y,base);rows=[]
    for i,parts in predictions.items():
        m=r.metric(y,np.concatenate(parts));rows.append(dict(id=i,metrics=m,delta=m['score']-bm['score'],
            fold_deltas=[f['rows'][i]['score']-f['reference']['score'] for f in folds]))
    byid={x['id']:x for x in rows};contrasts={}
    for stage in ('frozen','joint'):
        contrasts['augmentation_'+stage]=byid[f'F_product_augmented_{stage}_two_seed']['metrics']['score']-byid[f'F_product_{stage}_two_seed']['metrics']['score']
    for mode in ('product','product_augmented'):
        contrasts['joint_training_'+mode]=byid[f'F_{mode}_joint_two_seed']['metrics']['score']-byid[f'F_{mode}_frozen_two_seed']['metrics']['score']
    path=r.HERE/'runs/scheduler';state=r.read(path/'STATE.json');events=r.read(path/'EVENTS.json')
    samples=[s for f in (path/'resource_samples').glob('*.json') for s in r.read(f)]
    diagnostic={}
    for mode,parts in main_predictions.items():
        main_metric=r.metric(y,np.concatenate(parts))
        diagnostic[mode]=dict(warmup_main_only_metrics=main_metric,
            attention_added_score=byid[f'F_{mode}_frozen_two_seed']['metrics']['score']-main_metric['score'],
            role='Posthoc mechanism diagnosis only; not a newly selected deployment recipe')
    report=dict(reference=bm,rows=rows,contrasts=contrasts,folds=folds,official_best=96.5067,attention_diagnostic=diagnostic,
        caveat='Two-seed mean on repeatedly reused development folds; not a fresh confirmation or official score.',
        exact_current_reference_reproduction=True,
        scheduler=dict(status=state['status'],counts=state['counts'],seconds=state['updated_at']-state['started_at'],
            peak_workers=max(e.get('concurrent_workers',0) for e in events),max_workers=state['policy']['max_workers'],
            min_available_gib=min(s['resources']['available_gib'] for s in samples)))
    r.write(r.HERE/'POOLED_REVIEW.json',report);r.write(r.HERE/'CURVES.json',curves)
    plot(curves)
    print(json.dumps(dict(reference=bm,rows=[x for x in rows if x['id'].endswith('two_seed')],contrasts=contrasts,attention_diagnostic=diagnostic,scheduler=report['scheduler']),indent=2))

def plot(curves):
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    for row,seed in enumerate(SEEDS):
        for col,fold in enumerate(FOLDS):
            ax=axes[row,col]
            for k in KINDS:
                c=curves[f'{fold}/F_{k}_s{seed}']['inner']['curve']
                ax.plot([v['epoch'] for v in c],[v['inner_stop_normalized_mae'] for v in c],label=k)
            ax.set_title(f'{fold}, seed {seed}');ax.set_xlabel('Post-warmup epoch');ax.set_ylabel('Inner-stop normalized MAE');ax.grid(alpha=.2);ax.legend(fontsize=6)
    fig.savefig(r.HERE/'training_curves.png',dpi=140);plt.close(fig)

if __name__=='__main__':main()
