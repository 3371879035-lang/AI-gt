"""Recompute pooled WMAPE and matched controls from hashed per-row outputs."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
FOLDS = ['dev0','dev1','dev2']

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('family')
    args=parser.parse_args()
    base=HERE.parent/args.family
    # Each audit is a separate process to avoid model module aliases crossing families.
    sys.path.insert(0,str(base))
    import research as r
    sys.path.insert(0,str(r.DATA.parent)); import core
    truth=core.read_train(r.DATA)[['tap_iron','tap_time_len']].to_numpy(float)
    ys=[]; refs=[]; preds={}; folds=[]; curves={}; ids=[]; controls={}
    for fold in FOLDS:
        path=base/'runs'/fold
        protocol=r.read(path/'PROTOCOL.json'); batch=r.read(path/'BATCH.json')
        r.verify_hashes(protocol['inputs']); r.verify_hashes(batch['source_hashes'])
        va=protocol['fold']['valid']; y=truth[va]; ys.append(y); ids.extend(va)
        with np.load(protocol['fold']['path']) as z: mdv2=z['pred'].copy()
        raw={}
        for j in batch['jobs']:
            jp=path/'jobs'/j['id']; result=r.read(jp/'result.json')
            raw[j['id']]=r.verify_result(j,result,protocol,jp/'prediction.npz')
            if j['kind']=='reference':
                prior=HERE.parent/'structural_dream_20260927_r04/runs'/fold/'jobs'/j['id']/'prediction.npz'
                with np.load(prior) as z: np.testing.assert_array_equal(z['raw'],raw[j['id']])
            else:
                m=result['learner']
                curves[fold+'/'+j['id']]=dict(inner=m.get('inner'), active_target_diagnostics=result.get('active_target_diagnostics'),
                    post_warmup_epochs=m.get('post_warmup_epochs'),total_parameters=m.get('total_parameters'),
                    optimizer_transition=m.get('optimizer_transition'), main_drift=m.get('main_drift'),
                    seconds=result['seconds'])
                for key in ('selected_epoch','inner_stop_epochs','inner_stop_contracts','inner_stop_curves',
                            'main_parameter_relative_drift_l2','main_eval_prediction_drift_mae',
                            'attention_eval_contribution_mae','main_post_warmup_lr_factor',
                            'residual_selected_epochs','main_selected_epochs','residual_eval_contribution_mae',
                            'main_frozen','nested_main_selection'):
                    if key in m: curves[fold+'/'+j['id']][key]=m[key]
                controls[j['id']]=j['mechanism_control']
        reference=mdv2.copy()
        reference[:,1]=.5*mdv2[:,1]+.5*np.mean([raw['champion_expert_'+str(s)] for s in protocol['baseline_expert_seeds']],axis=0)[:,1]
        refs.append(reference)
        byid={j['id']:j for j in batch['jobs']}
        fp={i:r.deploy(a,reference,mdv2,byid[i]['recipe']['target_scope']) for i,a in raw.items() if byid[i]['kind']!='reference'}
        groups={}
        for i in fp: groups.setdefault(i.rsplit('_s',1)[0],[]).append(i)
        for name, members in groups.items():
            assert len(members)==2, (name,members)
            fp[name+'_two_seed']=np.mean([fp[i] for i in members],axis=0)
        for i,a in fp.items(): preds.setdefault(i,[]).append(a)
        folds.append(dict(fold=fold,reference=r.metric(y,reference),rows={i:r.metric(y,a) for i,a in fp.items()}))
        for name in ('BATCH.json','PROTOCOL.json','FEEDBACK.json'):
            dst=base/'evidence'/fold/name; dst.parent.mkdir(parents=True,exist_ok=True); dst.write_bytes((path/name).read_bytes())
    assert len(ids)==len(set(ids))==2065
    y=np.concatenate(ys); ref=np.concatenate(refs); bm=r.metric(y,ref); rows=[]
    for i,parts in preds.items():
        m=r.metric(y,np.concatenate(parts))
        if i.endswith('_two_seed'):
            first=i.removesuffix('_two_seed')+'_s260927'
            control=controls[first].rsplit('_s',1)[0]+'_two_seed'
        else: control=controls[i]
        cm=r.metric(y,np.concatenate(preds[control])) if control in preds else None
        rows.append(dict(id=i,metrics=m,delta=m['score']-bm['score'],control_id=control,
            control_delta=None if cm is None else m['score']-cm['score'],
            fold_deltas=[f['rows'][i]['score']-f['reference']['score'] for f in folds]))
    result=dict(reference=bm,rows=rows,folds=folds,official_best=96.5067,
        current_reference_predictions_exactly_reproduced=True,confirmation_used=False,
        caveat='Repeated historical development rows; no untouched holdout claim; not official-score forecast.')
    r.write(base/'POOLED_REVIEW.json',result); r.write(base/'CURVES.json',curves)
    plot(base,curves)
    print(json.dumps(dict(family=args.family,reference=bm,rows=[x for x in rows if x['id'].endswith('_two_seed')]),indent=2))

def plot(base,curves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    residual_only=any(v.get('residual_selected_epochs') is not None for v in curves.values())
    for row,seed in enumerate((260927,260928)):
        for col,fold in enumerate(FOLDS):
            ax=axes[row,col]
            for ident,v in curves.items():
                if not ident.startswith(fold+'/') or not ident.endswith(str(seed)): continue
                if residual_only and v.get('residual_selected_epochs') is None: continue
                c=(v['inner'] or {}).get('curve',[])
                if c:
                    label=ident.split('/')[1].rsplit('_s',1)[0]
                    ax.plot([x['epoch'] for x in c],[x['inner_stop_normalized_mae'] for x in c],label=label)
                    if residual_only:
                        fit=[x for x in c if 'inner_fit_normalized_mae' in x]
                        ax.plot([x['epoch'] for x in fit],[x['inner_fit_normalized_mae'] for x in fit],
                                linestyle='--',alpha=.7,label='inner fit')
                        ax.axvline(v['residual_selected_epochs'],color='black',alpha=.4,linestyle=':',label='selected epoch')
                        ax.axhline(c[0]['inner_stop_normalized_mae'],color='gray',alpha=.4,linestyle=':',label='main only at epoch 0')
                    others=v.get('inner_stop_curves',[])
                    for index,inner in enumerate(others[1:],start=2):
                        c2=inner['curve']
                        ax.plot([x['epoch'] for x in c2],[x['inner_stop_normalized_mae'] for x in c2],
                                linestyle='--',alpha=.55,label=label+f' split{index}')
                    if len(others)>1:
                        ax.axvline(v['selected_epoch'],color='black',alpha=.4,linestyle=':',label='median epoch')
            ax.set_title(f'{fold}, seed {seed}'); ax.set_xlabel('Residual epoch' if residual_only else 'Post-warmup epoch'); ax.set_ylabel('Normalized MAE')
            ax.grid(alpha=.2); ax.legend(fontsize=6)
    fig.savefig(base/'training_curves.png',dpi=140); plt.close(fig)

if __name__=='__main__': main()
