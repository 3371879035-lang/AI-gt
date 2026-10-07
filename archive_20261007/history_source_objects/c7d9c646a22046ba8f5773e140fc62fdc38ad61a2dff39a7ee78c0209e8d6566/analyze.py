"""Matched local parent and full-pipeline comparisons, no official rewards."""
import importlib.util
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];WORK=HERE.parent
STAGE=WORK/'structural_dream_20260927_r20_mechanisms'
s=importlib.util.spec_from_file_location('_r20_analysis',STAGE/'research.py')
r=importlib.util.module_from_spec(s);s.loader.exec_module(r)

def archived(run,name,protocol):
    batch=r.read(run/'BATCH.json');p=r.read(run/'PROTOCOL.json')
    if p['evidence_group']!=protocol['evidence_group'] or p['fold']!=protocol['fold']:
        raise ValueError('Historical parent row/source contract mismatch')
    job=next(j for j in batch['jobs'] if j['id']==name)
    result=r.read(run/'jobs'/name/'result.json')
    r.verify_hashes(job['source_hashes'])
    raw=r.verify_result(job,result,protocol,run/'jobs'/name/'prediction.npz')
    return raw,result,dict(path=(run/'jobs'/name/'result.json').relative_to(REPO).as_posix(),
                          sha256=r.sha(run/'jobs'/name/'result.json'))

def main():
    sys.path.insert(0,str(WORK/'v20y_final_20260926'));import core
    data=core.read_train(WORK/'v20y_final_20260926/data');target=data[['tap_iron','tap_time_len']].to_numpy(float)
    pooled={};details={};refs=[]
    for fold in ('dev0','dev1'):
        r.FOLD=fold;r.RUN=STAGE/'runs'/fold;feedback=r.feedback()
        if feedback['status']!='completed':raise ValueError('Selected group is incomplete')
        p=r.read(r.RUN/'PROTOCOL.json');y=target[p['fold']['valid']]
        with np.load(p['fold']['path']) as a:mdv2=a['pred'].copy()
        with np.load(r.RUN/'champion_development_reference.npz') as a:base=a['pred'].copy()
        arrays=dict(truth=y,train=np.array(p['fold']['train']),valid=np.array(p['fold']['valid']),baseline=base)
        for row in feedback['rows']:
            if row['status']!='completed':raise ValueError('Selected job not completed')
            name=row['id'];raw,result,ref=archived(r.RUN,name,p);refs.append(ref)
            if name=='pressure_triad':
                parent,pr,pref=archived(r.RUN,'champion_expert_260927',p)
            elif name=='iron_oof5':
                parent,pr,pref=archived(WORK/'structural_dream_20260927_r19b_oof_mix/runs'/fold,'iron_oof_mix',p)
            else:
                parent,pr,pref=archived(WORK/'structural_dream_20260927_r17_roots/runs'/fold,'inverse_quadratic_260927',p)
            refs.append(pref);scope=result['proposal']['recipe']['target_scope']
            pred=r.deploy(raw,base,mdv2,scope);pp=r.deploy(parent,base,mdv2,scope)
            cm,pm=r.metric(y,pred),r.metric(y,pp)
            details[f'{fold}/{name}']=dict(candidate=cm,parent=pm,delta_parent=cm['score']-pm['score'],
                delta_strong=cm['score']-r.metric(y,base)['score'],parent_id=pr['id'],
                training=result['fitted_training_metrics'],raw=result['raw_metrics'],
                active_target_gap=result['active_target_diagnostics'],learner=result['learner'],
                parent_learner=pr['learner'],seconds=result['seconds'])
            arrays[name]=pred;arrays[name+'_parent']=pp
        dest=HERE/'evidence'/fold;dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/'MATCHED.npz',**arrays)
        for k,v in arrays.items():
            if k not in ('train','valid'):pooled.setdefault(k,[]).append(v)
    truth=np.concatenate(pooled.pop('truth'));metrics={k:r.metric(truth,np.concatenate(v)) for k,v in pooled.items()}
    comparison={k:dict(metrics=v,delta_strong=v['score']-metrics['baseline']['score'],
        delta_parent=v['score']-metrics[k+'_parent']['score']) for k,v in metrics.items() if k!='baseline' and not k.endswith('_parent')}
    report=dict(created_at=r.now(),baseline=metrics['baseline'],pooled=comparison,details=details,parent_evidence=refs,
        scope='Repeated local development rows only. Parent comparison matched by fold and seed. No official score differences or fresh confirmation claims.',
        official_score_used=False)
    r.write(HERE/'R20_RESULTS.json',report)
    print(comparison)
    plot(details)

def plot(details):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for ax,fold in zip(axes,('dev0','dev1')):
        d=details.get(f'{fold}/pressure_triad')
        if d:
            for key,label,color in [('learner','Triad','tab:orange'),('parent_learner','Product parent','tab:blue')]:
                c=d[key]['inner']['curve']
                for field,style,role in [('train_normalized_mae','--','train'),('inner_stop_normalized_mae','-','inner stop')]:
                    ax.plot([t['epoch'] for t in c],[100*t[field] for t in c],style,color=color,label=label+' '+role)
        ax.set(title=fold,xlabel='Epoch',ylabel='Normalized Time MAE (%)');ax.grid(alpha=.2)
    axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(HERE/'R20_CURVES.png',dpi=150);plt.close(fig)

if __name__=='__main__':main()
