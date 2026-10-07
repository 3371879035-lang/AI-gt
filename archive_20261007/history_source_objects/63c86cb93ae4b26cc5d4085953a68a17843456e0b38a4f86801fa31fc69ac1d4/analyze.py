"""Paired local evidence for objective alignment, with both expert/mixture curves."""
import importlib.util
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];WORK=HERE.parent
STAGE=WORK/'structural_dream_20260927_r22_deployment_loss'
s=importlib.util.spec_from_file_location('_r22_analysis',STAGE/'research.py')
r=importlib.util.module_from_spec(s);s.loader.exec_module(r)

def archived(run,name,p):
    b=r.read(run/'BATCH.json');job=next(j for j in b['jobs'] if j['id']==name)
    if r.read(run/'PROTOCOL.json')['evidence_group']!=p['evidence_group']:raise ValueError('Different local context')
    result=r.read(run/'jobs'/name/'result.json');r.verify_hashes(job['source_hashes'])
    raw=r.verify_result(job,result,p,run/'jobs'/name/'prediction.npz')
    return raw,result

def main():
    sys.path.insert(0,str(WORK/'v20y_final_20260926'));import core
    target=core.read_train(WORK/'v20y_final_20260926/data')[['tap_iron','tap_time_len']].to_numpy(float)
    pooled={};details={};folds={}
    for fold in ('dev0','dev1'):
        r.FOLD=fold;r.RUN=STAGE/'runs'/fold;f=r.feedback()
        if f['status']!='completed':raise ValueError('Jobs unfinished')
        p=r.read(r.RUN/'PROTOCOL.json');y=target[p['fold']['valid']]
        with np.load(p['fold']['path']) as z:mdv2=z['pred'].copy()
        with np.load(r.RUN/'champion_development_reference.npz') as z:base=z['pred'].copy()
        arrays=dict(truth=y,baseline=base,valid=np.array(p['fold']['valid']),train=np.array(p['fold']['train']))
        raw_modes={mode:[] for mode in ('stop_only','blend_loss')}
        for seed in (260927,260928):
            parent,pr=archived(r.RUN,f'champion_expert_{seed}',p)
            historical,_=archived(WORK/f'structural_dream_20260927_r21_interaction_attention/runs/{fold}',f'champion_expert_{seed}',p)
            if not np.array_equal(parent,historical):raise ValueError('Matched Product reference did not reproduce')
            pp=r.deploy(parent,base,mdv2,'time');pm=r.metric(y,pp)
            for mode in ('stop_only','blend_loss'):
                name=f'{mode}_{seed}';raw,z=archived(r.RUN,name,p);m=z['learner']
                deployed=r.deploy(raw,base,mdv2,'time');cm=r.metric(y,deployed)
                row=dict(candidate=cm,same_seed_parent=pm,delta_parent=cm['score']-pm['score'],
                    delta_strong=cm['score']-r.metric(y,base)['score'],raw=z['raw_metrics'],training=z['fitted_training_metrics'],
                    learner=m,parent_learner=pr['learner'],seconds=z['seconds'],historical_reference_exact=True)
                details[f'{fold}/{seed}/{mode}']=row;raw_modes[mode].append(raw);arrays[name]=deployed
                if mode=='blend_loss':
                    row['delta_stop_only']=cm['score']-details[f'{fold}/{seed}/stop_only']['candidate']['score']
        for mode,raw in raw_modes.items():arrays[mode]=r.deploy(np.mean(raw,axis=0),base,mdv2,'time')
        metrics={k:r.metric(y,arrays[k]) for k in ('baseline','stop_only','blend_loss')}
        folds[fold]=dict(metrics=metrics,delta_strong={k:v['score']-metrics['baseline']['score'] for k,v in metrics.items() if k!='baseline'},
            delta_stop_only=metrics['blend_loss']['score']-metrics['stop_only']['score'])
        dest=HERE/'evidence'/fold;dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/'MATCHED.npz',**arrays)
        for k in ('truth','baseline','stop_only','blend_loss'):pooled.setdefault(k,[]).append(arrays[k])
    y=np.concatenate(pooled.pop('truth'));metrics={k:r.metric(y,np.concatenate(v)) for k,v in pooled.items()}
    report=dict(created_at=r.now(),metrics=metrics,
        delta_strong={k:v['score']-metrics['baseline']['score'] for k,v in metrics.items() if k!='baseline'},
        delta_stop_only=metrics['blend_loss']['score']-metrics['stop_only']['score'],folds=folds,details=details,
        official_score_used=False,scope='Two predeclared seeds averaged per reused development fold; not independent confirmation.',
        preparation_teacher_fits=22,candidate_fits=8,reference_fits=4)
    r.write(HERE/'R22_RESULTS.json',report);print({k:v for k,v in report.items() if k!='details'})
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for i,fold in enumerate(('dev0','dev1')):
        for j,seed in enumerate((260927,260928)):
            ax=axes[i,j]
            for mode,color in [('stop_only','tab:blue'),('blend_loss','tab:orange')]:
                rows=details[f'{fold}/{seed}/{mode}']['learner']['inner']['curve']
                for metric,ls in [('train_mixture_normalized_mae','--'),('inner_stop_mixture_normalized_mae','-')]:
                    ax.plot([x['epoch'] for x in rows],[100*x[metric] for x in rows],ls,color=color,label=mode+' '+metric)
            ax.set(title=f'{fold} seed {seed}',xlabel='Epoch',ylabel='Mixture normalized Time MAE (%)');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=6);fig.tight_layout();fig.savefig(HERE/'R22_CURVES.png',dpi=150);plt.close(fig)

if __name__=='__main__':main()
