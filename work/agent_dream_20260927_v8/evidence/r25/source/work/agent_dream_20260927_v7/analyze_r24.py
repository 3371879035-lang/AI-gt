"""Matched local baselines and actual inner curves; never official-score reward."""
import importlib.util
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];WORK=HERE.parent
STAGE=WORK/'structural_dream_20260927_r24_relation_control'
s=importlib.util.spec_from_file_location('_r23_analysis',STAGE/'research.py');r=importlib.util.module_from_spec(s);s.loader.exec_module(r)

def main():
    sys.path.insert(0,str(WORK/'v20y_final_20260926'));import core
    targets=core.read_train(WORK/'v20y_final_20260926/data')[['tap_iron','tap_time_len']].to_numpy(float)
    pooled={};details={};folds={};curves={}
    for fold in ('dev0','dev1'):
        r.FOLD=fold;r.RUN=STAGE/'runs'/fold;feedback=r.feedback()
        if feedback['status']!='completed':raise ValueError('Incomplete feedback')
        p=r.read(r.RUN/'PROTOCOL.json');b=r.read(r.RUN/'BATCH.json');selection=r.read(r.RUN/'SELECTED_JOBS.json')
        with np.load(p['fold']['path']) as z:mdv2=z['pred'].copy()
        with np.load(r.RUN/'champion_development_reference.npz') as z:base=z['pred'].copy()
        y=targets[p['fold']['valid']];arrays=dict(truth=y,baseline=base)
        results={}
        for job in b['jobs']:
            if job['id'] not in selection['job_ids']:continue
            name=job['id'];result=r.read(r.RUN/'jobs'/name/'result.json')
            raw=r.verify_result(job,result,p,r.RUN/'jobs'/name/'prediction.npz')
            arrays[name]=r.deploy(raw,base,mdv2,job['recipe']['target_scope']);results[name]=result
            if job.get('kind')=='reference':
                old=WORK/f'structural_dream_20260927_r22_deployment_loss/runs/{fold}/jobs/{name}'
                oldresult=r.read(old/'result.json')
                oldraw=r.verify_result(oldresult['proposal'],oldresult,p,old/'prediction.npz')
                if not np.array_equal(raw,oldraw):raise ValueError('Historical Product reference did not reproduce')
            else:
                if name=='sample_attention':
                    previous=WORK/f'structural_dream_20260927_r23_relations/runs/{fold}/jobs/relation_attention'
                    pr=r.read(previous/'result.json');pp=r.verify_result(pr['proposal'],pr,p,previous/'prediction.npz')
                    if not np.array_equal(raw,pp):raise ValueError('R23 Attention parent failed exact reproduction')
                if name=='support_control':
                    previous=WORK/f'structural_dream_20260927_r14_graph/runs/{fold}/jobs/learned_260927'
                    if previous.exists():
                        pr=r.read(previous/'result.json');pp=r.verify_result(pr['proposal'],pr,p,previous/'prediction.npz')
                        if not np.array_equal(raw,pp):raise ValueError('Historical R14 parent failed exact reproduction')
                curves[fold+'/'+name]=result['learner'].get('inner',{}).get('curve',[])
                if not curves[fold+'/'+name]:curves[fold+'/'+name]=result['learner'].get('inner',{}).get('residual_curve',[])
        metrics={name:r.metric(y,a) for name,a in arrays.items() if name!='truth'}
        foldrows={}
        for job in b['jobs']:
            name=job['id']
            if name not in results or job.get('kind')=='reference':continue
            control=job['mechanism_control'];m=metrics[name]
            foldrows[name]=dict(metrics=m,delta_strong=m['score']-metrics['baseline']['score'],
                delta_same_seed_product=m['score']-metrics['champion_expert_260927']['score'],
                control=control,delta_control=m['score']-metrics[control]['score'],
                diagnostics=results[name]['active_target_diagnostics'],selected_epochs=results[name]['learner'].get('selected_epochs'),
                trainable_parameters=results[name]['learner'].get('trainable_parameters'))
        folds[fold]=foldrows
        for name,a in arrays.items():pooled.setdefault(name,[]).append(a)
        dest=HERE/'evidence/r24'/fold;dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/'MATCHED.npz',valid=p['fold']['valid'],train=p['fold']['train'],**arrays)
    y=np.concatenate(pooled.pop('truth'));metrics={k:r.metric(y,np.concatenate(v)) for k,v in pooled.items()}
    report=dict(created_at=r.now(),metrics=metrics,folds=folds,
        deltas={k:v['score']-metrics['baseline']['score'] for k,v in metrics.items() if k!='baseline'},
        historical_parent_reproduction='Both Product seeds byte-identical predictions to R22 on each fold',
        scope='1377 reused dev rows; candidate seed260927, two-seed strong reference; menu saw overlapping train subsets, not independent confirmation',
        official_reward_used=False,test_labels_used=False,curves=curves)
    r.write(HERE/'R24_RESULTS.json',report)
    print({k:v for k,v in report.items() if k not in ('curves','folds')})
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for i,fold in enumerate(('dev0','dev1')):
        for j,names in enumerate((['sample_attention','global_attention'],['support_control','support_projected'])):
            for name in names:
                c=curves.get(fold+'/'+name)
                if not c:continue
                for key,style in [('train_normalized_mae','--'),('inner_stop_normalized_mae','-')]:
                    if key=='train_normalized_mae' and key not in c[0] and 'inner_fit_normalized_mae' in c[0]:key='inner_fit_normalized_mae'
                    if key in c[0]:axes[i,j].plot([v['epoch'] for v in c],[100*v[key] for v in c],style,label=name+' '+key)
            axes[i,j].set(title=fold,xlabel='Epoch',ylabel='Normalized MAE (%)');axes[i,j].grid(alpha=.2);axes[i,j].legend(fontsize=6)
    fig.tight_layout();fig.savefig(HERE/'R24_CURVES.png',dpi=140);plt.close(fig)

if __name__=='__main__':main()
