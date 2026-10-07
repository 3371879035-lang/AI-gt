"""Same-seed R14 parents and seed-averaged matched deployment."""
import importlib.util
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];WORK=HERE.parent
STAGE=WORK/'structural_dream_20260927_r21_interaction_attention'
s=importlib.util.spec_from_file_location('_r21_analysis',STAGE/'research.py')
r=importlib.util.module_from_spec(s);s.loader.exec_module(r)
from analyze import archived

def main():
    sys.path.insert(0,str(WORK/'v20y_final_20260926'));import core
    target=core.read_train(WORK/'v20y_final_20260926/data')[['tap_iron','tap_time_len']].to_numpy(float)
    pooled={};details={};refs=[];folds={}
    for fold in ('dev0','dev1'):
        r.FOLD=fold;r.RUN=STAGE/'runs'/fold;f=r.feedback()
        if f['status']!='completed':raise ValueError('Attention jobs unfinished')
        p=r.read(r.RUN/'PROTOCOL.json');y=target[p['fold']['valid']]
        with np.load(p['fold']['path']) as a:mdv2=a['pred'].copy()
        with np.load(r.RUN/'champion_development_reference.npz') as a:base=a['pred'].copy()
        candidates=[];parents=[]
        arrays=dict(truth=y,baseline=base,train=np.array(p['fold']['train']),valid=np.array(p['fold']['valid']))
        for seed in (260927,260928):
            name=f'projected_attention_{seed}';raw,z,ref=archived(r.RUN,name,p)
            parent,old,pref=archived(r.RUN,f'attention_control_{seed}',p)
            if fold=='dev0':
                historical,_,href=archived(WORK/'structural_dream_20260927_r14_graph/runs/dev0',f'learned_{seed}',p)
                if not np.array_equal(parent,historical):raise ValueError('Fresh control differs from recorded R14')
                refs.append(href)
            refs.extend([ref,pref]);m=z['learner'];pm=old['learner']
            for key in ('main_state_before','main_state_after','selected_edges','residual_supervision_anchor_sha256'):
                if m[key]!=pm[key]:raise ValueError('Unintended changed component: '+key)
            for phase in (m, m['inner']):
                if phase['main_state_before']!=phase['main_state_after']:raise ValueError('Frozen main mutated')
            cp=r.deploy(raw,base,mdv2,'time');pp=r.deploy(parent,base,mdv2,'time')
            cm,bm=r.metric(y,cp),r.metric(y,pp)
            details[f'{fold}/{seed}']=dict(candidate=cm,parent=bm,delta_parent=cm['score']-bm['score'],
                delta_strong=cm['score']-r.metric(y,base)['score'],raw=z['raw_metrics'],training=z['fitted_training_metrics'],
                learner=m,parent_learner=pm,seconds=z['seconds'],unchanged_parent_components_verified=True)
            candidates.append(raw);parents.append(parent);arrays[name]=cp;arrays[f'parent_{seed}']=pp
        arrays['candidate']=r.deploy(np.mean(candidates,0),base,mdv2,'time')
        arrays['parent']=r.deploy(np.mean(parents,0),base,mdv2,'time')
        foldmetrics={k:r.metric(y,arrays[k]) for k in ('baseline','candidate','parent')}
        folds[fold]=dict(metrics=foldmetrics,delta_parent=foldmetrics['candidate']['score']-foldmetrics['parent']['score'],
                        delta_strong=foldmetrics['candidate']['score']-foldmetrics['baseline']['score'])
        dest=HERE/'evidence/r21'/fold;dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/'MATCHED.npz',**arrays)
        for k in ('truth','baseline','candidate','parent'):pooled.setdefault(k,[]).append(arrays[k])
    y=np.concatenate(pooled.pop('truth'));metrics={k:r.metric(y,np.concatenate(v)) for k,v in pooled.items()}
    report=dict(created_at=r.now(),metrics=metrics,delta_parent=metrics['candidate']['score']-metrics['parent']['score'],
        delta_strong=metrics['candidate']['score']-metrics['baseline']['score'],folds=folds,details=details,parent_evidence=refs,
        official_score_used=False,scope='Two predeclared seeds averaged per reused fold; no newly independent holdout.')
    r.write(HERE/'R21_RESULTS.json',report);print({k:v for k,v in report.items() if k not in ('details','parent_evidence')})
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for i,fold in enumerate(('dev0','dev1')):
        for j,seed in enumerate((260927,260928)):
            d=details[f'{fold}/{seed}'];ax=axes[i,j]
            for key,label,color in [('learner','Projected','tab:orange'),('parent_learner','R14 parent','tab:blue')]:
                for metric,ls in [('inner_fit_normalized_mae','--'),('inner_stop_normalized_mae','-')]:
                    c=[x for x in d[key]['inner']['curve'] if metric in x]
                    ax.plot([x['epoch'] for x in c],[100*x[metric] for x in c],ls,color=color,label=label+' '+metric)
            ax.set(title=f'{fold} seed{seed}',xlabel='Epoch',ylabel='Normalized Time MAE (%)');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=6);fig.tight_layout();fig.savefig(HERE/'R21_CURVES.png',dpi=150);plt.close(fig)

if __name__=='__main__':main()
