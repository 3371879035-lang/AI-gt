"""Observed feedback updates policy and enters replay before any descendant."""
from pathlib import Path
import argparse,json,sys
import numpy as np
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
sys.path.insert(0,str(HERE));import trials,policy

def observe(stage):
    run=HERE/'runs'/stage;manifest=trials.verify(run)
    feedback=trials.analyze(run)
    trials.write_new(HERE/(stage.upper()+'_RESULTS.json'),feedback)
    selected=trials.read(HERE/(stage.upper()+'_POLICY_SELECTION.json'))
    groups=[];pooled={};truth=[];strong=[];curves={};details={}
    byjob={j['id']:j for j in manifest['spec']['jobs']}
    for group in selected['groups']:
        ctx=group['context'];fold=ctx['split'];bundle=trials.load_baseline(REPO,fold)
        tr=bundle['train'];va=bundle['valid'];truth.append(bundle['y'][va]);strong.append(bundle['strong'])
        records=[];jobs={}
        for row in feedback['rows']:
            if row['fold']!=fold:continue
            ident=row['id'];spec=byjob[ident];rp=run/'jobs'/ident/'result.json'
            if not rp.exists():continue
            result=trials.read(rp)
            is_joint='joint' in ident
            parent=next((p.get('parent_id') for p in group['proposals'] if p['id']==ident),None)
            record=dict(id=ident,family='final_joint_residual' if is_joint else 'relations',component=ident,
              context=ctx,parent_id=parent,mechanism_control=spec.get('mechanism_control'),round_number=int(stage[1:]),
              created_at=manifest['created_at'],completed_at=result['completed_at'],status=result['status'],
              delta=row.get('delta_strong'),seconds=result['seconds'],split_role='development',official_score=None,
              result_sha256=trials.sha(rp),result_path=str(rp.relative_to(REPO)))
            records.append(record);jobs[ident]=dict(seconds=result['seconds'],mechanism_control=spec.get('mechanism_control'))
            if result['status']!='completed':continue
            with np.load(rp.with_name('prediction.npz'),allow_pickle=False) as z:
                pred=z['deployed'].copy()
                if 'base_eval_predictions' in z and not np.allclose(z['base_eval_predictions'],bundle['strong'],rtol=0,atol=1e-8):raise ValueError('Fresh baseline drift')
            name=ident.removeprefix(fold+'_');pooled.setdefault(name,[]).append(pred)
            learner=result['learner'];curves[fold+'/'+name]=learner.get('inner',{}).get('curve',[])
            details[ident]=dict(train=result.get('training_metrics'),raw=result.get('raw_metrics'),
                               baseline_maxabs=result.get('baseline_match_max_abs'),learner=learner)
        after=policy.update(group['policy_before'],group['history'],records)
        eligible=[p for p in group['proposals'] if p['id'] in jobs]
        # Metadata identity stays distinct from the upstream v7 node names.
        outcomes={r['id']:r for r in records}
        menu=[{**p,'candidate_job_ids':[p['id']]} for p in eligible]
        total=sum(j['seconds'] for j in jobs.values())
        replay=policy.replay(menu,records,budgets=(total*.33,total*.67,total),capacities=(1,2),
          jobs=jobs,initial_history=group['history'],initial_state=group['policy_before']) if menu else []
        groups.append(dict(context=ctx,history=group['history']+records,new_records=records,
          policy_before=group['policy_before'],policy_after=after,replay_new_batch=replay))
    y=np.concatenate(truth);base=np.concatenate(strong)
    metrics=dict(baseline=trials.metric(y,base))
    for name,pred in pooled.items():
        if len(pred)==len(selected['groups']):metrics[name]=trials.metric(y,np.concatenate(pred))
    report=dict(created_at=trials.now(),stage=stage,metrics=metrics,
      deltas={k:v['score']-metrics['baseline']['score'] for k,v in metrics.items() if k!='baseline'},
      feedback_sha256=trials.sha(HERE/(stage.upper()+'_RESULTS.json')),
      official_score=None,reused_development=True,details=details)
    trials.write_new(HERE/(stage.upper()+'_POOLED.json'),report)
    trials.write_new(HERE/(stage.upper()+'_POLICY_POST.json'),dict(groups=groups,feedback_sha256=report['feedback_sha256'],
      policy_source_sha256=trials.sha(HERE/'policy.py'),validated_policy_improvement=False))
    if any(curves.values()):
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for a,fold in zip(axes,('dev0','dev1')):
            for key,curve in curves.items():
                if key.startswith(fold+'/') and curve:
                    for name,ls in [('train_normalized_mae','--'),('inner_stop_normalized_mae','-'),('train_consistency_penalty',':')]:
                        if name in curve[0]:a.plot([c['epoch'] for c in curve],[c[name] for c in curve],ls,label=key.split('/')[1]+':'+name)
            a.set(title=fold,xlabel='Epoch',ylabel='Normalized error');a.legend(fontsize=6);a.grid(alpha=.2)
        fig.tight_layout();fig.savefig(HERE/(stage.upper()+'_CURVES.png'),dpi=130);plt.close(fig)
    print(json.dumps(dict(metrics=metrics,deltas=report['deltas'],jobs=feedback['fit_jobs_started']),ensure_ascii=False,indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage');observe(p.parse_args().stage)
