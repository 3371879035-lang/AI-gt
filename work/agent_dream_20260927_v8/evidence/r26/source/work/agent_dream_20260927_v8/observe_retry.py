"""Observe a terminal retry batch without turning engineering failures into loss.

Usage: python -X utf8 -B observe_retry.py r25b
Writes R25B_RESULTS/POOLED/POLICY_POST.json and optional R25B_CURVES.png.
The original and v2 frozen trial executors are not modified by this observer.
"""
from pathlib import Path
import argparse
import json
import re
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import trials_v2 as trials
import policy


def round_number(stage):
    match=re.fullmatch(r'r([1-9][0-9]*)([a-z]*)',stage)
    trials.require(match is not None,'Expected stage such as r25 or r25b')
    return int(match.group(1))


def build_policy_feedback(stage, manifest, feedback, selected, results):
    """Pure transition over already authenticated terminal analysis records."""
    number=round_number(stage)
    byjob={j['id']:j for j in manifest['spec']['jobs']}
    rows={row['id']:row for row in feedback['rows']}
    trials.require(len(rows)==len(feedback['rows']) and set(rows)==set(manifest['selected_job_ids']),
                   'Feedback must cover the exact selected job closure')
    trials.require(not any(r['status'] in ('unobserved','running','pending','queued') for r in rows.values()),
                   'Cannot observe an incomplete batch')
    groups=[];diagnostics=[];accounted=set()
    for group in selected['groups']:
        ctx=group['context'];history=group['history'];history_map={r['id']:r for r in history}
        proposals={p['id']:p for p in group['proposals']}
        local={ident:byjob[ident] for ident in rows if byjob[ident]['fold']==ctx['split'] and byjob[ident]['seed']==ctx['seed']}
        trials.require(not accounted.intersection(local),'Duplicate policy numeric context')
        accounted.update(local)
        admitted=set()
        for ident,job in local.items():
            row=rows[ident];result=results.get(ident)
            if row['status']!='completed':
                diagnostics.append(dict(id=ident,context=ctx,status=row['status'],reason='engineering_failure',
                    scientific_outcome='unknown',error=(result or {}).get('error',row.get('execution',{}).get('error')),
                    result_sha256=row.get('result_sha256'),excluded_from_policy_update_and_replay=True))
                continue
            trials.require(result is not None and result['status']=='completed' and result['proposal']==job,
                           'Completed outcome/result binding differs')
            trials.require(result.get('evidence_group')==ctx['evidence_group'],'Completed outcome context differs')
            trials.require(row['fold']==ctx['split'] and row['seed']==ctx['seed'],'Analysis context differs')
            trials.require(type(row.get('delta_strong')) in (int,float) and np.isfinite(row['delta_strong']),
                           'Completed outcome needs a finite observed local score')
            admitted.add(ident)
        # A child whose necessary comparison failed cannot become a scored
        # mechanism outcome. Iteration also handles deeper control closures.
        changed=True
        while changed:
            changed=False
            for ident in list(admitted):
                job=local[ident];control=job.get('mechanism_control')
                parent=proposals.get(ident,{}).get('parent_id')
                reason=None
                if control and control!=ident and control not in admitted:
                    reason='incomplete_mechanism_control'
                elif parent and (parent not in history_map or history_map[parent].get('status')!='completed'):
                    reason='unavailable_causal_parent'
                if reason:
                    admitted.remove(ident);changed=True
                    diagnostics.append(dict(id=ident,context=ctx,status='completed_but_unusable',reason=reason,
                        scientific_outcome='unknown',mechanism_control=control,parent_id=parent,
                        result_sha256=rows[ident].get('result_sha256'),excluded_from_policy_update_and_replay=True))
        records=[];replay_jobs={}
        for ident in manifest['selected_job_ids']:
            if ident not in admitted:continue
            spec=local[ident];row=rows[ident];result=results[ident]
            if ident in proposals:family=proposals[ident]['family']
            else:
                users={p['family'] for key,p in proposals.items() if local.get(key,{}).get('mechanism_control')==ident}
                trials.require(len(users)<=1,'Control shared by incompatible policy families')
                family=next(iter(users)) if users else spec['recipe']['family']
            record=dict(id=ident,family=family,component=ident,context=ctx,
                parent_id=proposals.get(ident,{}).get('parent_id'),mechanism_control=spec.get('mechanism_control'),
                round_number=number,attempt=stage,created_at=manifest['created_at'],completed_at=result['completed_at'],
                status='completed',delta=row['delta_strong'],gap=row.get('gap'),seconds=result['seconds'],
                split_role='development',official_score=None,result_sha256=row.get('result_sha256'),
                result_path=result.get('_result_path'))
            records.append(record)
            replay_jobs[ident]=dict(seconds=result['seconds'],mechanism_control=spec.get('mechanism_control'))
        # update([], no scientific records) must preserve a prior policy exactly.
        after=policy.update(group['policy_before'],history,records)
        menu=[{**p,'candidate_job_ids':[p['id']]} for p in group['proposals'] if p['id'] in admitted]
        total=sum(j['seconds'] for j in replay_jobs.values())
        replay=policy.replay(menu,records,budgets=(total*.33,total*.67,total),capacities=(1,2),
            jobs=replay_jobs,initial_history=history,initial_state=group['policy_before']) if menu and total>0 else []
        groups.append(dict(context=ctx,history=history+records,new_records=records,policy_before=group['policy_before'],
                           policy_after=after,replay_new_batch=replay))
    trials.require(accounted==set(rows),'Selected outcome has no exact policy context')
    return dict(stage=stage,round_number=number,groups=groups,engineering_failures=diagnostics,
        validated_policy_improvement=False,
        policy_limit='Fixed realized menu replay and an actual policy-state update; not validated policy gain. Engineering failures have no numerical research reward and do not advance scientific stall counters.')


def observe(stage, *, folder=HERE):
    round_number(stage);folder=Path(folder).resolve();run=folder/'runs'/stage
    state_path=run/'execution/STATE.json'
    trials.require(state_path.exists() and trials.read(state_path).get('status') in ('completed','partial','interrupted'),
                   'Cannot observe an incomplete running batch')
    outputs={name:folder/(stage.upper()+'_'+name+'.json') for name in ('RESULTS','POOLED','POLICY_POST')}
    trials.require(not any(path.exists() for path in outputs.values()),'Observation output already exists')
    manifest=trials.verify(run);repo=Path(manifest['repo']);feedback=trials.analyze(run)
    adapter=trials.read(trials.resolve(manifest['spec']['selection_path'],repo))
    selection_path=trials.resolve(adapter['policy_output_path'],repo)
    selected=trials.read(selection_path)
    trials.require(trials.sha(selection_path)==adapter['policy_output_sha256'],'Policy selection changed')
    results={}
    for row in feedback['rows']:
        path=run/'jobs'/row['id']/'result.json'
        if path.exists():
            result=trials.read(path)
            trials.require(trials.sha(path)==row['result_sha256'],'Result changed after analysis')
            results[row['id']]={**result,'_result_path':str(path.relative_to(repo))}
    post=build_policy_feedback(stage,manifest,feedback,selected,results)
    byjob={j['id']:j for j in manifest['spec']['jobs']}
    contexts=[g['context'] for g in post['groups']]
    trials.require(len({c['split'] for c in contexts})==len(contexts),
                   'Pooled report currently requires one seed per development fold')
    truth=[];strong=[];pooled={};details={};curves={}
    for index,group in enumerate(post['groups']):
        ctx=group['context'];fold=ctx['split'];bundle=trials.load_baseline(repo,fold)
        truth.append(bundle['y'][bundle['valid']]);strong.append(bundle['strong'])
        for record in group['new_records']:
            ident=record['id'];path=run/'jobs'/ident/'prediction.npz';result=results[ident]
            trials.require(trials.sha(path)==result['prediction_sha256'],'Prediction changed after analysis')
            with np.load(path,allow_pickle=False) as arrays:
                pred=arrays['deployed'].copy()
                if 'base_eval_predictions' in arrays:
                    trials.require(arrays['base_eval_predictions'].shape==bundle['strong'].shape and
                        np.allclose(arrays['base_eval_predictions'],bundle['strong'],rtol=0.,atol=1e-8),'Fresh baseline drift')
            name=byjob[ident].get('comparison_name',ident.removeprefix(fold+'_'))
            trials.require(index not in pooled.setdefault(name,{}),'Duplicate pooled candidate context')
            pooled[name][index]=pred
            learner=result['learner'];inner=learner.get('inner') or {}
            curves[fold+'/'+name]=inner.get('curve',[])
            row=next(r for r in feedback['rows'] if r['id']==ident)
            details[ident]=dict(train=result.get('training_metrics'),raw=result.get('raw_metrics'),
                active_gap=row.get('gap'),gap_basis=row.get('gap_basis'),delta_parent=row.get('delta_parent'),
                baseline_maxabs=result.get('baseline_match_max_abs'),learner=learner)
    y=np.concatenate(truth);base=np.concatenate(strong);metrics=dict(baseline=trials.metric(y,base))
    for name,parts in pooled.items():
        if set(parts)==set(range(len(contexts))):metrics[name]=trials.metric(y,np.concatenate([parts[i] for i in range(len(contexts))]))
    counts={key:feedback[key] for key in ('fit_jobs_started','actual_inner_fits','actual_inner_fit_count_unknown',
         'actual_inner_fit_count_lower_bound_jobs','actual_inner_fit_count_is_exact','actual_inner_fit_count_semantics')}
    report=dict(created_at=trials.now(),stage=stage,metrics=metrics,
        deltas={key:value['score']-metrics['baseline']['score'] for key,value in metrics.items() if key!='baseline'},
        official_score=None,reused_development=True,details=details,engineering_failures=post['engineering_failures'],
        fit_counts=counts,manifest_sha256=trials.sha(run/'MANIFEST.json'),observer_source_sha256=trials.sha(Path(__file__)))
    trials.verify(run)
    trials.write_new(outputs['RESULTS'],feedback)
    report['feedback_sha256']=trials.sha(outputs['RESULTS'])
    trials.write_new(outputs['POOLED'],report)
    post.update(created_at=trials.now(),feedback_sha256=report['feedback_sha256'],
                policy_source_sha256=trials.sha(Path(policy.__file__)),observer_source_sha256=report['observer_source_sha256'])
    trials.write_new(outputs['POLICY_POST'],post)
    if any(curves.values()):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,len(contexts),figsize=(5.5*len(contexts),4),squeeze=False)
        for axis,ctx in zip(axes[0],contexts):
            fold=ctx['split']
            for key,curve in curves.items():
                if key.startswith(fold+'/') and curve:
                    for name,style in [('train_normalized_mae','--'),('inner_stop_normalized_mae','-'),('train_consistency_penalty',':')]:
                        values=[item for item in curve if name in item]
                        if values:axis.plot([item['epoch'] for item in values],[item[name] for item in values],style,label=key.split('/')[1]+':'+name)
            axis.set(title=fold,xlabel='Epoch',ylabel='Normalized error')
            if axis.lines:axis.legend(fontsize=6)
            axis.grid(alpha=.2)
        fig.tight_layout();fig.savefig(folder/(stage.upper()+'_CURVES.png'),dpi=130);plt.close(fig)
    print(json.dumps(dict(metrics=metrics,deltas=report['deltas'],fit_counts=counts,engineering_failures=len(post['engineering_failures'])),ensure_ascii=False,indent=2))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage');observe(parser.parse_args().stage)
