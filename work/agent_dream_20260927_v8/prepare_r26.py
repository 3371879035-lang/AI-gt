"""Admit operationally changed Attention training after observed R25 failures."""
from pathlib import Path
import json,sys
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
sys.path.insert(0,str(HERE))
import policy,trials_v2 as trials

def main():
    post=trials.read(HERE/'R25B_POLICY_POST.json')
    prior=trials.read(HERE/'R25B_POLICY_SELECTION.json')
    evidence=['R25B_RESULTS.json','R25B_POOLED.json','R25B_POLICY_POST.json',
              'R25B_REVIEW.md','R25B_CURVES.png','observe_retry.py']
    pp=HERE/'R26_PROPOSAL.json'
    trials.write_new(pp,dict(created_at=trials.now(),round_number=26,actor='active research agent after feedback review',
      feedback_inputs={str((HERE/n).relative_to(REPO)):trials.sha(HERE/n) for n in evidence},
      question='Does preserving nonlinear teacher curvature or constraining routing alone avoid the failed output-linearity prior?',
      mechanisms=['Training-only Product teacher curvature prior','Attention routing midpoint JS consistency'],
      falsifiers=['No recovery relative to matched R24 parent','No gain against complete local strong pipeline'],
      official_score=None,confirmation_used=False,automatic_parameter_rotation=False))
    jobs=[];receipts=[];selections=[]
    for group in post['groups']:
        ctx=group['context'];fold=ctx['split']
        oldgroup=next(g for g in prior['groups'] if g['context']==ctx)
        parent=next(p['parent_id'] for p in oldgroup['proposals'] if p['family']=='relations')
        oldjob=next(j for j in trials.read(HERE/'R25B_SPEC.json')['jobs'] if j['id']==fold+'_attention_consistency')
        base={k:v for k,v in oldjob['recipe'].items() if k!='consistency_weight'}
        candidates=[('teacher_curvature','attention_teacher_curvature.py',dict(consistency_weight=1.)),
                    ('routing_consistency','attention_routing_consistency.py',dict(routing_consistency_weight=1.))]
        proposals=[];sources={}
        for name,filename,extra in candidates:
            ident=fold+'_'+name;module=HERE/filename
            jobs.append(dict(id=ident,fold=fold,seed=ctx['seed'],module_path=str(module.relative_to(REPO)),
              source_paths=[str(module.relative_to(REPO))],recipe={**base,**extra},deployment='time',
              comparison_name=name,hypothesis=name+' after R25 output constraint worsened fit and held-out error',
              historical_parent=oldjob['historical_parent'],estimate_gib=1.1))
            proposals.append(dict(id=ident,family='relations',context=ctx,parent_id=parent,
                                 created_at=trials.now(),round_number=26))
            sources[ident]=dict(before=(HERE/'attention_consistency.py').read_text('utf8'),
                               after=module.read_text('utf8'),entrypoints=['fit_predict'])
        decision=policy.propose(group['history'],proposals,sources,group['policy_after'],capacity=2)
        selections+=decision['selected']
        receipts.append(dict(context=ctx,history=group['history'],policy_before=group['policy_after'],
                             proposals=proposals,decision=decision))
    po=HERE/'R26_POLICY_SELECTION.json'
    trials.write_new(po,dict(groups=receipts,policy_source_sha256=trials.sha(HERE/'policy.py'),
      upstream_feedback_sha256=trials.sha(HERE/'R25B_POLICY_POST.json'),validated_policy_improvement=False))
    selection=HERE/'R26_SELECTION.json'
    trials.write_new(selection,dict(selected_job_ids=selections,policy_path=str((HERE/'policy.py').relative_to(REPO)),
      policy_sha256=trials.sha(HERE/'policy.py'),policy_output_path=str(po.relative_to(REPO)),policy_output_sha256=trials.sha(po)))
    spec=HERE/'R26_SPEC.json'
    trials.write_new(spec,dict(id='r26',output_dir=str((HERE/'runs/r26').relative_to(REPO)),
      proposal_path=str(pp.relative_to(REPO)),selection_path=str(selection.relative_to(REPO)),
      jobs=jobs,prior_fit_jobs=12,max_fits=42,deadline='2026-09-28T01:06:00+08:00'))
    manifest=trials.freeze(spec)
    print(json.dumps(dict(run=manifest['spec']['output_dir'],selected=manifest['selected_job_ids'])))

if __name__=='__main__':main()
