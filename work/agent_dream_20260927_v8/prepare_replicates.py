"""Two predeclared matched-seed checks, not new structural discoveries."""
from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
sys.path.insert(0,str(HERE))
import trials_v2 as t,policy

def main():
    observed=t.read(HERE/'R26_RESULTS.json')
    rows=[r for r in observed['rows'] if r['id'].endswith('routing_consistency')]
    t.require(len(rows)==2 and all(r['delta_parent']>0 for r in rows),'No two-fold parent gain to repeat')
    post=t.read(HERE/'R26_POLICY_POST.json')
    source=HERE/'attention_routing_consistency.py'
    repeat=policy.fingerprint(dict(source_sha256=t.sha(source),comparison='weight1 vs exact zero-weight R24 parent',
                                   deployment='time',only_seed_changes=True))
    for stage,seed,prior in [('r27a',260928,16),('r27b',260929,20)]:
        pp=HERE/(stage.upper()+'_PROPOSAL.json')
        t.write_new(pp,dict(created_at=t.now(),round_number=27,actor='active researcher repeating observed R26 mechanism',
          question='Does the small two-fold parent gain survive two additional fixed seeds?',
          verification_only=True,new_structure=False,repeat_group=repeat,predeclared_seeds=[260928,260929],
          official_score=None,confirmation_used=False,
          feedback_inputs={str((HERE/n).relative_to(REPO)):t.sha(HERE/n) for n in
              ['R26_RESULTS.json','R26_POOLED.json','R26_POLICY_POST.json','R26_CURVES.png']}))
        jobs=[];receipts=[];chosen=[]
        for group in post['groups']:
            fold=group['context']['split'];ctx={**group['context'],'seed':seed}
            old=next(j for j in t.read(HERE/'R26_SPEC.json')['jobs'] if j['id']==fold+'_routing_consistency')
            root=stage+'_'+fold;parent=root+'_parent';child=root+'_routing'
            for weight,ident in [(0.,parent),(1.,child)]:
                jobs.append(dict(id=ident,fold=fold,seed=seed,module_path=str(source.relative_to(REPO)),
                  source_paths=[str(source.relative_to(REPO))],recipe={**old['recipe'],'routing_consistency_weight':weight},
                  deployment='time',comparison_name='routing' if weight else 'parent',
                  hypothesis='Fixed paired seed replication, not a new architecture or validation dataset',
                  mechanism_control=parent if weight else None,estimate_gib=1.1,repeat_group=repeat))
            proposal=dict(id=child,family='relations',context=ctx,parent_id=None,created_at=t.now(),round_number=27,
                          verification_only=True,repeat_group=repeat)
            # No old seed is misrepresented as an exact-context parent. The fresh
            # zero-weight job supplies that control; prior policy settings carry
            # forward, while cross-seed outcomes remain absent from this menu.
            decision=policy.propose([], [proposal],None,group['policy_after'],capacity=1)
            chosen+=decision['selected']
            receipts.append(dict(context=ctx,history=[],policy_before=group['policy_after'],proposals=[proposal],
              decision=decision,upstream_feedback_context=group['context'],new_seed_exact_history_empty=True))
        po=HERE/(stage.upper()+'_POLICY_SELECTION.json')
        t.write_new(po,dict(groups=receipts,upstream_feedback_sha256=t.sha(HERE/'R26_POLICY_POST.json'),
                            verification_only=True,validated_policy_improvement=False))
        sp=HERE/(stage.upper()+'_SELECTION.json')
        t.write_new(sp,dict(selected_job_ids=chosen,policy_path=str((HERE/'policy.py').relative_to(REPO)),
          policy_sha256=t.sha(HERE/'policy.py'),policy_output_path=str(po.relative_to(REPO)),policy_output_sha256=t.sha(po)))
        spec=HERE/(stage.upper()+'_SPEC.json')
        t.write_new(spec,dict(id=stage,output_dir=str((HERE/'runs'/stage).relative_to(REPO)),
          proposal_path=str(pp.relative_to(REPO)),selection_path=str(sp.relative_to(REPO)),jobs=jobs,
          prior_fit_jobs=prior,max_fits=42,deadline='2026-09-28T01:06:00+08:00'))
        manifest=t.freeze(spec)
        print(json.dumps(dict(run=manifest['spec']['output_dir'],selected=manifest['selected_job_ids'])))

if __name__=='__main__':main()
