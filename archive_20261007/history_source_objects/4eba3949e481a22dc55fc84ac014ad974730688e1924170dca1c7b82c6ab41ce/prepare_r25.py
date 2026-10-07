"""First new structures authored after complete-pipeline OOF diagnosis, not a sweep."""
from pathlib import Path
import json,sys
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
sys.path.insert(0,str(HERE))
import policy,trials,pipeline_oof

def main():
    source=policy.import_latest(REPO)
    proposal=dict(created_at=trials.now(),round_number=25,actor='active research agent',
      feedback_inputs={str(p.relative_to(REPO)):trials.sha(p) for p in
       (HERE/'PIPELINE_DIAGNOSIS.json',HERE/'DIAGNOSIS_REVIEW.md',HERE/'POLICY_AUDIT.json',HERE.parent/'agent_dream_20260927_v7/OBSERVED_r24.json')},
      question='Can legal inputs predict shared final-pipeline residuals, or can local interpolation consistency repair Attention generalization?',
      mechanisms=['Final two-target OOF residual supervision with rank-one vs rank-two smooth correction',
                  'Same-spout train-neighbour midpoint consistency for the exact sample-Attention parent'],
      falsifiers=['No paired gain against the same-context control and strong local baseline',
                  'Training-only gain or one-fold-only improvement does not justify submission'],
      official_score=None,confirmation_used=False,automatic_parameter_rotation=False)
    pp=HERE/'R25_PROPOSAL.json';trials.write_new(pp,proposal)
    dependencies=[str((REPO/p).relative_to(REPO)) for p in pipeline_oof.MODEL_SOURCES]
    cache=HERE/'pipeline_cache'
    dependencies += [pipeline_oof.SELF,pipeline_oof.RESIDUAL_RECIPE,pipeline_oof.PRODUCT_MANIFEST]
    dependencies += [str(p.relative_to(REPO)) for p in cache.rglob('*') if p.is_file() and
                     ('source_snapshot' not in p.parts and 'scheduler' not in p.parts)]
    jobs=[];selections=[];receipts=[];contexts={}
    for fold in ('dev0','dev1'):
        group=next(g for g in source['groups'] if g['context']['split']==fold and g['context']['seed']==260927)
        ctx=group['context'];contexts[fold]=ctx
        state=policy.update(None,[],group['records'])
        parent_run=REPO/f'work/structural_dream_20260927_r24_relation_control/runs/{fold}'
        old=trials.read(parent_run/'BATCH.json')
        parent=next(j for j in old['jobs'] if j['id']=='sample_attention')
        pid=next(r['id'] for r in group['records'] if r['result_path']==str((parent_run/'jobs/sample_attention/result.json').relative_to(REPO)).replace('\\','/'))
        names={'rank2':f'{fold}_joint_full','rank1':f'{fold}_joint_shared','attention':f'{fold}_attention_consistency'}
        for rank in (2,1):
            jobs.append(dict(id=names['rank'+str(rank)],fold=fold,seed=260927,
              module_path=str((HERE/'joint_residual.py').relative_to(REPO)),
              source_paths=dependencies+[str((HERE/'joint_residual.py').relative_to(REPO))],
              recipe=dict(family='final_joint_residual',fold=fold,rank=rank),deployment='both',
              hypothesis='Test learnability of shared two-target final-mixture error; fixed basis and regularization, no outer tuning.',
              mechanism_control=names['rank2'] if rank==1 else None,estimate_gib=2.))
        jobs.append(dict(id=names['attention'],fold=fold,seed=260927,
           module_path=str((HERE/'attention_consistency.py').relative_to(REPO)),
           source_paths=[str((HERE/'attention_consistency.py').relative_to(REPO))],
           recipe={**parent['recipe']['base_recipe'],'consistency_weight':1.},deployment='time',
           hypothesis='Same-spout local interpolation consistency may constrain the high-variance dynamic relation mapping without adding architecture capacity.',
           historical_parent=dict(run_dir=str(parent_run.relative_to(REPO)),id='sample_attention'),estimate_gib=1.1))
        proposals=[dict(id=names['rank1'],family='final_joint_residual',context=ctx,parent_id=None,
                        created_at=trials.now(),round_number=25),
                   dict(id=names['attention'],family='relations',context=ctx,parent_id=pid,
                        created_at=trials.now(),round_number=25)]
        sources={names['attention']:dict(before=(REPO/'work/structural_dream_20260927_r24_relation_control/relations.py').read_text('utf8'),
                      after=(HERE/'attention_consistency.py').read_text('utf8'),entrypoints=['fit_predict']),
                 names['rank1']:dict(before=(REPO/'work/structural_dream_20260927_r19_oof_mix/neural.py').read_text('utf8'),
                      after=(HERE/'joint_residual.py').read_text('utf8'),entrypoints=['fit_predict'])}
        decision=policy.propose(group['records'],proposals,sources,state,capacity=2)
        selections += decision['selected']
        receipts.append(dict(context=ctx,policy_before=state,proposals=proposals,decision=decision,history=group['records']))
    policy_out=HERE/'R25_POLICY_SELECTION.json'
    trials.write_new(policy_out,dict(groups=receipts,source_sha256=source['input_sha256'],
       policy_source_sha256=trials.sha(HERE/'policy.py'),validated_policy_improvement=False,
       note='Both evidence-based mechanisms admitted; no claim that allocating this two-proposal menu distinguishes every policy.'))
    selected=HERE/'R25_SELECTION.json'
    trials.write_new(selected,dict(selected_job_ids=selections,policy_path=str((HERE/'policy.py').relative_to(REPO)),
      policy_sha256=trials.sha(HERE/'policy.py'),policy_output_path=str(policy_out.relative_to(REPO)),policy_output_sha256=trials.sha(policy_out)))
    spec=HERE/'R25_SPEC.json'
    trials.write_new(spec,dict(id='r25',output_dir=str((HERE/'runs/r25').relative_to(REPO)),
      proposal_path=str(pp.relative_to(REPO)),selection_path=str(selected.relative_to(REPO)),
      jobs=jobs,prior_fit_jobs=0,max_fits=42,deadline='2026-09-28T01:06:00+08:00'))
    manifest=trials.freeze(spec)
    print(json.dumps(dict(run=manifest['spec']['output_dir'],selected=manifest['selected_job_ids']),ensure_ascii=False))

if __name__=='__main__':main()
