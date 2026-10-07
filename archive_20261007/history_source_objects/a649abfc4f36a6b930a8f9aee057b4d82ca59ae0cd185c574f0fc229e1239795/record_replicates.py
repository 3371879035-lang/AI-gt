"""Record fixed-seed replication feedback without treating it as a new search family."""
from pathlib import Path
import json,sys
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
sys.path.insert(0,str(HERE));import trials_v2 as t,policy

def main():
    all_groups=[]
    for stage,seed in [('r27a',260928),('r27b',260929)]:
        run=HERE/'runs'/stage;fb=t.read(run/'FEEDBACK.json');spec=t.read(HERE/(stage.upper()+'_SPEC.json'))
        jobs={j['id']:j for j in spec['jobs']}; records=[]
        for row in fb['rows']:
            if row['status']!='completed': continue
            job=jobs[row['id']]
            ctx={'baseline':'ProductAugmented_322','split':job['fold'],'seed':seed,
                 'metric':'joint_wmape_score_v1','evidence_group':
                 '70af9659a9a11eaf56c016a4e04cbb043c0da8be1042311d46fa94ab97ab2ff9' if job['fold']=='dev0' else
                 'be955252efff4d5c8cd147e453f61072ace785c0ac93250cd6337bb843e3f5ff'}
            result=json.loads((run/'jobs'/row['id']/'result.json').read_text('utf8'))
            records.append(dict(id=row['id'],family='relations',component=row['id'],context=ctx,
              parent_id=None,mechanism_control=job.get('mechanism_control'),round_number=27,attempt=stage,
              created_at=result['started_at'],completed_at=result['completed_at'],
              status='completed',delta=row['delta_strong'],seconds=row['seconds'],split_role='development',official_score=None,
              result_sha256=row['result_sha256'],result_path=str((run/'jobs'/row['id']/'result.json').relative_to(REPO))))
        state=policy._state(None); after=policy.update(state,[],records)
        group=dict(context=records[0]['context'],policy_before=state,policy_after=after,new_records=records,
                   history=[],repeat_group='r26_routing_fixed_seed_replication')
        t.write_new(HERE/(stage.upper()+'_POLICY_POST.json'),dict(stage=stage,round_number=27,groups=[group],
          verification_only=True,validated_policy_improvement=False,policy_source_sha256=t.sha(HERE/'policy.py')))
        all_groups.append(group)
    t.write_new(HERE/'R27_REVIEW.json',dict(created_at=t.now(),groups=all_groups,
      conclusion='Routing consistency R26 advantage did not reproduce on fixed seeds; stop this branch.',
      pooled_parent_and_child_not_combined_across_contexts=True,official_score=None))
    print(json.dumps({'stages':['r27a','r27b'],'records':sum(len(g['new_records']) for g in all_groups)}))
if __name__=='__main__':main()
