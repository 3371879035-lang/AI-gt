"""Real result review and retrospective scheduling replay of observed branches.

Unknown structural edits retain unknown scores. Folds are repeated development
partitions, not independent discovery worlds. Codex authors the next proposal.
"""
from pathlib import Path
import argparse,hashlib,itertools,json
import numpy as np
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text('utf-8'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
def review(round_id):
    proposal=read(ROOT/'proposals'/f'{round_id}.json');rows=[];complete=[]
    for cfg in proposal['configs']:
        paths=[ROOT/'results'/f"{round_id}_{cfg['id']}_{fold}"/'RESULT.json' for fold in ('dev0','dev1','dev2')]
        if not all(p.exists() for p in paths):continue
        values=[read(p) for p in paths]
        gaps=[r['metrics']['wmape_time']-r['training_leave_self_out_wmape_time'] for r in values]
        row={'id':cfg['id'],'family':cfg['family'],'fold_deltas':[r['score_delta'] for r in values],
             'mean_delta':float(np.mean([r['score_delta'] for r in values])),
             'worst_fold_delta':float(min(r['score_delta'] for r in values)),
             'mean_train_to_outer_wmape_gap':float(np.mean(gaps)),
             'selected_settings':[r['selected_settings'] for r in values],
             'total_cpu_job_wall_seconds':float(sum(r['elapsed_seconds'] for r in values)),
             'reference_shuffle_diagnostics':[r['diagnostics'] for r in values],
             'evidence_files':[str(p.relative_to(ROOT)) for p in paths],'config':cfg}
        rows.append(row);complete.append(cfg['id'])
    failed=[str(p.relative_to(ROOT)) for p in (ROOT/'results').glob(round_id+'_*/FAILED.json')]
    tree={'round':round_id,'root':'fold-local T2, official training data only','branches':rows,'unknown_scores_not_fabricated':True,
          'causal_proposal':proposal['causal_reason'],'complete_families':complete,'failed':failed}
    save(ROOT/f'{round_id}_DISCOVERY_TREE.json',tree)
    replays=[]
    # Sequential retrospective replay only. Measured concurrent costs are noisy:
    # this is a scheduling diagnostic, not a claim of exact counterfactual cost.
    if len(rows)>1:
        for ordering in itertools.permutations(rows):
            elapsed=0.;best=0.;trajectory=[]
            for row in ordering:
                elapsed+=row['total_cpu_job_wall_seconds'];best=max(best,row['mean_delta'])
                trajectory.append({'completed':row['id'],'estimated_seconds':elapsed,'best_mean_delta':best})
            replays.append({'order':[r['id'] for r in ordering],'trajectory':trajectory})
    report={'round':round_id,'rows':rows,'all_expected_results':len(rows)==len(proposal['configs']) and not failed,
            'failed':failed,'policy_replays':replays,'replay_scope':'Observed branches only; measured concurrent runtime used for retrospective diagnostics, not exact novel-branch simulation.',
            'independent_historical_worlds':0,'historically_reused_folds':True,'official_scores_used_as_reward':False,
            'next_proposal_author':'Codex after reading complete metrics and representative curves',
            'automatic_parameter_rotation_called_self_research':False}
    save(ROOT/f'{round_id}_REVIEW.json',report)
    print(json.dumps({'round':round_id,'all_expected_results':report['all_expected_results'],'rows':rows,'failed':failed},ensure_ascii=False,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--round',required=True);review(p.parse_args().round)
