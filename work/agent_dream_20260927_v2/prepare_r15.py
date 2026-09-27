"""Causal child authored after completed R14: retain the graph used for stopping."""
import importlib.util
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
STAGE=HERE.parent/'structural_dream_20260927_r15_topology_transfer'
PARENT=HERE.parent/'structural_dream_20260927_r14_graph/runs/dev0'
sys.path.insert(0,str(STAGE))
s=importlib.util.spec_from_file_location('_transfer_research',STAGE/'research.py');r=importlib.util.module_from_spec(s);s.loader.exec_module(r)

def main():
    f=r.read(PARENT/'FEEDBACK.json')
    if f['status']!='completed':raise ValueError('Parent still incomplete')
    p=r.prepare();created=r.now();candidates=[]
    for seed in (260927,260928):
        for mode in ('refit','freeze_inner'):
            candidates.append(dict(id=f'{mode}_{seed}',module='neural',kind='candidate',seed=seed,
                parent_id=f'learned_{seed}',mechanism_control=f'refit_{seed}',
                hypothesis='Changing two of three edges after choosing stopping epochs may impair transfer; preserve the inner graph while keeping training/cost fixed.',
                recipe=dict(family='learned_sparse_graph',graph_mode='learned',topology_transfer=mode)))
    r.write(STAGE/'CANDIDATES.json',candidates);r.freeze(candidates)
    for seed in (260927,260928):
        context=dict(baseline=p['baseline'],split='dev0',seed=seed,metric='joint_wmape_score_v1',evidence_group=p['evidence_group'])
        history=[]
        for row in f['rows']:
            path=PARENT/'jobs'/row['id']/'result.json';z=r.read(path);j=z['proposal'];d=z['active_target_diagnostics']
            if j['seed']!=seed:continue
            history.append(dict(id=j['id'],status='completed',split_role='development',context=context,
                family='learned_topology',component=j['id'],parent_id=None,mechanism_control=j['mechanism_control'],
                created_at=j['frozen_at'],completed_at=z['completed_at'],delta=row['signed_delta_score'],
                gap=50*(d['evaluation_wmape']-d['training_wmape']),seconds=z['seconds'],
                result_path=path.relative_to(REPO).as_posix(),result_sha256=r.sha(path)))
        proposal=dict(id=f'fixed_topology_transfer_{seed}',family='learned_topology',component='topology_stopping_consistency',
            parent_id=f'learned_{seed}',based_on=[f'learned_{seed}'],created_at=created,
            split_role='development',uses_confirmation=False,context=context,
            hypothesis='Both seeds changed two of three edges between inner stopping and final fit; worse seed chose 50 epochs on a different graph.',
            falsifier='Keeping the inner graph cannot recover paired transfer across both seeds; stop this selector mechanism rather than enlarging it.',
            operations=['retain inner learned topology for final correction refit'],
            batch_path=(STAGE/'runs/dev0/BATCH.json').relative_to(REPO).as_posix(),candidate_job_ids=[f'freeze_inner_{seed}'])
        request=dict(schema_version=1,round_id=f'r15_dev0_s{seed}',cutoff=r.now(),proposal_budget=1,context=context,
            policy=dict(id='v2_lineage_causal',stall_patience=2,edit_budget=2,protected_novel_slots=1),
            history=history,proposals=[proposal],resource_policy={})
        r.write(HERE/f'R15_REQUEST_{seed}.json',request)
    r.write(HERE/'R15_RESEARCH_DECISION.json',dict(created_at=created,parent_feedback_sha256=r.sha(PARENT/'FEEDBACK.json'),
        parent_results={f'learned_{s}':r.sha(PARENT/'jobs'/f'learned_{s}'/'result.json') for s in (260927,260928)},
        observed_edges_retained=1,edge_budget=3,parent_inner_selected_epochs=[4,50],
        parent_paired_deltas=[.004114677473140205,-.01092788501597397],
        hypothesis='Topology replacement after stopping selection may explain instability; this is not yet a demonstrated cause.',
        action='Freeze inner topology, retain final full-data main and OOF supervision; replay exact parent as control.',
        stop_rule='No consistent paired recovery => stop current selector family; do not add capacity.',
        official_scores_used=False))
    print('Frozen real-feedback child with two seeds and exact parent replay.')
if __name__=='__main__':main()
