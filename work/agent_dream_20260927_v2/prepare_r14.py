"""One evidence-authored next mechanism plus separately frozen size diagnosis."""
import importlib.util
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
STAGE=HERE.parent/'structural_dream_20260927_r14_graph'
sys.path.insert(0,str(STAGE))
s=importlib.util.spec_from_file_location('_graph_research',STAGE/'research.py');r=importlib.util.module_from_spec(s);s.loader.exec_module(r)

def main():
    protocol=r.prepare();created=r.now();candidates=[];proposals=[]
    history=[]
    context=dict(baseline=protocol['baseline'],split='dev0',seed=260927,metric='joint_wmape_score_v1',evidence_group=protocol['evidence_group'])
    for stage in ('structural_dream_20260927_r12_roots','structural_dream_20260927_r13_children'):
        run=HERE.parent/stage/'runs/dev0';f=r.read(run/'FEEDBACK.json')
        if f['status']!='completed': raise ValueError('Read completed feedback first')
        for row in f['rows']:
            path=run/'jobs'/row['id']/'result.json';z=r.read(path);j=z['proposal'];d=z['active_target_diagnostics']
            history.append(dict(id=j['id'],status='completed',split_role='development',context=context,
                family=j['module'],component=j['id'],parent_id=j.get('parent_id'),mechanism_control=j['mechanism_control'],
                created_at=j['frozen_at'],completed_at=z['completed_at'],delta=row['signed_delta_score'],
                gap=50*(d['evaluation_wmape']-d['training_wmape']),seconds=z['seconds'],
                result_path=path.relative_to(REPO).as_posix(),result_sha256=r.sha(path)))
    for seed in (260927,260928):
        for mode in ('declared','random','learned'):
            candidates.append(dict(id=f'{mode}_{seed}',module='neural',kind='candidate',seed=seed,
                mechanism_control=f'declared_{seed}',required_job_ids=([f'random_{seed}'] if mode=='learned' else []),
                hypothesis='Learn which three feature relations carry cross-fitted Time errors, holding correction capacity fixed.',
                recipe=dict(family='learned_sparse_graph',graph_mode=mode)))
    r.write(STAGE/'CANDIDATES.json',candidates);r.freeze(candidates)
    for seed in (260927,260928):
        c={**context,'seed':seed}
        proposal=dict(id=f'learned_sparse_topology_{seed}',family='learned_topology',component='supervised_edge_selector',
            parent_id=None,based_on=([h['id'] for h in history] if seed==260927 else []),
            created_at=created,split_role='development',uses_confirmation=False,context=c,
            hypothesis='Memory and masked-feature repair did not transfer. Fixed sparse graph history had positive but small signals; test training-supervised topology instead of wider attention.',
            falsifier='Learned graph fails paired declared/random controls across frozen seeds, or topology changes do not transfer beyond internal fit loss.',
            operations=['learn symmetric sparse topology from training cross-fitted Time error','reset and fit same-capacity fixed graph correction'],
            batch_path=(STAGE/'runs/dev0/BATCH.json').relative_to(REPO).as_posix(),candidate_job_ids=[f'learned_{seed}'])
        request=dict(schema_version=1,round_id=f'r14_dev0_s{seed}',cutoff=r.now(),proposal_budget=1,context=c,
            policy=dict(id='v2_lineage_causal',stall_patience=2,edit_budget=2,protected_novel_slots=1),
            history=history if seed==260927 else [],proposals=[proposal],resource_policy={})
        r.write(HERE/f'R14_REQUEST_{seed}.json',request)
    r.write(HERE/'R14_RESEARCH_DECISION.json',dict(created_at=created,
        feedback_sha256={s:r.sha(HERE.parent/s/'runs/dev0/FEEDBACK.json') for s in ('structural_dream_20260927_r12_roots','structural_dream_20260927_r13_children')},
        observations=['memory three-role correction lost on dev0; six-role repair selected zero correction',
                      'masked reconstruction loss improvement did not persist over direct-path random control',
                      'R09 structural local mean improvement was small; training-size sensitivity not yet known'],
        next_mechanism='supervised sparse topology; fixed 3 undirected edges and identical correction capacity',
        independent_diagnostic='same validation, nested1377/full2065, freshly refit complete MDV2/Product/R09',
        policy_limit='One justified new mechanism in real menu: tests verify subset/order; no production policy-selection superiority claimed.',
        official_reward_used=False,rl_enabled=False,competition_test_read=False))
    print('Frozen 6 graph arms + 2 references; size diagnostic has 2 independent full-pipeline jobs.')
if __name__=='__main__': main()
