"""Training-only complement calibration after a diagnostic, never dev weight tuning."""
import importlib.util
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];WORK=HERE.parent
STAGE=WORK/'structural_dream_20260927_r19b_oof_mix'
target=STAGE/'research.py'
if not target.exists():
    t=(WORK/'structural_dream_20260927_r17_roots/research.py').read_text(encoding='utf-8')
    t=t.replace("    paths = list(HERE.glob('*.py')) + list(NIGHT.glob('*.py')) + [CURRENT_MODEL]",
                "    paths = list(HERE.glob('*.py')) + list(NIGHT.glob('*.py')) + [CURRENT_MODEL, HERE.parent/'structural_dream_20260927_r17_roots/neural.py']")
    target.write_text(t,encoding='utf-8')
sys.path.insert(0,str(STAGE))
s=importlib.util.spec_from_file_location('_r19bresearch',target);r=importlib.util.module_from_spec(s);s.loader.exec_module(r)

def main():
    diagnostic=HERE/'COMPLEMENT_DIAGNOSTIC.json';created=r.now()
    r.write(HERE/'R19B_DECISION.json',dict(created_at=created,diagnostic_sha256=r.sha(diagnostic),
        observations='Separate constant-leaf tree Iron directional loss slopes negative on both reused folds. Standalone weakness does not establish lack of complementarity.',
        adaptive_limitation='Family/target proposed after reused development diagnostics. Outer rows still are not fresh confirmation.',
        frozen_method='Three inner OOF folds; freshly fit full V20Y and two R17 separate soft trees per fold. Exact convex MAE coefficient on training Iron OOF predictions; refit on outer train.',
        coefficient_range=[0,1],no_outer_weight_fitting=True,
        target='Iron only; Time kept at same-row Product/MDV2 reference',
        fixed_tree_seeds=[260927,260928],fixed_calibration_split_seed=260927,
        predeclared_next='Positive pooled Iron improvement proceeds to an already declared larger-size sensitivity contract. Otherwise no submission and no weight sweep.',
        official_reward_used=False))
    for fold in ('dev0','dev1'):
        r.FOLD=fold;r.RUN=STAGE/'runs'/fold;p=r.prepare()
        jobs=[dict(id=name,module='neural',kind='candidate',seed=260927,mechanism_control='fresh_iron_control',
              hypothesis='New independent Iron structure may complement the historical predictor when its coefficient is learned only inside training.',
              recipe=dict(mode=mode),**({'parent_id':'tree_separate_260927'} if mode=='oof_mix' else {}))
              for name,mode in [('fresh_iron_control','baseline'),('iron_oof_mix','oof_mix')]]
        r.write(STAGE/f'CANDIDATES_{fold}.json',jobs);r.freeze(jobs)
        context=dict(baseline=p['baseline'],split=fold,seed=260927,metric='joint_wmape_score_v1',evidence_group=p['evidence_group'])
        old=WORK/'structural_dream_20260927_r17_roots/runs'/fold;feedback=r.read(old/'FEEDBACK.json');history=[]
        for row in feedback['rows']:
            path=old/'jobs'/row['id']/'result.json';z=r.read(path);j=z['proposal']
            if j['seed']!=260927:continue
            d=z['active_target_diagnostics']
            history.append(dict(id=j['id'],status='completed',split_role='development',context=context,
                family='dual_target_soft_partition' if j['recipe']['family']=='soft_tree' else 'inverse_joint_decoder',
                component=j['id'],parent_id=None,mechanism_control=j['mechanism_control'],created_at=j['frozen_at'],
                completed_at=z['completed_at'],delta=row['signed_delta_score'],gap=50*(d['evaluation_wmape']-d['training_wmape']),
                seconds=z['seconds'],result_path=path.relative_to(REPO).as_posix(),result_sha256=r.sha(path)))
        prop=dict(id='honest_iron_complement',family='dual_target_soft_partition',component='training_only_oof_complement',
            parent_id='tree_separate_260927',based_on=['tree_separate_260927'],created_at=created,
            split_role='development',uses_confirmation=False,context=context,
            hypothesis='Iron has a consistent local complement direction; test transfer of a training-OOF-only coefficient.',
            falsifier='OOF selected weight fails outer pooled Iron baseline; no rescue by fitting an outer weight.',
            operations=['learn convex Iron coefficient from fresh inner OOF predictions'],
            batch_path=(r.RUN/'BATCH.json').relative_to(REPO).as_posix(),candidate_job_ids=['iron_oof_mix'])
        r.write(HERE/f'R19B_REQUEST_{fold}.json',dict(schema_version=1,round_id=f'r19b_{fold}',cutoff=r.now(),proposal_budget=1,
            context=context,policy=dict(id='v2_lineage_causal',stall_patience=2,edit_budget=2,protected_novel_slots=1),
            history=history,proposals=[prop],resource_policy={}))
    print('Frozen8 jobs: 2 complete OOF Iron pipelines, 2 fresh Iron controls, 4 Product references.')

if __name__=='__main__':main()
