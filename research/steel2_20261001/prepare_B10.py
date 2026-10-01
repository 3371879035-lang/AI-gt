"""Review actual unrolled feedback; change to sign/severity distribution learning."""
from pathlib import Path
import runner
ROOT=Path(__file__).resolve().parent
summary=runner.read(ROOT/'LOCAL_SUMMARY.json')
rows=[s for s in summary['summaries'] if s['experiment_id'].startswith(('S2_C050','S2_C051','S2_C052'))]
if len(rows)!=3 or not all(s['completed'] for s in rows):raise ValueError('B09 incomplete')
observations=[]
for p in sorted((ROOT/'results').glob('S2_C05[012]*.json')):
    r=runner.read(p);curves=runner.read(r['curves_path'])['selection']
    observations.append({'experiment':r['experiment_id'],'fold':r['split'],'selected_settings':r['selected_settings'],
        'curve_checkpoints':[curves[0],curves[len(curves)//2],curves[-1]],
        'same_weights_step_ablation':r['same_weights_step_ablation'],
        'score_delta_same_W07_parent':r['metrics']['score_delta_vs_same_local_parent']})
runner.save(ROOT/'B09_FEEDBACK_REVIEW.json',{'time':runner.now().isoformat(),'summaries':rows,'representative_curves':observations,
    'diagnosis':['W07 parent reconstruction was valid and identical to the separate reference; these are actual W07-child comparisons, not a T2 gain claim.',
        'K3 physical feedback learned lower train error; Attention dev0 training MAE falls 4.636 to 3.971 while selection worsens 5.000 to 5.503. Independent encoding also fails to generalize.',
        'One fold chooses epoch zero; the other folds choose early epochs. PC target/latent motion and energy descent are real, but tiny opposite-sign fold deltas yield negative same-parent means.',
        'Amortized control exhibits the same train/selection gap. Neither indirect density supervision nor direct K3 LAD resolves the residual generalization problem.',
        'Retire these recipes without increasing depth, epochs or seeds. B10 changes the predicted object to train-defined residual sign/severity probabilities and metric-aligned conditional median.',
        'Parallel time categories, ordered cumulative thresholds and joint Iron/Time categories distinguish distribution factorization. Unknown query Iron is marginalized, never supplied as truth.'],
    'official_scores_used':False,'historical_development_reused':True,'unseen_confirmation_used':False})
history=[s['experiment_id'] for s in summary['summaries']];experiments=[]
for i,(eid,mode) in enumerate([('S2_C053_W07TimeSeverityDistribution','time_categories'),
                              ('S2_C054_W07OrdinalCDFDistribution','ordered_thresholds'),
                              ('S2_C055_W07JointTargetCategories','joint_categories')]):
    edits=['supervision/residual_sign_severity_distribution','inference/'+mode+'_median']
    experiments.append({'experiment_id':eid,'mechanism_id':eid,'family':'ordinal_residual_distribution',
        'parent_id':'W07b_19_unique_members_fold_internal_calibration_v1','parent_bundle_directory':'data/parents_w07',
        'mechanism_parent_experiment':'S2_C050_W07AttentionUnrolledTargetPC',
        'config':{'family':'ordinal_residual_distribution','mode':mode,'bins':7,'max_epochs':300,'task_weights':[0,1]},
        'folds':['dev0','dev1','dev2'],'seeds':[261001],
        'hypothesis':'A sign/severity conditional distribution may expose residual information obscured by a point LAD update; cumulative ordering and joint-target marginalization are distinct factorizations, selected by internal Time MAE.',
        'structural_edit':'; '.join(edits),'component_edits':edits,'tags':['independent','distribution_factorization'],
        'priority':i,'experiment_order':53+i,'estimated_cost_seconds':300,'observed_history_ids':history,
        'external_evidence_refs':['B09_FEEDBACK_REVIEW.json','B08_PARENT_PREPARATION_REVIEW.json'],
        'claims_scope':'LOCAL ONLY; reused dev single seed; trained residual categories are statistical bins, not claimed real furnace regimes; no external weights or query labels'})
runner.save(ROOT/'proposals/B10_W07_residual_distribution.json',{'batch':'S2_B10','created_at':runner.now().isoformat(),'experiments':experiments})
state=runner.read(ROOT/'SUPERVISOR_STATE.json')
state['reviewed_jobs']=sorted(set(state['reviewed_jobs']+[p.stem for p in (ROOT/'status').glob('S2_C05[012]*.json') if runner.read(p)['status']=='completed']))
state.update(status='B10_TESTED_READY_TO_QUEUE',research_state='RESIDUAL_SIGN_SEVERITY_DISTRIBUTION',latest_review='B09_FEEDBACK_REVIEW.json',training_is_not_currently_running=True)
runner.save(ROOT/'SUPERVISOR_STATE.json',state)
print({'reviewed_jobs':len(state['reviewed_jobs']),'new_structural_distributions':len(experiments)})
