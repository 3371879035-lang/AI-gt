"""Post-freeze evidence assembly; does not change the selected model."""
from env17 import *
import platform,shutil
other=Path('/mnt/data/round17_package/round17_research_checkpoint')
DEV=json.loads((ROOT17/'results/validation_20261031_42_20261101.json').read_text());CONF=json.loads((ROOT17/'results/validation_731923.json').read_text())
partitions=DEV['partitions']+CONF['partitions'];folds=DEV['folds']+CONF['folds'];means={}
for n in [3,5]:
 rs=[r for r in DEV['partitions'] if r['folds']==n];q=[r for r in CONF['partitions'] if r['folds']==n][0]
 b=np.mean([r['baseline']['score'] for r in rs]);v=np.mean([r['candidate']['score'] for r in rs]);means[str(n)]={'round16':b,'round17':v,'gain':v-b,'gap_to_96_45':96.45-v,'gap_to_96_5':96.5-v,'confirmation':q,'four_seed_mean':float((3*v+q['candidate']['score'])/4)}
rng=np.random.default_rng(170731);bootstrap={};ablation=[]
for n in [3,5]:
 zz=np.load(ROOT17/'results/validation_20261031_42_20261101.npz',allow_pickle=True)
 gains=np.mean([abs(Y-zz[f'{n}fold_{s}_baseline'])-abs(Y-zz[f'{n}fold_{s}_candidate']) for s in SEEDS],axis=0)
 vals=[]
 for k in range(2000):
  ids=rng.integers(0,len(Y),len(Y));vals.append(float(50*np.sum(gains[ids].sum(0)/Y[ids].sum(0))))
 bootstrap[str(n)]={'repetitions':2000,'gain_95_interval':np.quantile(vals,[.025,.975]).tolist(),'scope':'Conditional paired sample bootstrap for fixed predictions, averaging row error differences across reused seeds; excludes refitting and adaptive model selection uncertainty.'}
 for key in ['lattice','anova','additive','old_pair','old_r8']:
  scores=[]
  for s in SEEDS:
   ps=np.zeros_like(Y)
   for k in range(n):
    z=np.load(ROOT17/f'validation/fold_{n}_{s}_{k}.npz');v=z['validation_indices'];steps=json.loads((ROOT17/'frozen17.json').read_text())['steps'][key];ps[v]=z['candidate']/np.exp(z[key]*np.array(steps)[None,:])
   scores.append(pooled_score(ps))
  ablation.append(dict(folds=n,removed=key,score_without=float(np.mean(scores)),difference_full_minus_without=means[str(n)]['round17']-float(np.mean(scores))))
metrics17=dict(version='round17_amplitude_posterior_additive_response',mean_scores=means,partitions=partitions,target_96_45_met_both=all(v['round17']>=96.45 for v in means.values()),target_96_5_met_both=all(v['round17']>=96.5 for v in means.values()),all_eight_partition_scores_improved=all(r['gain']>0 for r in partitions),positive_development_folds=sum(r['gain']>0 for r in DEV['folds']),development_fold_count=24,positive_confirmation_folds=sum(r['gain']>0 for r in CONF['folds']),confirmation_fold_count=8,max_refit_prediction_difference=max(r.get('max_difference_screened',0) for r in folds),bootstrap=bootstrap,ablation=ablation,freeze_sha256=sha(ROOT17/'frozen17.json'),warnings_count=sum(len(r['warnings']) for r in folds),validation_scope='Original six partitions repeatedly reused for model development. Confirmation seed frozen before evaluation but reuses same 2754 labels. Inherited unlabeled public input context includes validation and test inputs.')
(ROOT17/'validation_metrics.json').write_text(json.dumps(metrics17,indent=2))
first=ROOT17/'outputs/result.csv';second=other/'outputs/result.csv'
assert first.read_bytes()==second.read_bytes(),'Independent retraining mismatch'
assert sha(ROOT17/'frozen17.json')==sha(other/'frozen17.json')
rec=dict(prediction_sha256=sha(first),independent_prediction_sha256=sha(second),identical_csv_bytes=True,independent_training_manifest=json.loads((other/'outputs/training_manifest.json').read_text()),original_training_manifest=json.loads((ROOT17/'outputs/training_manifest.json').read_text()),independent_package_directory=str(other),method='Two full fits in distinct directories, each recreating three inner R8 folds and full R16+R17 models. Not merely reload.')
(ROOT17/'reproduction_manifest.json').write_text(json.dumps(rec,indent=2))
summary=dict(families={'centered_ANOVA_kernels':108,'finite_amplitude_posterior':72,'lowrank_tensor_interactions':48,'orthogonal_additive_nuisance':108,'tied_amplitudes':18,'shared_width_profile':16},main_configurations=370,not_independent_full_model_fits=True,baseline_outer_R16_fits=32,baseline_inner_R8_fits=96,nested_weight_probe_extra_R16_fits=9,nested_weight_probe_extra_R8_fits=27,final_new_correction_modules_per_outer_fold=3,full_training_reproductions=2,full_training_extra_R16_fits=2,full_training_extra_R8_fits=6,baseline_cache_reuse='24 baseline outer fits were rebuilt earlier this turn and checked against R16; their fitted models were reused for post-freeze new-module refits. Eight confirmation outer baselines were freshly fitted after freezing.',retained=['finite local time-amplitude lattice posterior with shared widths and current-model offset','centered additive order-one response kernel','orthogonal marginal rank basis with inner-R8 correction proxy','two fixed inherited branch adjustments'],rejected=['higher-order ANOVA products','low-rank higher-order tensor interactions','more complicated tied-amplitude and width posterior variants','nested many-branch weight fitting'],nested_probe_best_score=96.4388921934,nested_probe_baseline=96.4393845580,official_platform_submission_this_round=False,new_official_score=None)
(ROOT17/'experiment_summary.json').write_text(json.dumps(summary,indent=2))
(ROOT17/'official_baseline_feedback.json').write_text(json.dumps(dict(source='User supplied evaluation, not independently submitted in this turn',round=16,split='synthetic_semifinal_v2',samples=548,wmape_iron=0.034067,wmape_time=0.034934,score=96.5499,evaluator_answer_sha256='63a4a952608d07ac11546b19ff40b65fbae246724a2838f5bdca6208f22e6229',submitted_filename='round16_research_predictions.csv',prediction_csv_sha256=sha(R16/'outputs/result.csv'),note='Evaluator answer_sha256 is stored as evaluator metadata, not asserted to be the prediction file hash.'),indent=2))
cache_records=[json.loads(p.read_text()) for p in (ROOT17/'cache').glob('[35]_*.json') if 'nested' not in p.name]
(ROOT17/'baseline_rebuild_evidence.json').write_text(json.dumps(cache_records,indent=2))
print(json.dumps(metrics17,indent=2),flush=True)
