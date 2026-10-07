"""Bounded read-only Steel2 source/provenance audit; never import its code."""
from pathlib import Path
import hashlib, json, datetime

BASE=Path(r'D:\AI+钢铁2')
OUT=Path(__file__).resolve().parent
OLD=BASE/'research/20261001_until20'
R=BASE/'research/20261002_until22'
C=BASE/'research/20261003_causal_reset'
CACHE={}
def sha(p):
    p=Path(p)
    if p not in CACHE:
        h=hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
        CACHE[p]=h.hexdigest()
    return CACHE[p]
def read(p):return json.loads(Path(p).read_text('utf-8'))
def binding(p):return {'path':str(p),'sha256':sha(p)}
def write(name,j):(OUT/name).write_text(json.dumps(j,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')

checks=[]
def check(p,expected,kind):
    p=Path(p); exists=p.is_file(); actual=sha(p) if exists else None
    checks.append({'path':str(p),'kind':kind,'expected':expected,'actual':actual,'pass':exists and actual==expected})
def scope(fit,query,kind):
    checks.append({'kind':kind,'fit_rows':len(fit),'query_rows':len(query),'pass':len(set(fit))==len(fit) and len(set(query))==len(query) and not set(fit)&set(query)})
def raw_parent_scope(raw,fit,query,kind):
    c=raw['canonical_fit']
    checks.append({'kind':kind+'/canonical_scope','pass':c['train_rows']==len(fit) and c['eval_rows']==len(query) and c['fit_labels_only'] is True and c['query_target_fields'] is False and c['fitted_full_data_model_loaded'] is False})
    checks.append({'kind':kind+'/member_count','pass':len(raw['members'])==13 and raw['member_count']==19})
    for m in raw['members']:
        checks.append({'kind':kind+'/member_scope','member':m['job']['id'],'pass':m['fit_idx']==fit and m.get('evaluation_labels_used') is False})

source_refs=[]
for p in [R/'export_requested_e235.py',R/'run_requested_e235.py',R/'deployment_scope.py',
          OLD/'baseline_protocol.py',OLD/'parent_engine/w07/W07_RECIPE.json',
          OLD/'parent_engine/w07/source/distribution.py',
          OLD/'parent_engine/canonical/canonical_parent.py',
          OLD/'parent_engine/canonical/legacy_parent_protocol.py',
          BASE/'research/20261002_structural_reset/prepare_inputs.py']:
    source_refs.append(binding(p))
for dev in range(3):
    jobp=R/f'jobs/E235_WarmExpertSharpness__dev{dev}.json';j=read(jobp)
    for name,digest in j['source_files'].items():check(Path(j['source_directory'])/name,digest,'E235_frozen_source')
    source_refs.append(binding(jobp))
    pp=R/f'data/parents_w07/dev{dev}'
    check(pp/'metadata.json',j['parent_metadata_sha256'],'same_fold_parent_metadata')
    check(pp/'predictions.npz',j['parent_prediction_sha256'],'same_fold_parent_predictions')
    pm=read(pp/'metadata.json')
    checks.append({'kind':'same_fold_parent_declared_non_deployment','fold':dev,'pass':pm['full_training_weights_used'] is False and pm['parent_recipe_hash']==j['parent_recipe_hash']})
    for tr in pm['fit_trace']:
        label=f'dev{dev}/{tr["stage"]}'
        scope(tr['fit_idx'],tr['eval_idx'],label)
        d=tr['detail'];cal=d['calibration_trace']
        checks.append({'kind':label+'/calibration_fit','pass':d['calibration_fit_idx']==tr['fit_idx'] and d['full_data_calibration_used'] is False and len(cal)==3})
        covered=[]
        for c in cal:
            scope(c['fit_idx'],c['eval_idx'],label+'/'+c['stage'])
            checks.append({'kind':label+'/calibration_subset','pass':set(c['fit_idx'])|set(c['eval_idx'])==set(tr['fit_idx']) and not set(c['fit_idx'])&set(tr['eval_idx'])})
            covered+=c['eval_idx'];raw_parent_scope(c['detail'],c['fit_idx'],c['eval_idx'],label+'/calibration')
        checks.append({'kind':label+'/calibration_coverage_once','pass':len(covered)==len(set(covered))==len(tr['fit_idx']) and set(covered)==set(tr['fit_idx'])})
        raw_parent_scope(d['outer_fit'],tr['fit_idx'],tr['eval_idx'],label+'/outer_fit')
    wm=read(R/f'data/warm_experts/dev{dev}/manifest.json')
    for stage in ['selection','refit']:
        s=wm[stage];scope(s['fit_idx'],s['query_idx'],f'warm_dev{dev}/{stage}')
        for e in s['entries']:
            for k in ['checkpoint','metadata','source']:check(e[k+'_path'],e[k+'_sha256'],'warm_'+k)
            m=read(e['metadata_path'])
            checks.append({'kind':'warm_fit_scope','fold':dev,'stage':stage,'member':e.get('member_id'),
                           'pass':m['fit_idx']==s['fit_idx'] and not m.get('fitted_full_data_model_loaded',False) and not m.get('query_target_fields',False)})

kit=R/'user_requested_E235/MODEL_REPRODUCTION'
for name,digest in read(kit/'E235_ARTIFACT_MANIFEST.json').items():check(kit/name,digest,'E235_fullfit_artifact')
canon=OLD/'parent_engine/canonical/canonical_source'
for name,digest in read(canon/'SOURCE_MANIFEST.json').items():check(canon/name,digest,'canonical_cold_source')
for p in [R/'data/dataset.npz',R/'data/protocol.json',BASE/'baseline_96p513/复赛_train.zip']:
    source_refs.append(binding(p))
checks.append({'kind':'dataset_matches_E235_freeze','pass':sha(R/'data/dataset.npz')==read(kit/'DEPLOYMENT_FREEZE.json')['training_dataset_sha256']})

experiments=[]
for name in ['E235_WarmExpertSharpness','E217_CorrectedPooledControl','E215_IndividualExpertSupervision','E254_WarmSAMTrainingOrderConfirm']:
    rows=[]
    for p in sorted((R/'results').glob(name+'__dev*.json')):
        j=read(p);rows.append({**binding(p),**{k:j.get(k) for k in ['job_id','fold','seed','source_hash','selected_settings','metrics','parent_metrics','score_delta_vs_same_local_parent','train_metrics','seconds','outer_labels_used_for_selection']}})
    experiments.append({'experiment':name,'actual_results':rows})

review_catalog=[]
seen=set()
for p in sorted((C/'reviews').glob('*.json')):
    if not (('ROOT' in p.name and ('RESULT' in p.name or p.name in ['SERVICE_OBJECTIVE_ROOT_V2_REVIEW.json','THROUGHPUT_CAUSAL_AUDIT_20261004.json','LATENT_POOL_ASTRA_ROOT_REVIEW.json']))):continue
    if 'prior_diagnostic' in p.name:continue
    j=read(p)
    retained={k:v for k,v in j.items() if k in ['status','family','complete_formal_family','complete_family','expected_folds','completed_folds','decision','diagnosis','conclusion','interpretation','disposition','limitations','boundaries','confirmed_limits','selected_active_minus_masked_mae_min','selected_interval_minus_nominal_min','selected_shared_minus_detached_mae_min','mean_delta_vs_matched_parent','actual_epochs','actual_fits','outer_scored','official_gain','large_gain_established','parent_inner_MAE_min','parent_inner_min','same_row_bridges','signed_A_B_gap_min','alternate_TR_OOF_signed_A_B_gap_min','literal_spout_composition_term_min','within_spout_term_min']}
    arms={}
    for arm,v in j.get('arms',{}).items():
        if isinstance(v,dict):arms[arm]={k:x for k,x in v.items() if not isinstance(x,(dict,list)) and any(t in k.lower() for t in ['epoch','mae','min','score','fit','clock','updates','params','motion','gradient','cold','seconds'])}
    if arms:retained['arms']=arms
    if 'summary' in j and p.name=='THROUGHPUT_CAUSAL_AUDIT_20261004.json':retained.update(summary=j['summary'],observed_bottlenecks=j['observed_bottlenecks'],timestamp_semantics=j['timestamp_semantics'])
    review_catalog.append({**binding(p),'observed_aggregate':retained})

result={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'scope':'Read-only named Steel2 source and aggregates; no imports or execution of Steel2 code, no process access, no target decoding, no training, no model decoding, no edits to Steel2.',
        'checks':checks,'checked':len(checks),'failed':[c for c in checks if not c['pass']],
        'source_refs':source_refs,'experiments':experiments,'root_review_catalog':review_catalog,
        'limitations':['Hash/source/metadata audit is not independent cold retraining or evaluation replay.','Existing development folds were repeatedly used; none are new blind worlds.','Root review catalog was read as evidence summaries; full trajectories of every historical mechanism were not reconstructed.']}
write('READONLY_EVIDENCE.json',result)
print(json.dumps({'checks':len(checks),'failures':len(result['failed']),'review_count':len(review_catalog),'source_refs':len(source_refs),'result':str(OUT/'READONLY_EVIDENCE.json')},ensure_ascii=False))
