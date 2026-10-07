"""Bounded source and completed-result audit. No training or mutation of history."""
import hashlib,json,pathlib,ast
OUT=pathlib.Path(__file__).resolve().parent
OLD=pathlib.Path(r'D:\AI+钢铁2\research\20261002_until22')
EARLIER=OLD.parent/'20261001_until20'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text('utf-8-sig'))
def bind(p):return dict(path=str(p),sha256=sha(p))
review=read(OLD/'REVIEW_28.json');items=[];cache={}
for observation in review['observed']:
    jid=observation['job_id'];rp=OLD/'results'/f'{jid}.json';jp=OLD/'jobs'/f'{jid}.json'
    r,j=read(rp),read(jp);assert r['status']=='completed' and r['source_hash']==j['source_hash']
    assert not r['outer_labels_used_for_selection'] and not r['official_scores_used_for_fit_calibration_or_reward']
    assert sha(rp)==observation['result_sha256']
    sources=[]
    # Exact paths provided by frozen jobs; excluded directories are never searched.
    for name,digest in j['source_files'].items():
        p=pathlib.Path(j['source_directory'])/name
        if str(p) not in cache:cache[str(p)]=sha(p)
        assert cache[str(p)]==digest;sources.append(dict(path=str(p),sha256=digest))
    cp=pathlib.Path(r['curves_path']);assert sha(cp)==observation['curves_sha256'];curves=read(cp)
    summary=[]
    for stage in ('selection','refit'):
        c=curves[stage];tail=c[-1]
        summary.append(dict(stage=stage,epochs=len(c)-1,fit_MAE_first=c[0]['fit_time_mae'],fit_MAE_last=tail['fit_time_mae'],
          scale_first=[c[0]['input_scale_min'],c[0]['input_scale_max']],scale_last=[tail['input_scale_min'],tail['input_scale_max']],
          selected_epoch=r['selected_settings']['epochs'],horizon=tail['fixed_schedule_horizon'],
          inner_MAE_first=c[0].get('selection_time_mae'),inner_MAE_last=tail.get('selection_time_mae'),
          observed_lr_max=max(q.get('base_lr_last',0) for q in c)))
    items.append(dict(job_id=jid,result=bind(rp),job=bind(jp),curves=bind(cp),source_hash=r['source_hash'],source_files=sources,
        config=r['config'],selected_epoch=r['selected_settings']['epochs'],actual_stages=summary,
        local_parent_delta=r['score_delta_vs_same_local_parent'],scope='Historical reused-development provenance, not current candidate fit or selection'))
sources=[];hits=[]
for directory in (EARLIER,OLD):
    # Root-level historical model programs only, no cache/deps/daemon/snapshot traversal.
    for p in sorted(directory.glob('*.py')):
        if p.name.startswith(('queue_','review_','test_','refresh_','export_','prepare_','controller')):continue
        s=p.read_text('utf-8-sig');sources.append(bind(p))
        for term in ('PBLD','he+5','data-dependent initialization','parametric activation','class Parametric','parametrized activation'):
            if term.lower() in s.lower():hits.append(dict(path=str(p),term=term,sha256=sha(p)))
actual=OLD/'robust_ntp_mlp.py';tree=ast.parse(actual.read_text('utf-8'))
defs={n.name:[n.lineno,n.end_lineno] for n in ast.walk(tree) if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
result=dict(status='ACTUAL_TD_S_COVERED_FULL_DATAAWARE_PARAMETRIC_COMPOUND_NOT_FOUND_IN_BOUNDED_AUDIT',
 reference_urls=['https://github.com/dholzmueller/realmlp-td-s_standalone','https://arxiv.org/html/2407.04491v3',
    'https://raw.githubusercontent.com/dholzmueller/pytabkit/main/pytabkit/models/nn_models/nn.py'],
 author_distinction='TD-S uses fixed Mish, normal weights/biases and zero last head, with no embeddings/dropout/decay. Full TD explicitly uses PBLD, parametric activations, fit-X weight/bias initialization and scheduled dropout/decay. Architecture borrowing only; no package/weights/data downloaded.',
 historical_source=bind(actual),source_definition_lines=defs,historical_review=bind(OLD/'REVIEW_28.json'),
 historical_completed_jobs=items,historical_findings=review['findings'],
 exact_source_components=dict(robust_fit_preprocessing='IMPLEMENTED_COMPLETED',trainable_input_scaling='IMPLEMENTED_COMPLETED',
   nonmonotonic_coslog_schedule='IMPLEMENTED_COMPLETED',fixed_Mish='IMPLEMENTED_COMPLETED',
   fit_X_unitvariance_heplus_initialization='ABSENT_IN_DENSE_NTP_CONSTRUCTOR',parametric_Mish='ABSENT_FIXED_FUNCTIONAL_MISH',
   learned_feature_specific_PBLD='ABSENT',scheduled_dropout_and_AdamW_decay='ABSENT_ADAM_NO_DROPOUT'),
 scan_scope=[str(EARLIER),str(OLD)],scan_definition='Root-level model .py only, exact source-bound job paths separately verified. No cache/deps/snapshots/parent_engine/releases/gpu_probe search.',
 scanned_model_sources=sources,component_keyword_hits=hits,exhaustive_history_claim=False,
 causal_motivation='Old 3x256 TD-S fits memorized near-zero training error while inner error worsened. The proposed independent graph tests a regularized feature learning family with adaptive linear/nonlinear activations and fit-X conditioned preactivations, not a residual correction or budget/lr/seed sweep.',
 primary_exact_control='Identical full new graph/capacity/optimizer/schedule/dropout/target objective; neutral normal initialization versus fit-X unitvariance plus he+5 initialization. Encoder parameters, input scales and activation coefficients initially match exactly.',
 new_scientific_benefit_known=False,current_formal_training_started=False,root_review_required_before_freeze=True,
 script=bind(pathlib.Path(__file__)))
(OUT/'HISTORY_COVERAGE.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n','utf-8')
print(json.dumps(dict(status=result['status'],completed_jobs=len(items),scanned_model_sources=len(sources),hits=hits),ensure_ascii=False))
