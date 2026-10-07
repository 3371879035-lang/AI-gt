import datetime,json,os,uuid
from pathlib import Path
from check_closed_feature_phase import check,BASE,file_sha,require
TASK=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003');st=check()
out=BASE/'production_v1/decision_review_6000_v1'/('main_alias_receipt_'+uuid.uuid4().hex);out.mkdir(exist_ok=False)
rootsha='59ac6481648c86c1bc231e7ac2125d3b532bfc2b891fcf5be15f53073cdb3ca2'
values=dict(active_phase_immutable_state={'state_path':st['snapshot']['path'],'state_sha256':st['snapshot']['sha256'],'serial':151},
    root_closure_sha256=rootsha,active_phase_snapshot_evidence=st['authority'],active_phase_snapshot_evidence_sha256=st['authority_sha256'],
    active_phase_root_scientific_review_pending=False,active_phase_root_scientific_review_closed=True,active_phase_ongoing_updates_unknown=False,
    active_phase_closed_normal_restart=False,latest_completed_trace_snapshot=str(BASE/'production_v1/decision_review_6000_v1/SCALAR_DIAGNOSTICS.json'),
    completed_trace_snapshot_segment_count=18,independent_root_closure_guard=None,independent_root_closure_guard_sha256=None,
    next_pipeline_engineering_in_progress=False,next_pipeline_source_code_implemented=False,next_pipeline_design_completed=True,
    next_pipeline_CPU_engineering_passed=False,next_pipeline_CUDA_engineering_passed=False,next_pipeline_source_review_in_progress=True)
before={};after={}
for name in ('CURRENT_STATE.json','SETTINGS.json'):
    p=TASK/name;(out/name).write_bytes(p.read_bytes());before[name]=file_sha(p);d=json.loads(p.read_text('utf8'))
    d['historical_pre_corrected_STOP151_main_aliases']={k:d.get(k) for k in values if k in d and d[k]!=values[k]}
    d.update(values);d['metadata_updated_at_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    tmp=TASK/(name+'.alias151.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8');os.replace(tmp,p);after[name]=file_sha(p)
    require(d['active_phase_immutable_state']['state_sha256']==d['frozen_runtime_state_sha256'],'Two main state aliases disagree')
    require(d['root_closure_sha256']==d['status_authority_sha256'],'Two main closure aliases disagree')
r=out/'RECEIPT.json';r.write_text(json.dumps(dict(schema='STOP151_main_alias_correction_v1',before=before,after=after,values=values,
    new_training=0,new_audits=0,new_truth_reads=0,frozen_sources_changed=False),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps({'path':str(r),'sha256':file_sha(r),'after':after},ensure_ascii=False))
