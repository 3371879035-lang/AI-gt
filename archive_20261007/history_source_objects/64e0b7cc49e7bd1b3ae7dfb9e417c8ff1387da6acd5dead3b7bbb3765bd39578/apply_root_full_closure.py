import datetime,json,os,uuid
from pathlib import Path
from check_closed_feature_phase import check,BASE,file_sha,require
TASK=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
root=BASE/'ROOT_FULL_SAVED_CURVE_SCIENTIFIC_CLOSURE.json'
sha='59ac6481648c86c1bc231e7ac2125d3b532bfc2b891fcf5be15f53073cdb3ca2'
require(file_sha(root)==sha,'Root allcurve closure bytes')
status=check()
out=BASE/'production_v1/decision_review_6000_v1'/('rootclosure_metadata_'+uuid.uuid4().hex)
out.mkdir(exist_ok=False)
before={};after={}
for name in ('CURRENT_STATE.json','SETTINGS.json','SUPERVISOR.txt'):
    p=TASK/name;(out/name).write_bytes(p.read_bytes());before[name]=file_sha(p)
for name in ('CURRENT_STATE.json','SETTINGS.json'):
    p=TASK/name;d=json.loads(p.read_text('utf8'))
    d.update(status_authority=str(root),status_authority_sha256=sha,status_authority_sha256_scope='Immutable root full saved-curve scientific closure, actual native stopped snapshot151',
        active_phase_status='stopped_fixed_recipe_saved_audited_root_scientifically_closed_no_promotion',
        active_phase_root_scientific_review_closed=True,active_phase_root_scientific_review_pending=False,
        active_phase_root_full_curve_closure=str(root),active_phase_root_full_curve_closure_sha256=sha,
        latest_root_completed_curve_review=str(root),latest_root_completed_curve_review_sha256=sha,
        actual_closed_total_research_updates=108000,metadata_updated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        latest_rootclosure_metadata_backup=str(out))
    tmp=TASK/(name+'.rootclosure.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8');os.replace(tmp,p);after[name]=file_sha(p)
p=TASK/'SUPERVISOR.txt';text=('ROOT FULL SCIENTIFIC CLOSURE: feature_contrastive_v1 stopped_fixed_recipe,108000/18/60; no promotion,0currentworkers/queue.\n'
    f'Authority: {root}\nSHA256: {sha}\n'
    'Snapshot151 remains actual native closed authority; frozen source/gates and STOP remain unchanged. Root has read complete48 head curves/12 paired effects and scalar aggregates. Middle checkpoint evidence is fresh remote saved-audit proof, not new local inference.\n'
    'Next supervised adaptation is design/engineering only and cannot train before separate source gates/admission/freeze. Diagnosticbc2ee ready_not_uploaded, official null; no currentGPUrunning claim.\n\n----- PRESERVED PRIOR SUPERVISION -----\n'+p.read_text('utf8'))
tmp=TASK/'SUPERVISOR.rootclosure.tmp';tmp.write_text(text,encoding='utf8');os.replace(tmp,p);after['SUPERVISOR.txt']=file_sha(p)
receipt=dict(schema='root_full_curve_mutable_metadata_application_v1',root_authority={'path':str(root),'sha256':sha},status=status,before=before,after=after,backup=str(out),new_training=0,new_audits=0,new_truth_reads=0,SSH_calls=0,frozen_sources_changed=False)
r=out/'RECEIPT.json';r.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print(json.dumps({'path':str(r),'sha256':file_sha(r),'after':after},ensure_ascii=False))
