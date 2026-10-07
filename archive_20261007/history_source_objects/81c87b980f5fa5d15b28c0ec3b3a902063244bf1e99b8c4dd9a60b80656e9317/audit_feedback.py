"""Static artifact audit only; never imports learners or loads data/models."""
from pathlib import Path
import hashlib,json,math
ROOT=Path(r'D:\AI+钢铁2\research\20261003_causal_reset')
OUT=ROOT/'model_dream'/'after_sensitivity_migration_feedback'
files=[ROOT/n for n in ['SUPERVISOR.txt','SETTINGS.json','RESEARCH_PLAN.json','HISTORY_DEFECTS_AND_RESEARCH_RESET.txt']]
for n in ['WHOLE_FUNCTION_GROUPSORT_SOURCE_ROOT_REVIEW.json','POSTERIOR_MIGRATION_SOURCE_ROOT_REVIEW.json','WHOLE_FUNCTION_GROUPSORT_ROOT_ENGINEERING_RESULT_REVIEW.json','POSTERIOR_MIGRATION_ROOT_ENGINEERING_RESULT_REVIEW.json','SOBOLEV_COMPONENT_ROOT_ENGINEERING_RESULT_REVIEW.json','MEDIAN_MEMORY_ROOT_ENGINEERING_RESULT_REVIEW.json']:
    files.append(ROOT/'reviews'/n)
for directory,name in [('frozen_groupsort_cfd12fb922d3','main.py'),('frozen_cherry_2cc1982f1267','posterior_migration.py'),('after_p8_feedback','sobolev_component.py'),('after_p7_feedback','median_memory.py')]:
    files.append(ROOT/'model_dream'/directory/name)
curves=[]
def visit(v,path):
    if isinstance(v,list):
        if v and all(isinstance(q,dict) and 'epoch' in q for q in v):
            numeric=sum(isinstance(x,(float,int)) and not isinstance(x,bool) for q in v for x in q.values())
            assert all(math.isfinite(x) for q in v for x in q.values() if isinstance(x,(float,int)))
            curves.append(dict(section=path,rows=len(v),numeric_fields=numeric,first=v[0],last=v[-1]))
        else:
            for i,q in enumerate(v):visit(q,path+'/'+str(i))
    elif isinstance(v,dict):
        for k,q in v.items():visit(q,path+'/'+k)
for directory in ['frozen_groupsort_cfd12fb922d3','frozen_cherry_2cc1982f1267']:
    base=ROOT/'model_dream'/directory
    files.extend([base/'HISTORY_BINDINGS.json',base/'actual_engineering'/'run.py'])
    for p in sorted((base/'actual_engineering').rglob('*CURVES.json')):
        files.append(p);visit(json.loads(p.read_text(encoding='utf-8-sig')),str(p))
bindings=[]
old=ROOT.parent/'20261002_until22'
files.extend([old/'context_attention.py',old/'context_training.py',old/'queue_context_followup.py',OUT/'AUTHOR_TABR_REFERENCE_ONLY.py'])
prior_results=[]
for prefix in ['E218_','E219_','E220_']:
    for p in sorted((old/'results').glob(prefix+'*.json')):
        files.append(p);r=json.loads(p.read_text(encoding='utf-8-sig'))
        cp=Path(r['curves_path']);files.append(cp);visit(json.loads(cp.read_text(encoding='utf-8-sig')),str(cp))
        job=old/'jobs'/(r['job_id']+'.json');files.append(job)
        j=json.loads(job.read_text(encoding='utf-8-sig'))
        for name,digest in j['source_files'].items():
            frozen=Path(j['source_directory'])/name
            assert hashlib.sha256(frozen.read_bytes()).hexdigest()==digest
            files.append(frozen)
        prior_results.append(dict(job_id=r['job_id'],status=r.get('status'),delta=r.get('score_delta_vs_same_local_parent'),selected_settings=r.get('selected_settings')))
for p in files:
    raw=p.read_bytes()
    if p.suffix=='.json':json.loads(raw.decode('utf-8-sig'))
    bindings.append(dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
receipt=dict(status='STATIC_EVIDENCE_AUDIT_COMPLETE',author_reference_url='https://github.com/yandex-research/tabular-dl-tabr/blob/main/bin/tabr.py',author_download_scope='Architecture source only; never executed; no data/weights/dependency install',prior_context_results=prior_results,all_curve_numeric_fields_traversed=True,bindings=bindings,curve_sections=curves,learner_imports=0,official_data_decodes=0,model_loads=0,new_fits=0,scope='Bindings and full JSON traversal; not independent numerical rerun of learning or certification',decision='PUBLIC_LOCAL_STOP_NO_NEW_MECHANISM_SELECTED')
(OUT/'FEEDBACK_BINDINGS.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(files=len(bindings),curve_sections=len(curves),curve_rows=sum(c['rows'] for c in curves),new_fits=0)))
