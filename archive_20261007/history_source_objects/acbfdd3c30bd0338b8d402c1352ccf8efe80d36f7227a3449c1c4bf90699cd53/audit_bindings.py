"""Read-bound completed artifacts; no official datasets/models/learner import."""
from pathlib import Path
import hashlib,json,math
R=Path(r'D:\AI+钢铁2\research\20261003_causal_reset'); H=R/'model_dream'/'research_policy_reset_after_complete_failures'; O=R.parent/'20261002_until22'
files=[R/p for p in ['SUPERVISOR.txt','SETTINGS.json','RESEARCH_PLAN.json','HISTORY_DEFECTS_AND_RESEARCH_RESET.txt','model_execution/ENGINEERING_REVIEW_LEDGER.json','reviews/WHOLE_FUNCTION_GROUPSORT_ROOT_ENGINEERING_RESULT_REVIEW.json','reviews/POSTERIOR_MIGRATION_ROOT_ENGINEERING_RESULT_REVIEW.json','model_dream/after_sensitivity_migration_feedback/MODEL_DECISION.md','model_dream/after_sensitivity_migration_feedback/FEEDBACK_BINDINGS.json','model_dream/after_sensitivity_migration_feedback/AUTHOR_TABR_REFERENCE_ONLY.py','model_dream/after_p7_feedback/median_memory.py','reviews/MEDIAN_MEMORY_ROOT_ENGINEERING_RESULT_REVIEW.json','model_dream/open_source_rfm/main.py','model_dream/open_source_rfm/leaf_core.py','reviews/LOCAL_RFM_ROOT_ENGINEERING_RESULT_REVIEW.json']]
files=[p for p in files if p.exists()]
sections=[]; results=[]
def walk(v,path):
    if isinstance(v,list):
        if v and all(isinstance(q,dict) and 'epoch' in q for q in v):
            for q in v:
                for x in q.values():
                    if isinstance(x,(int,float)) and not isinstance(x,bool):assert math.isfinite(x)
            sections.append(dict(path=path,rows=len(v),first=v[0],last=v[-1]))
        else:
            for i,q in enumerate(v):walk(q,path+'/'+str(i))
    elif isinstance(v,dict):
        for k,q in v.items():walk(q,path+'/'+k)
for prefix in range(218,228):
    for p in sorted((O/'results').glob(f'E{prefix}_*.json')):
        files.append(p); r=json.loads(p.read_text(encoding='utf-8-sig'))
        assert r.get('status')=='completed'
        jpath=O/'jobs'/(r['job_id']+'.json');files.append(jpath); j=json.loads(jpath.read_text(encoding='utf-8-sig'))
        for name,digest in j['source_files'].items():
            s=Path(j['source_directory'])/name
            assert hashlib.sha256(s.read_bytes()).hexdigest()==digest
            files.append(s)
        cp=Path(r['curves_path']);files.append(cp);walk(json.loads(cp.read_text(encoding='utf-8-sig')),str(cp))
        results.append(dict(job_id=r['job_id'],status=r['status'],delta=r.get('score_delta_vs_same_local_parent'),source_directory=j['source_directory']))
for d in ['frozen_groupsort_cfd12fb922d3','frozen_cherry_2cc1982f1267']:
    base=R/'model_dream'/d
    files.extend(p for p in base.glob('*.py'))
    for p in (base/'actual_engineering').rglob('*CURVES.json'):
        files.append(p);walk(json.loads(p.read_text(encoding='utf-8-sig')),str(p))
bindings=[]
for p in dict.fromkeys(files):
    raw=p.read_bytes()
    if p.suffix=='.json':json.loads(raw.decode('utf-8-sig'))
    bindings.append(dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
out=dict(status='COMPLETED_HISTORY_BYTES_AND_CURVES_BOUND',bindings=bindings,completed_results=results,curve_sections=sections,curve_rows=sum(v['rows'] for v in sections),new_fits=0,official_data_decodes=0,model_loads=0,scope='Artifact/source hash audit and numerical JSON traversal; not independent rerun or exhaustive family novelty proof')
(H/'HISTORY_BINDINGS.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(dict(files=len(bindings),completed_results=len(results),curve_sections=len(sections),curve_rows=out['curve_rows'])))
