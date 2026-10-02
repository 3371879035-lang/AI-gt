import json, hashlib
from pathlib import Path
BASE=Path(r'D:\AI+钢铁2\research\20261003_until11')
OUT=BASE/'line_mechanism/interaction_depth/variable_projection_audit'
seen={}
def read(p):
    p=Path(p); b=p.read_bytes(); seen[str(p)]={'path':str(p),'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b)}
    return json.loads(b.decode('utf-8-sig')) if p.suffix=='.json' else b.decode('utf-8-sig')
def verify(binding):
    read(binding['path']); actual=seen[binding['path']]['sha256']; expected=binding.get('sha256',binding.get('expected_sha256',binding.get('expected')))
    if expected and actual!=expected: raise ValueError('Changed binding '+binding['path'])
root=read(BASE/'reviews/INTERACTION_OBSERVATION_ROOT_REVIEW.json')
read(BASE/'line_mechanism/interaction_depth/INTERACTION_REVIEW.md')
read(BASE/'line_mechanism/interaction_depth/head_forensic/head_forensic.py')
ia=read(BASE/'line_mechanism/interaction_depth/INTERACTION_HISTORY_AUDIT.json')
aa=read(BASE/'line_mechanism/independent_additive/HISTORY_AUDIT.json')
ra=read(BASE/'line_mechanism/robust_interaction_gp/HISTORY_AUDIT.json')
records=[]
for group,allowed in ((ia['records'],{'tensor_anova.py','history_models.py','pressure_lad_child.py'}),(aa['records'],{'edge_function_models.py','typed_additive_pc.py','projection_ridge_response.py'}),(ra['steel2_records'],{'rational_equation.py','warm_convex_readout.py'})):
    for r in group:
        if r.get('module') not in allowed:continue
        for key in ('job','result','curves'):
            if r.get(key):verify(r[key])
        job=read(r['job']['path']); result=read(r['result']['path'])
        assert result['status']=='completed' and result['source_hash']==job['source_hash']==r['source_hash']
        for binding in r.get('frozen_sources',r.get('source_bindings',r.get('frozen_source_bindings',[]))):verify(binding)
        # Follow the job's explicit frozen manifest; do not scan directories.
        directory=Path(job['source_directory'])
        for name,digest in job['source_files'].items():verify({'path':str(directory/name),'sha256':digest})
        if result.get('curves_path'):read(result['curves_path'])
        records.append({'job_id':r['job_id'],'module':r['module'],'status':result['status'],'source_hash':job['source_hash'],'result':seen[r['result']['path']],'job':seen[r['job']['path']]})
report={'status':'BOUNDED_HISTORY_SOURCE_RESULT_AUDIT_COMPLETE_NO_TRAINING','completed_records_revalidated':records,'actually_read_file_bindings':list(seen.values()),'data_labels_read':False,'model_weights_read':False,'model_or_data_fitting':False,'new_candidate':False,'historical_equivalence':'E250 learned CP pair/triple graph is covered. In these bound completed records, exact unpenalized physical LAD head elimination coupled to learned same-CP-basis envelope updates is not covered. This is an optimizer/objective protocol cell, not a new interaction graph or demonstrated benefit.','limits':['Bounded report-linked history only; no claim of exhaustive global absence.','Warm LAD, polynomial/rational LP, fixed-surface IRLS and differentiable PC are completed neighboring mechanisms, not equivalent same-CP raw-LAD variable projection.','No generic implicitPC completion claim beyond personally verified edge/typed PC records; other implicitPC families remain outside this bounded evidence.','Current exact-head diagnostic has unknown real optimization gap. No conclusion from synthetic contracts about historical fit gap or generalization.']}
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'AUDIT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'status':report['status'],'records':len(records),'files':len(seen)},ensure_ascii=False))
