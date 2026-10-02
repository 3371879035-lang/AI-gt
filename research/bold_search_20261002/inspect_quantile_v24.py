"""Read only new completed inner curves; no wait or outer truth access."""
from common import ROOT,read,write,sha
phase=ROOT/'quantile_origin_v24';session=read(phase/'SESSION.json')
dest=phase/'INNER_PROGRESS_READ.json';previous=read(dest) if dest.exists() else dict(rows=[])
seen={r['id'] for r in previous['rows']};added=[]
for path in sorted((phase/'results').glob('inner_*/RESULT.json')):
    r=read(path)
    if r['id'] in seen:continue
    job=read(phase/'jobs'/(r['id']+'.json'));out=path.parent
    if r['sources']!=session['sources'] or r['config']!=job['config'] or sha(job['data'])!=r['data_sha256']:raise ValueError('Source/data/job identity')
    for name,key in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256')]:
        if sha(out/name)!=r[key]:raise ValueError('Completed artifact hash')
    cv=read(out/'CURVES.json');selected=next(c for c in cv if c['step']==r['steps'])
    if selected['selection']!=r['metrics']:raise ValueError('Owninner selected metric')
    if r['config']['method'] in ('shared_field_posterior','rank_field_posterior','latent_quantile_posterior'):
        if sha(out/'STAGES.json')!=r['stage_events_sha256']:raise ValueError('Actual stage identity')
        events=read(out/'STAGES.json')
    else:events=[]
    added.append(dict(id=r['id'],fold=r['fold'],config_id=r['config']['id'],steps=r['steps'],metrics=r['metrics'],
        completed_FIT=cv[-1]['training'],completed_inner=cv[-1]['selection'],diagnostics=cv[-1].get('diagnostics'),
        source_data_artifact_hashes_valid=True,result_sha256=sha(path),
        representative_actual_first_sweeps=events[:2],representative_actual_final_sweeps=events[-2:],
        complete_chain_and_outer_independent_audit_pending=True))
previous['rows'].extend(added);previous.update(status='incremental_inner_read_not_final_audit',outer_truth_opened=False,complete=False,
    new_rows_this_check=len(added),no_selection_policy_or_model_modified=True)
write(dest,previous)
print(dict(new_completed_inner_read=len(added),total_inner_read=len(previous['rows']),outer_truth_opened=False,
    new_metrics=[dict(id=r['id'],step=r['steps'],completed_FIT=r['completed_FIT']['score'],completed_inner=r['completed_inner']['score']) for r in added]))
