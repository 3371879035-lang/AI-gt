"""Publish only personally reviewed source and concise aggregate evidence."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json
import git_transport_source as transport
ROOT=Path(__file__).resolve().parent
BRANCH='codex/steel2-causal-reset-20261003'
PREFIX='research/steel2_causal_reset_20261003/'
BASE_BRANCH='codex/steel2-until11-20261003'
ROOT_NAMES=('bootstrap.py','runner.py','research_policy.py','freeze.py','experiment_worker_v2.py','worker_template.py',
    'test_research_policy.py','test_runner_contracts.py','test_worker_v2_contracts.py','replay_budget_correction.py',
    'review_first_mechanism.py','review_service_objective.py','review_model_dream.py','publication.py','git_transport_source.py','SUPERVISOR.txt','SETTINGS.json','RESEARCH_PLAN.json',
    'INPUT_PROVENANCE.json','REVIEW_LEDGER.json','POLICY_REPLAY.json','CURRENT_STATE.json','CURRENT_REPORT.txt')
PRIVATE_FIELDS={'truth','memory_y','memory_x','fit_idx','query_idx','valid_idx','train_idx','teacher_fit_idx',
    'teacher_hold_idx','correction_calibration_idx','C1','C2','fit_row_indices','beta','rms','weights','row_targets','train_prediction','prediction'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check_json(value):
    if isinstance(value,dict):
        for key,item in value.items():
            if key in PRIVATE_FIELDS:raise ValueError('Private field excluded: '+key)
            check_json(item)
    elif isinstance(value,list):
        if len(value) in (322,367,459,689,733,917,1100,1376,2065,2754):raise ValueError('Possible row-level array excluded')
        for item in value:check_json(item)
def collect():
    paths=[ROOT/n for n in ROOT_NAMES if (ROOT/n).is_file()]
    # Explicit independently read history and source gates only. No blanket
    # JSON/NPZ/PT inclusion and no unreviewed in-progress implementation.
    paths += [ROOT/'reviews'/n for n in ('RESIDUAL_FUNCTION_ROOT_ENGINEERING_REVIEW.json',
        'RESIDUAL_FUNCTION_ROOT_RESULT_REVIEW.json','EXTERNAL_BUDGET_REPLAY.json',
        'SERVICE_OBJECTIVE_INDEPENDENT_SOURCE_REVIEW.json','SERVICE_OBJECTIVE_ROOT_V1_REVIEW.json',
        'SERVICE_OBJECTIVE_ROOT_V2_REVIEW.json','MODEL_DREAM_ROOT_REVIEW.json','MODEL_RUNTIME_ROOT_REVIEW.json',
        'DIAGNOSTIC_SCOPE_CORRECTION.json','DREAM_PAST_INPUT_RECONSTRUCTION.json')
        if (ROOT/'reviews'/n).is_file()]
    paths += [ROOT/'cloud_history_audit'/n for n in ('INDEPENDENT_HISTORY_MECHANISM_AUDIT.json',
        'episode_terminal_8000/HISTORY_CORRECTION_OVERLAY.json') if (ROOT/'cloud_history_audit'/n).is_file()]
    for source in ('physical_link/gmdh_model.py','physical_link/test_contracts.py',
        'physical_link/residual_composition/gmdh_model.py','physical_link/residual_composition/test_contracts.py'):
        p=ROOT/source
        if p.is_file():paths.append(p)
    review=ROOT/'PUBLICATION_APPROVED_SOURCE_FILES.json'
    if review.is_file():
        for item in json.loads(review.read_text('utf-8')):
            p=(ROOT/item['path']).resolve()
            if not p.is_relative_to(ROOT) or p.suffix not in ('.py','.txt','.json'):raise ValueError('Non-source publication approval')
            if sha(p)!=item['sha256']:raise ValueError('Reviewed source changed: '+item['path'])
            paths.append(p)
    entries=[]
    for p in sorted(set(paths)):
        raw=p.read_bytes()
        if len(raw)>350000:raise ValueError('Evidence exceeds concise scope: '+str(p))
        if p.suffix=='.json':check_json(json.loads(raw.decode('utf-8-sig')))
        entries.append(dict(path=PREFIX+p.relative_to(ROOT).as_posix(),mode='100644',type='blob',content=raw.decode('utf-8-sig')))
    (ROOT/'PUBLICATION_MANIFEST.json').write_text(json.dumps(dict(branch=BRANCH,
        raw_rows_labels_predictions_models_published=False,foreign_index_head_modified=False,
        files=[dict(path=e['path'],sha256=hashlib.sha256(e['content'].encode()).hexdigest()) for e in entries]),indent=2)+'\n','utf-8')
    return entries
def publish(dry_run=False):
    entries=collect()
    if dry_run:return dict(status='validated_explicit_source_aggregate_whitelist',files=len(entries),network=False)
    transport.TOKEN=transport.credential()
    state_path=ROOT/'PUBLICATION_STATE.json'
    state=json.loads(state_path.read_text('utf-8')) if state_path.is_file() else {}
    ref=transport.api('git/ref/heads/'+BRANCH,missing_ok=True)
    if ref and ref['object']['sha']!=state.get('commit'):raise RuntimeError('Remote is not current owned revision')
    parent=ref['object']['sha'] if ref else transport.api('git/ref/heads/'+BASE_BRANCH)['object']['sha']
    pc=transport.api('git/commits/'+parent)
    tree=transport.api('git/trees',dict(base_tree=pc['tree']['sha'],tree=entries))
    if tree['sha']==pc['tree']['sha']:return dict(status='unchanged',commit=parent,branch=BRANCH)
    commit=transport.api('git/commits',dict(message='Causal reset: best-relative budget stop and controlled serving objective research',tree=tree['sha'],parents=[parent]))
    if ref:
        if transport.api('git/ref/heads/'+BRANCH)['object']['sha']!=parent:raise RuntimeError('Concurrent remote update; refuse overwrite')
        transport.api('git/refs/heads/'+BRANCH,dict(sha=commit['sha'],force=False),method='PATCH')
    else:transport.api('git/refs',dict(ref='refs/heads/'+BRANCH,sha=commit['sha']))
    verified=transport.api('git/ref/heads/'+BRANCH)['object']['sha']
    if verified!=commit['sha']:raise RuntimeError('Remote commit verification failed')
    result=dict(status='published',branch=BRANCH,commit=verified,files=len(entries),
        time=datetime.now(timezone.utc).isoformat(),raw_rows_published=False,foreign_index_head_modified=False)
    state_path.write_text(json.dumps(result,indent=2)+'\n','utf-8')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dry-run',action='store_true')
    print(json.dumps(publish(p.parse_args().dry_run),ensure_ascii=False))
