"""Read only exact Git objects, never another AI's local checkout or processes.

This is source/provenance recovery, not a matched-fold training result.
"""
import hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BARE=Path('D:/AI+钢铁/research/prediction_intervals_20261003/remote_history.git')
REF='refs/heads/audit-c063-source'
PREFIX='research/steel2_20261001/'
def git(*args):
    return subprocess.check_output(['git','--git-dir='+str(BARE),*args])
def read(path):return json.loads(git('show',REF+':'+path).decode('utf-8-sig'))
def digest(b):return hashlib.sha256(b).hexdigest()
def main():
    commit=git('rev-parse',REF).decode().strip()
    selected=['warm_channel_coupling.py','baseline_protocol.py','nested_w07_worker.py',
              'proposals/B13_warm_channel_function_extension.json','MODEL_SUMMARY.json',
              'RECOMMENDED_FIVE_INDEX.json','DELIVERY_VERIFICATION.json','C063_OFFICIAL_RECEIPT_20261002.json']
    records=[]
    for name in selected:
        raw=git('show',REF+':'+PREFIX+name)
        target=ROOT/'git_source'/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and target.read_bytes()!=raw:raise ValueError('Preserve earlier exact source')
        target.write_bytes(raw)
        records.append(dict(repository_path=PREFIX+name,local_path=str(target),sha256=digest(raw),commit=commit))
    proposal=read(PREFIX+'proposals/B13_warm_channel_function_extension.json')
    mechanism=next(e for e in proposal['experiments'] if 'C063' in e['experiment_id'])
    summary=read(PREFIX+'MODEL_SUMMARY.json')
    # Keep only metadata attached to the actual mechanism, not unrelated models.
    def relevant(value):
        result=[]
        if isinstance(value,dict):
            if any('C063' in str(v) for k,v in value.items() if isinstance(v,(str,int,float))):result.append(value)
            else:
                for k,v in value.items():
                    if 'C063' in str(k):result.append(dict(key=k,value=v))
                    else:result.extend(relevant(v))
        elif isinstance(value,list):
            for v in value:result.extend(relevant(v))
        return result
    receipt=read(PREFIX+'C063_OFFICIAL_RECEIPT_20261002.json')
    out=dict(schema='exact_github_c063_source_recovery_v1',commit=commit,
        branch='codex/steel2-20261001',source_objects=records,
        mechanism=mechanism,matched_mechanism_metadata=relevant(summary),
        deployment_zip_sha256=receipt['zip_sha256'],deployment_csv_sha256=receipt['csv_sha256'],
        score_metadata_conflict=dict(old_git_report=receipt['score'],latest_direct_user_report=96.5134,
            resolution='Do not use the conflicting old scalar for fitting or replace the latest user receipt; package identity is separately bound by byte hashes.'),
        source_recovered=True,matched_local_current_fold_control_available=False,
        missing_deployment_dependencies=['private own-FIT warm checkpoints','actual 19-member W07 parent capsules','same current development split refit'],
        next_step='Import/retrain lawful source on this task FIT subsets before claiming an actual matched C063 control; never use its 322 predictions as training targets.',
        local_other_AI_checkout_accessed=False,other_AI_processes_inspected=False,
        remote_instructions_executed=False,model_training_performed=False)
    (ROOT/'C063_SOURCE_RECOVERY.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(commit=commit,source_files=len(records),mechanism=mechanism['experiment_id'],
        source_recovered=True,matched_current_fold_control=False),ensure_ascii=False))
if __name__=='__main__':main()
