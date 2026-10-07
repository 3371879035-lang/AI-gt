"""Consume independent STOP decision; bind reports and actual completed research."""
from pathlib import Path
import json,hashlib,datetime
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    decision_path=ROOT/'cloud/ACTOR_DECISION_AFTER_500.json'
    decision=json.loads(decision_path.read_text(encoding='utf-8'))
    # Inspect the actor schema rather than silently accepting an invented continuation.
    action=decision.get('action')
    assert action in ('STOP_CURRENT_RECIPE','stop','STOP'),action
    feedback=ROOT/'gpu_concept_probe/LOCAL_SCORE.json'
    assert sha(feedback) in json.dumps(decision),'Decision must bind the actual feedback'
    r=ROOT/'gpu_concept_probe/remote_results/runs'
    for a in 'PCJ':
        assert json.loads((r/a/'AUDIT_COMPLETED.json').read_text())['pass']
        assert json.loads((r/a/'COMPLETED.json').read_text())['science_updates']==500
    dispatch={'created_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
       'action':'STOP_CURRENT_RECIPE','decision_path':str(decision_path),'decision_sha256':sha(decision_path),
       'feedback_path':str(feedback),'feedback_sha256':sha(feedback),
       'source_contract_sha256':sha(ROOT/'gpu_concept_probe/CONTRACT.json'),
       'arms_stopped_at_completed_step':{'P':500,'C':500,'J':500},'next_segment_updates_admitted':0,
       'cancelled_proposed_continuation_endpoints':[2000,6000],'stop_changes_actual_next_dispatch':True,
       'other_tasks_stopped':False,'overall_research_objective_ended':False,
       'prediction_NN_self_authored_research':False,'new_official_score':None,'qualified_new_ZIPs':0}
    p=ROOT/'ACTOR_DECISION_CONSUMED.json';assert not p.exists(),'Do not repeat decision consumption'
    p.write_text(json.dumps(dispatch,ensure_ascii=False,indent=2),encoding='utf-8')
    manifest={'status':'cross_project_audit_and_first_GPU_test_completed_actor_stop_consumed',
       'scope':'bounded four-project read audit and one1468FIT/368owninner3arm probe, not exhaustive reproduction',
       'science_GPU_updates':1500,'engineering_GPU_updates':12,'saved_GPU_audited_endpoints':6,
       'new_qualified_ZIP_count':0,'official_gain_claimed':False,'all_other_project_files_read_only':True,
       'artifacts':{str(f.relative_to(ROOT)):{'sha256':sha(f),'bytes':f.stat().st_size} for f in [
         ROOT/'ROOT_DIAGNOSIS_AND_DIRECTION.txt',ROOT/'OWN_HISTORY_INDEX.json',
         ROOT/'steel1/REPORT.json',ROOT/'steel2/REPORT.json',ROOT/'cloud/REPORT.json',
         ROOT/'steel2/SAME_FIT_FULL_V16_RECEIPT.json',ROOT/'gpu_concept_probe/CONTRACT.json',
         ROOT/'gpu_concept_probe/ACTUAL_FIT_PREPARATION.json',feedback,decision_path,p]}}
    (ROOT/'DELIVERY_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    # Metadata only: preserve all old evidence/source and other tasks.
    current=ROOT.parent/'gpu_breakthrough_20261003/CURRENT_STATE.json'
    previous=current.read_bytes();(ROOT/'CURRENT_STATE.before_cross_project_update.json').write_bytes(previous)
    state=json.loads(previous)
    state['cross_project_latest_authority']=str(ROOT/'DELIVERY_MANIFEST.json')
    state['cross_project_latest_authority_sha256']=sha(ROOT/'DELIVERY_MANIFEST.json')
    state['cross_project_scope_authorized_by_latest_user']=['D:\\AI+钢铁1','D:\\AI+钢铁2','D:\\AI+钢铁','C:\\Users\\huani\\Desktop\\AI+钢铁云']
    state['cross_project_other_directories_read_only']=True
    state['cross_project_gpu_phase_status']='all3x500_completed_saved_audited_independent_actor_stop_consumed'
    state['cross_project_current_worker_count']=0;state['cross_project_current_queued_count']=0
    state['cross_project_next_source_status']='independent actor proposal only; no subsequent model admitted or running'
    state['cross_project_new_official_gain_or_submission_zip']=False
    current.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'manifest':str(ROOT/'DELIVERY_MANIFEST.json'),'actor_action':action,'science_updates':1500,'new_ZIPs':0}))
if __name__=='__main__':main()
