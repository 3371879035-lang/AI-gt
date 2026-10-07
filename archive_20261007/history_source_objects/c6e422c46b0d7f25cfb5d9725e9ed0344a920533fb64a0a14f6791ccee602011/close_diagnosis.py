"""Close bounded cause audit; preserve all old frozen evidence and other projects."""
from pathlib import Path
import json,hashlib,datetime
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ref(p):return {'path':str(p),'sha256':sha(p)}
def main():
    dest=ROOT/'CAUSE_DIAGNOSIS_CLOSURE.json';assert not dest.exists(),'Preserve completed review'
    d=read(ROOT/'diagnosis_actor_v1/dispatch.json')
    assert sha(d['decision_path'])==d['decision_sha256']
    for v in d['feedback']:assert sha(v['path'])==v['sha256']
    f=read(HERE/'projection/FREEZE.json');r=read(HERE/'projection/COMPLETED.json');score=read(HERE/'projection/LOCAL_SCORE.json')
    assert f['actor_dispatch_sha256']==sha(ROOT/'diagnosis_actor_v1/dispatch.json')
    assert r['pass'] and r['projection_count']==6 and r['optimizer_updates']==0
    assert score['optimizer_updates']==0 and len(score['rows'])==6 and score['candidate_promotion'] is False
    assert all(not p['recorded_instance_alive'] for p in read(HERE/'FINAL_OWN_PROCESS_CHECK.json')['own_diagnostics'])
    refs=[ROOT/'data_quality_v1/REPORT.json',ROOT/'self_influence_v1/RESULT.json',ROOT/'self_influence_v1/REVIEW_GPU_DIAGNOSTIC.json',
        HERE/'gradients_COMPLETED.json',HERE/'deleted_COMPLETED.json',HERE/'projection/FREEZE.json',HERE/'projection/COMPLETED.json',
        HERE/'projection/PRE_METRIC_GATE.json',HERE/'projection/LOCAL_SCORE.json',ROOT/'diagnosis_actor_v1/DECISION.json',ROOT/'diagnosis_actor_v1/dispatch.json']
    output={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'bounded_cause_diagnostics_completed',
        'evidence':[ref(p) for p in refs],'source_scripts':[ref(p) for p in HERE.glob('*.py')],
        'actual_actor_action':'ADMIT_BOUNDED_SAVED_PROJECTION_DIAGNOSTIC','dispatch_consumed':True,
        'projection_count':6,'new_optimizer_updates':0,'raw_rows_deleted':0,'raw_labels_changed':0,'query_truth_uploaded':False,
        'data_quality_label_scope':'1468 FIT only; no raw full-label-table rejoin performed',
        'research_decision_efficacy_proven':False,'new_official_gain':None,'new_candidate_ZIPs':0,
        'current_own_diagnostic_workers':0,'frozen_scientific_sources_modified':False,
        'known_findings':['No inspected hard data issue supporting automatic cleaning.',
            'Conditional supervised representation self-influence exists; excessTime effect at500 is not consistently above native0.',
            'C500 fullFIT raw regularizer gradient norm is about0.0739percent ofMAE; not per-step Adam influence.',
            'Six fixed saved-function projections selected by independent actor and consumed once; local metrics reported without deployment selection.'],
        'projection_summary':[{'arm':v['arm'],'kind':v['kind'],'inner_score':v['inner']['local_score'],
            'delta_own500':v['inner_minus_own500']['local_score'],'delta_initial':v['inner_minus_shared0']['local_score']} for v in score['rows']]}
    dest.write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf8')
    state=ROOT.parents[0]/'gpu_breakthrough_20261003/CURRENT_STATE.json'
    before=state.read_bytes();(HERE/'CURRENT_STATE.before_diagnosis.json').write_bytes(before)
    s=json.loads(before);s['cross_project_latest_diagnosis_authority']=str(dest);s['cross_project_latest_diagnosis_sha256']=sha(dest)
    s['cross_project_current_worker_count']=0;s['cross_project_current_queued_count']=0
    s['cross_project_latest_diagnosis_status']='completed data audit, fixed-design deletion, six savedGPU gradient/decode checks and six actor-selected projections; no new NN updates'
    state.write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({'closure':str(dest),'sha256':sha(dest),'projections':output['projection_summary']},ensure_ascii=False))
if __name__=='__main__':main()
