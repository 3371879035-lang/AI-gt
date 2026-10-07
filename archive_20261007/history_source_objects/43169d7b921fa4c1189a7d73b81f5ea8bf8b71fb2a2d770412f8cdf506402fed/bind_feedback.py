"""Read/hash exact aggregate evidence; no official arrays or models decoded."""
import hashlib,json,pathlib
from datetime import datetime,timezone
P=pathlib.Path(__file__).resolve().parent;H=P.parent;R=H.parents[1]
def read(p):return json.loads(pathlib.Path(p).read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def save(p,v):pathlib.Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n','utf-8')
def main():
    report=read(H/'REPORT.json');pair=read(H/'PAIR_COMPLETE.json');execution=read(R/'runtime/GRAPH_EXECUTION_CONTROL.json')
    if report['actual_fit_calls']!=4 or report['result_class']!='VALID_LOCAL_NEGATIVE':raise ValueError('Actual complete stop feedback')
    states={};files={str(H/'REPORT.json'):sha(H/'REPORT.json'),str(H/'PAIR_COMPLETE.json'):sha(H/'PAIR_COMPLETE.json')}
    for key,digest in pair['persisted'].items():
        d=H/'PRIVATE'/key;p=d/'PERSISTED.json';persist=read(p);curve=read(d/'CURVES.json');coldentry=pair['cold'][key];cold=read(coldentry['receipt'])
        if sha(p)!=digest or sha(coldentry['receipt'])!=coldentry['sha256'] or cold['persisted_sha256']!=digest:raise ValueError('Pair/cold hash provenance')
        for name,expected in persist['files'].items():
            if sha(d/name)!=expected:raise ValueError('Own persisted drift')
        if cold['model_sha256']!=sha(d/'MODEL.json') or cold['input_sha256']!=sha(d/'INPUT.npz') or cold['expected_sha256']!=sha(d/'EXPECTED.npy'):raise ValueError('Cold state/input/expected binding')
        if cold['fresh_sha256']!=sha(pathlib.Path(coldentry['receipt']).parent/'FRESH.npy') or cold['fresh_sha256']!=cold['expected_sha256']:raise ValueError('Exact fresh bytes')
        if not all(cold[x] for x in ('order_exact','batch_exact','fresh_exact')) or cold['query_truth_decoded']!=0:raise ValueError('Cold invariants')
        for item in persist['native']+cold['native']:
            if item['num_threads']!=1:raise ValueError('Actual native1')
        files.update({str(p):digest,str(d/'CURVES.json'):sha(d/'CURVES.json'),coldentry['receipt']:coldentry['sha256']})
        states[key]=dict(certificate=curve['certificate'],fit_calls=persist['actual_fit_calls'],fresh_restores=cold['model_restores'],
            fit_identity=persist['identity'],cold_identity=cold['identity'],hashes_verified=True,
            minimum_free_gib=min(persist['resources']['minimum_free_gib'],cold['resources']['minimum_free_gib']))
    old=pathlib.Path(r'D:\AI+钢铁2\research')
    history=[old/'20261002_until22/snapshots/19c608ff0c59b37bfb9b/warm_sharpness.py',old/'20261002_until22/snapshots/19c608ff0c59b37bfb9b/sharpness.py',
        old/'20261001_until20/parent_engine/w07/W07_RECIPE.json',old/'20261003_until11/snapshots/ad0ce53769c1fc82b96b/warm_full_function.py',
        old/'20261001_until20/baseline_protocol.py',old/'20261003_causal_reset/service_objective/service_model_v2.py',
        old/'20261003_causal_reset/reviews/PARENT_WORLD_DIAGNOSTIC_ROOT_RESULT_REVIEW.json',old/'20261003_causal_reset/reviews/SERVICE_OBJECTIVE_ROOT_V2_REVIEW.json',
        R/'reviews/astra_reflection_initial.json',R/'reviews/astra_graph_result.json',H/'resource_profile/SUMMARY.json',R/'runtime/GRAPH_EXECUTION_CONTROL.json']
    previous=[]
    for name in ('WARM_D1_JointBodyControl_dev0','WARM_D2_HiddenMessages_dev0','WARM_D2_HiddenMessages_dev1'):
        path=old/'20261003_until11/results'/(name+'.json');result=read(path)
        if result['status']!='completed' or not result['source_hash'].startswith('ad0ce53769c1fc82b96b'):raise ValueError('Actual warm-function coverage')
        curves=pathlib.Path(result['curves_path']);read(curves);history.extend([path,curves])
        previous.append(dict(job_id=result['job_id'],status=result['status'],source_hash=result['source_hash'],selected_settings=result['selected_settings'],
            curves_sha256=sha(curves),scope='Actual completed history; source explicitly13subset not complete19 function'))
    e235path=old/'20261002_until22/results/E235_WarmExpertSharpness__dev0.json';e235=read(e235path)
    if e235['status']!='completed' or e235['seed']!=261002 or not e235['source_hash'].startswith('19c608ff0c59b37bfb9b'):raise ValueError('Exact actual E235 source/seed')
    e235curves=pathlib.Path(e235['curves_path']);read(e235curves);history.extend([e235path,e235curves])
    files.update({str(p):sha(p) for p in history})
    ready_time=execution['end_utc'];decision_time=datetime.now(timezone.utc).isoformat()
    oldbinding=read(P/'FEEDBACK_BINDINGS.json') if (P/'FEEDBACK_BINDINGS.json').exists() else {}
    first_decision=oldbinding.get('decision_first_bound_utc',decision_time)
    latency=(datetime.fromisoformat(first_decision)-datetime.fromisoformat(ready_time)).total_seconds()
    binding=dict(status='ACTUAL_GRAPH_FEEDBACK_CONSUMED_NEW_LOSS_BOUNDARY_SOURCE_ONLY',time_utc=decision_time,
        result_ready_utc=ready_time,decision_first_bound_utc=first_decision,last_source_update_utc=decision_time,result_to_decision_seconds=latency,next_actual_start_utc=None,
        decision_to_next_actual_seconds=None,files=files,states=states,graph_fixed_recipe='STOP',graph_additional_fit_budget=0,
        onehop_minus_parent_min=report['metrics']['onehop_raw_labels']['Time_mae_min']-report['metrics']['parent']['Time_mae_min'],
        multihop_minus_onehop_min=report['treatment_minus_control_min'],previous_fullfunction_completed=previous,
        exact_original_E235=dict(seed=e235['seed'],config=e235['config'],selected_settings=e235['selected_settings'],
            source_hash=e235['source_hash'],receipt_sha256=sha(e235path),curves_sha256=sha(e235curves),
            scope='Actual historical selected1 epoch; proposed paired20 segment is new and not executed'),
        full19_existing_files_inventory=read(P/'BUNDLE_INVENTORY.json'),
        new_question='Complete same-stage strong function: fullFIT versus OOF training anchor with fixed mutable expert/serving graph',
        new_official_fits=0,new_model_loads=0,new_official_array_decodes=0,old_roots_modified=False,
        scientific_loss_boundary_implemented=True,actual_teacher_replayer_ready=False,actual_iterative_caller_ready=False,
        claims='No universal size cause, self-inclusion cause, parent limit, novel cold wholefunction, candidate or official gain')
    save(P/'FEEDBACK_BINDINGS.json',binding)
    save(P/'REFLECTION_ACK.json',dict(time_utc=decision_time,report_sha256=sha(H/'REPORT.json'),astra_graph_result_sha256=sha(R/'reviews/astra_graph_result.json'),
        adopted=['initialA1','initialA2','initialA4','initialA5','resultG1','resultG2','resultG4'],
        own_choice='initialA3 optional low-order geometry not promoted; resultG3 fulfilled by complete strong-function anchor intervention',
        rejected_rebranding=['cold whole13 function','cross-expert hidden messages'],additional_graph_fits=0,new_fit_authorized=False))
    source={p.name:sha(p) for p in P.glob('*') if p.is_file() and p.name!='SOURCE_STATUS.json'}
    save(P/'SOURCE_STATUS.json',dict(status='SCI_LOSS_BOUNDARY_AND_DECISION_READY_ACTUAL_REPLAYER_CALLER_PENDING',source_hashes=source,
        source_3b8165_and_old_READY_unchanged=True,scientific_switch='FIT base only; full19 strong query function identical in both arms',
        next_fit_gate_requirements=['Full19 same-stage replay exact on existing B/VA cached parent; original round10/calibration preserved',
        'Physical FIT-only capsules for iterative worker; independent trajectory scorer; matched SAM/body/optimizer/order20epoch segment',
        'Own-refit models and terminal genuine cold counts; independent source/resource and ROOT actual gate'],
        actual_fit_started=False,new_official_fits=0,new_official_decodes=0,new_model_loads=0,
        generated_contract_report=read(P/'CONTRACT_REPORT.json')))
    print(json.dumps(dict(status='BOUND',source_status_sha256=sha(P/'SOURCE_STATUS.json'),feedback_sha256=sha(P/'FEEDBACK_BINDINGS.json'),
        result_to_decision_seconds=latency,new_official_fits=0),indent=2))
if __name__=='__main__':main()
