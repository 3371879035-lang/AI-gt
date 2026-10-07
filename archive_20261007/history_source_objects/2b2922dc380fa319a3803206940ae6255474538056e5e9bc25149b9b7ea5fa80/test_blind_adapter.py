"""Necessary source/math/physical-role checks, no real freeze or refit."""
import copy,json
from pathlib import Path
import numpy as np
import blind_verifier as v
from provenance import read,sha,write,require,externally_selected,RECOVERY
def rejects(call):
    try:call()
    except (ValueError,KeyError):return True
    raise ValueError('Expected fail-closed gate')
def run():
    before=set(Path(__file__).parent.rglob('OUTER_FREEZE.json'))
    d=v.selected_draft();s=read(d['worker_session']);state=read(RECOVERY/'STATE.json');checks=[]
    assert len(d['selected'])==3 and len({json.dumps(r['config'],sort_keys=True) for r in d['selected']})==1
    assert [r['steps'] for r in d['selected']]==[4096,2560,10240]
    checks.append(dict(name='actual_external_best_uniform_graph_three_fold_source_step_ID_gate',passed=True))
    row=next(r for r in state['jobs'].values() if r['base_job']['fold']=='dev0' and r['base_job']['config']['id']==v.GRAPH)
    assert row['completed_steps']>=8192 and row['best_steps']<8192
    assert externally_selected(row,s,for_export=True)['result']['completed_steps']==4096
    checks.append(dict(name='family_observed_at_least8192_allows_completed_earlier4096_selection',passed=True))
    partial=copy.deepcopy(row);partial['completed_steps']=4096
    checks.append(dict(name='unfinished_family_grace_not_confused_with_selected_budget',passed=rejects(lambda:externally_selected(partial,s,for_export=True))))
    assert len(d['controls'])==8
    for fold in ('dev0','dev1','dev2'):
        blind=v.blind_data_gate(d['plans'][fold]['outer'],d['plans'][fold]['outer_sha256'])
        for c in d['controls']:
            if c['fold']==fold:v.control_gate(c,blind)
    checks.append(dict(name='eight_actual_T2_C063_and_inner_selected_forest_controls_source_hash_FIT_query_roles',passed=True))
    jobs=v.build_jobs(d,Path(__file__).parent/'NOT_CREATED_BLIND_FIXTURE')
    assert len(jobs)==3 and all(j['parent_checkpoint'] is None and j['stage']=='outer' and not any('truth' in k or 'selection' in k for k in j) for j in jobs)
    assert not (Path(__file__).parent/'NOT_CREATED_BLIND_FIXTURE').exists()
    checks.append(dict(name='future_job_packet_in_memory_only_no_inner_checkpoint_no_query_truth',passed=True))
    j=jobs[0];r=dict(stage='outer',fold=j['fold'],sources=j['sources'],config=j['config'],data_sha256=j['data_sha256'],steps=j['target_steps'],completed_steps=j['target_steps'],target_steps=j['target_steps'],
        worker_query_truth_physically_absent=True,query_labels_in_optimizer=False,external_checkpoint_selection=True,save_load_exact=True,old_Iron_exact=True,CPU_only=True,network_blocked=True,official_score_used=False)
    v.worker_receipt_gate(r,j);checks.append(dict(name='new_worker_outer_receipt_schema_external_fixed_selection',passed=True))
    leak=copy.deepcopy(r);leak['metrics']={'score':99.}
    checks.append(dict(name='worker_scoring_query_truth_failclosed',passed=rejects(lambda:v.worker_receipt_gate(leak,j))))
    leak=copy.deepcopy(r);leak['query_labels_in_optimizer']=True
    checks.append(dict(name='optimizer_query_truth_flag_failclosed',passed=rejects(lambda:v.worker_receipt_gate(leak,j))))
    bad=copy.deepcopy(r);bad['completed_steps']+=1
    checks.append(dict(name='externally_frozen_absolute_budget_mismatch_failclosed',passed=rejects(lambda:v.worker_receipt_gate(bad,j))))
    bad=copy.deepcopy(r);bad['data_sha256']='0'*64
    checks.append(dict(name='blind_input_provenance_mismatch_failclosed',passed=rejects(lambda:v.worker_receipt_gate(bad,j))))
    y=np.array([[2.,4.],[4.,8.]]);p=np.array([[3.,6.],[4.,8.]])
    assert abs(v.score(y,p)['score']-(100-50*(1/6+2/12)))<1e-12
    checks.append(dict(name='synthetic_original_unit_dual_WMAPE_combined_formula',passed=True))
    assert set(Path(__file__).parent.rglob('OUTER_FREEZE.json'))==before
    checks.append(dict(name='no_real_OUTER_FREEZE_jobs_training_or_outer_truth_created',passed=True))
    record=dict(status='passed',checks=checks,check_count=len(checks),source_sha256=sha(Path(v.__file__)),provenance_sha256=sha(Path(__file__).parent/'provenance.py'),
        selected_source_only=[dict(fold=r['fold'],selected_steps=r['steps'],observed_steps=r['minimum_family_observation'],source_RESULT_sha256=r['source_result_sha256']) for r in d['selected']],
        actual_control_count=8,optimizer_updates=0,new_outer_refits=0,actual_OUTER_FREEZE_written=False,
        query_truth_opened=False,official_score=None,root_review_still_required=True)
    write(Path(__file__).parent/'BLIND_ADAPTER_TESTS.json',record)
    print(dict(status='passed',checks=len(checks),optimizer_updates=0,OUTER_FREEZE_written=False))
if __name__=='__main__':run()
