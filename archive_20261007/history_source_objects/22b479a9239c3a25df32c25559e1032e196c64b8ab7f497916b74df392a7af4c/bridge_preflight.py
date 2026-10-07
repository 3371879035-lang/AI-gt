"""Read-only selected-source checks and synthetic zero-update fixed-fit probe."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import copy,hashlib,importlib.util,json,pickle,shutil,sys
from pathlib import Path
import numpy as np
from provenance import read,sha,write,require,session_gate,externally_selected,worker_point,ROOT,RECOVERY,CORE

def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def must_fail(call):
    try:call()
    except (ValueError,KeyError):return True
    raise ValueError('Gate did not reject invalid bridge evidence')
def run():
    s=session_gate();state=read(RECOVERY/'STATE.json');rows=list(state['jobs'].values());checks=[]
    row=next(r for r in rows if r.get('best_source_result'));picked=externally_selected(row,s)
    checks.append(dict(name='actual_external_best_RESULT_metric_job_source_ID_gate',passed=True))
    changed=copy.deepcopy(row);changed['best_steps']+=1
    checks.append(dict(name='source_point_and_external_selected_step_mismatch_failclosed',passed=must_fail(lambda:externally_selected(changed,s))))
    changed=copy.deepcopy(row);changed['best_source_RESULT_sha256']='0'*64
    checks.append(dict(name='source_RESULT_tamper_failclosed',passed=must_fail(lambda:externally_selected(changed,s))))
    zero=next(r for r in rows if r.get('best_steps')==0)
    checks.append(dict(name='inherited_zero_parent_is_not_a_new_export_candidate',passed=must_fail(lambda:externally_selected(zero,s,for_export=True))))
    # No outer refit or truth process is created. Inspect already available blind
    # capsules as data-role dependencies, not scientific confirmation.
    cs=read(CORE/'SESSION.json');outer=[]
    for fold,plan in cs['plans'].items():
        p=Path(plan['outer']);require(sha(p)==plan['outer_sha256'],'Existing lawful outer blind packet source')
        with np.load(p,allow_pickle=False) as d:
            require(set(d.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'},'No query/outer truth in refit packet')
            require(not(set(d['fit_ids'])&set(d['query_ids'])),'Blind refit actual IDs excluded')
            require(d['fit_x'].shape[1]==24 and d['query_x'].shape[1]==24,'Time legal-parent feature schema')
            outer.append(dict(fold=fold,blind_packet=str(p),blind_packet_sha256=sha(p),fit_rows=len(d['fit_ids']),query_rows=len(d['query_ids']),query_truth_physically_absent=True))
    checks.append(dict(name='existing_outer_packet_hash_and_five_key_physical_label_boundary',passed=True))
    # Synthetic only, no actual optimizer update. A clean private source mirror
    # ensures the exporter imports recovery_model rather than silently using base.
    scratch=Path(__file__).parent/'zero_update_protocol'
    require(not scratch.exists(),'Preserve prior zero-step protocol evidence')
    (scratch/'head_source').mkdir(parents=True)
    for name,h in s['sources'].items():
        shutil.copy2(Path(s['snapshot'])/name,scratch/'head_source'/name)
        require(sha(scratch/'head_source'/name)==h,'Synthetic runtime exact source copy')
    exporter=module(Path(__file__).parent/'full_export_recovery.py','recovery_bridge_export_probe')
    entry=exporter.head_module(scratch)
    require(entry.__name__=='recovery_model','Export must create RecoveryModel')
    rng=np.random.default_rng(103);raw=np.column_stack([rng.normal(size=(96,21)),np.arange(96)%2+1]);x=np.column_stack([raw,np.full((96,2),100.)]);y=np.column_stack([np.full(96,100.),102.+raw[:,0]])
    model=entry.create(s['grammar'][0]);model.bind_ids(np.arange(96),np.arange(1000,1004))
    history=model.fit(x,y,selection=None,fixed=0,seed=s['seed'])
    require(model.steps==model.completed_steps==0 and not history['stage_events'],'Zero optimizer updates')
    require(all('selection' not in c for c in history['curves']),'Fixed export never receives query truth')
    query=x[:4].copy();before=model.net.state_dict();p=model.predict(query);loaded=pickle.loads(pickle.dumps(model,protocol=5))
    require(np.array_equal(p,loaded.predict(query)) and np.array_equal(p,query[:,22:24]),'Zero update initial parent/old Iron and save-load exact')
    checks.append(dict(name='RecoveryModel_fixed_zero_update_no_selection_parent_exact_save_load',passed=True))
    checks.append(dict(name='full_export_model_entry_is_recovery_not_original_deep',passed=True))
    write(Path(__file__).parent/'BRIDGE_PREFLIGHT_GATE.json',dict(status='passed',checks=checks,check_count=len(checks),
        recovery_sources=s['sources'],provenance_source_sha256=sha(Path(__file__).parent/'provenance.py'),
        derivative_exporter_sha256=sha(Path(__file__).parent/'full_export_recovery.py'),
        outer_dependencies=outer,actual_official_optimizer_updates=0,synthetic_optimizer_updates=0,
        no_new_outer_refit=True,outer_truth_opened=False,candidate_build_prepared=False,full_train_export_verified=False,
        source_mutated=False,claim_scope='Bridge boundary and zero-update fixed-fit only; no valid competition artifact yet.'))
    print(dict(status='passed',check_count=len(checks),optimizer_updates=0,full_train_export_verified=False))
if __name__=='__main__':run()
