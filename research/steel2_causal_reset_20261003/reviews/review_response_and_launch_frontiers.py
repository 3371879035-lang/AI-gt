"""Root-read transport closure and separately bounded A/C engineering launches."""
from pathlib import Path
import sys,json,hashlib,ast,os,subprocess,math
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now
import psutil

def close_transport():
    S=ROOT/'model_dream/after_p9_feedback';E=S/'actual_engineering'
    pair=read(E/'COMPACT/PAIRED.json');assert pair['actual_fits']==4 and not pair['outer_scored'] and not pair['outer_targets_decoded']
    assert sha(S/'response_transport.py')=='3b10908e54eeb2c2e1df1f9ba263f2468ade8be5afa1bd242411194a759a5cfe'
    gate=read(ROOT/'reviews/RESPONSE_TRANSPORT_SOURCE_ROOT_REVIEW.json')
    arms={};bindings=[];epochs=0
    for arm in ('ordered','reciprocal'):
        P=E/'REPORTS'/arm;r=read(P/'REPORT.json');curves=r['selection_curves'];refit=r['refit_curves'];e=r['selected_settings']['epochs']
        assert r['same_process_bitwise'] and r['fresh_process_bitwise'] and r['Iron_bitwise']
        assert not r['outer_scored'] and not r['outer_targets_decoded'] and r['actual_fits']==2
        assert all(sha(ROOT/n)==h for n,h in r['input_hashes'].items())
        assert len(curves)==121 and len(refit)==e+1 and all(v['fit_self_support_labels_excluded'] for v in curves+refit)
        assert math.isclose(r['selected_inner_min'],min(v['selection_time_mae_min'] for v in curves),abs_tol=1e-10)
        assert all(all(d['checks'].values()) for d in r['stage_state'].values())
        assert all(v['passed'] and not v['query_target_used'] for v in r['actual_backward_FD'].values())
        assert all(v['clamped']==v['floored']==0 for v in r['actual_domains'].values())
        if arm=='reciprocal':assert all(v['max_reciprocity_error_min']==v['max_self_identity_error_min']==0 for v in r['actual_domains'].values())
        assert r['min_available_gib']>=5
        a=dict(pair['arms'][arm]);a.update(initial_selection_fit_min=curves[0]['fit_time_mae_min'],last_selection_fit_min=curves[-1]['fit_time_mae_min'],last_selection_inner_min=curves[-1]['selection_time_mae_min'],selected_selection_fit_min=curves[e]['fit_time_mae_min'],selection_three_cycle_min=r['selection_diagnostics']['mean_three_cycle_error_min'],refit_three_cycle_min=r['refit_diagnostics']['mean_three_cycle_error_min'])
        arms[arm]=a;epochs+=len(curves)-1+e
        bindings.append(dict(arm=arm,report_sha256=sha(P/'REPORT.json'),model_sha256=r['model_sha256'],prediction_sha256=r['prediction_sha256']))
    review=dict(status='ROOT_REVIEWED_COMPLETE_DEV0_INTERNAL_PAIR',event_id='MODEL_RESPONSE_TRANSPORT_COMPLETE_INTERNAL_PAIR',family='MODEL_DREAM_RESPONSE_TRANSPORT',problem_id='P2',time=now(),metric_scope='internal_selection_only',complete_internal_pair=True,complete_formal_family=False,outer_scored=False,policy_numeric_reward_emitted=False,actual_fits=4,actual_epochs=epochs,arms=arms,bindings=bindings,source_sha256=sha(S/'response_transport.py'),source_gate_sha256=sha(ROOT/'reviews/RESPONSE_TRANSPORT_SOURCE_ROOT_REVIEW.json'),compact_sha256=sha(E/'COMPACT/PAIRED.json'),root_read_full_source_all_actual_selection_refit_curves=True,decision='STOP_FIXED_COLD_TRANSPORT_RECIPE_FEEDBACK_NEW_FUNCTION_REQUIRED',diagnosis='Reciprocity and self identity are active and exact, and internal MAE improves by0.1522723min against ordered control. Both still trail matching W07 by1.247/1.399min. HealthyCDF density, zero floor/clamp, nonzero learning and fresh persistence rule out the observed numerical dead path, not all modeling failures. Both selected late114/111 within120: not convergence or irreducible-noise evidence. Residual three-cycle inconsistency is observed but its harmful causal role has not been isolated.',candidate=False,official_feedback_used=False,development_reused=True)
    path=ROOT/'reviews/RESPONSE_TRANSPORT_ROOT_ENGINEERING_RESULT_REVIEW.json';put(path,review)
    ledger=read(ROOT/'model_execution/ENGINEERING_REVIEW_LEDGER.json',[])
    if not any(v['event_id']==review['event_id'] for v in ledger):
        ledger.append(dict(event_id=review['event_id'],family=review['family'],problem_id='P2',family_complete=False,complete_internal_pair=True,metric_scope='internal_selection_only',root_review_sha256=sha(path),policy_reward_emitted=False,outer_scored=False,time=now()));put(ROOT/'model_execution/ENGINEERING_REVIEW_LEDGER.json',ledger)
    return review

def gate_and_launch(name,source,main,helper,gate_name,expected_main,expected_helper):
    S=ROOT/source;H=S/helper
    assert sha(S/main)==expected_main and sha(H)==expected_helper
    ast.parse((S/main).read_text('utf-8'));ast.parse(H.read_text('utf-8'))
    proposal=read(S/'PROPOSAL.json')
    synthetic=read(S/('SYNTHETIC_REPORT.json' if name=='input_deformation' else 'SYNTHETIC_CONTRACT_RESULTS.json'))
    assert synthetic['status'] in ('PASS','SYNTHETIC_ONLY_PASS')
    if name=='physical_curvature':assert synthetic['contracts']==23 and all(synthetic['checks'].values()) and not synthetic['official_data_loaded']
    else:assert synthetic['contract_groups']==8 and not synthetic['real_data_models_labels_loaded']
    files={p.relative_to(S).as_posix():sha(p) for p in S.glob('*') if p.is_file() and p.suffix in ('.py','.json','.md') and p.name!='SOURCE_MANIFEST.json'}
    if name=='input_deformation':assert all(sha(ROOT/n)==h for n,h in proposal['input_bindings'].items())
    gate=dict(status='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING',time=now(),actual_training_authorized=True,formal_training_authorized=False,engineering_helper_sha256=sha(H),proposal_sha256=sha(S/'PROPOSAL.json'),source_files=files,main_sha256=sha(S/main),root_read_full_main_helper_contracts_proposal=True,approved_scope='Exactly originaldev0 pairedselection-to-ownrefit; outertargets remainNaN; noouterevaluation or repeat/rescue',outer_scored=False,resources=dict(native_threads=1,total_machine_core_cap=20,memory_reserve_gib=5),benefit_established=False,history_scope='Bounded actual-source/completed-result comparisons, no exhaustive global novelty claim')
    put(ROOT/'reviews'/gate_name,gate)
    record_path=ROOT/'runtime'/(name+'_ACTUAL_PROCESS.json');old=read(record_path,{})
    for p in psutil.process_iter(['pid','create_time','exe','cmdline']):
        try:
            if p.info['cmdline'] and str(H) in p.info['cmdline']:raise RuntimeError('Exact owned helper already running '+str(p.pid))
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    if (H.parent/'START.json').exists() or (H.parent/'REPORT.json').exists():raise RuntimeError('Never implicitly rerun started actual helper')
    available=psutil.virtual_memory().available/2**30;busy=psutil.cpu_percent(interval=1)/100*psutil.cpu_count()
    if available<5.9 or busy+1>20:
        put(record_path,dict(status='DEFERRED_RESOURCE_BEFORE_TRAINING',time=now(),available_gib=available,used_cpu_cores=busy));return read(record_path)
    log=ROOT/'runtime'/(name+'_ACTUAL_LOG.txt');env=dict(os.environ)
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[k]='1'
    command=[r'D:\python\python.exe','-X','utf8','-B',str(H)]
    with log.open('w',encoding='utf-8') as f:p=subprocess.Popen(command,cwd=str(H.parent),stdout=f,stderr=subprocess.STDOUT,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    observed=psutil.Process(p.pid);record=dict(status='ACTUAL_ENGINEERING_LAUNCHED_NOT_BENEFIT',time=now(),pid=p.pid,create_time=observed.create_time(),exe=observed.exe(),cmdline=observed.cmdline(),helper_sha256=sha(H),source_gate_sha256=sha(ROOT/'reviews'/gate_name),native_threads=1,prelaunch_available_gib=available,prelaunch_total_used_cpu_cores=busy,log=str(log),outer_scored=False)
    assert record['cmdline']==command;put(record_path,record);return record

if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1] not in ('review','launch'):raise ValueError('review or launch')
    if sys.argv[1]=='review':
        r=close_transport();print(json.dumps(dict(status=r['status'],epochs=r['actual_epochs'],internal_gain_vs_control=r['arms']['ordered']['selected_inner_min']-r['arms']['reciprocal']['selected_inner_min'])))
    else:
        a=gate_and_launch('input_deformation','model_dream/open_frontier_A','main.py','actual_engineering/run.py','INPUT_DEFORMATION_SOURCE_ROOT_REVIEW.json','fc6292d049147b4b7c4ecbb8e4dcb8658a7aa776d4961b0a739eee3bff7e8c6a','8a9e7a63b99679e22cb818753776fd9e58530051e588c9d22ba5a1075bf649e3')
        c=gate_and_launch('physical_curvature','model_dream/open_frontier_C','physical_curvature.py','actual_engineering/run.py','PHYSICAL_CURVATURE_SOURCE_ROOT_REVIEW.json','f99e41f58f2da80a53924ea28bf2261dc0074c0c25b04c5cbfdd6fcae2e82182','cc597b0919b6286982d3dd3d40003537da2a0ab40e5d6da3af1c47ca0c1ebcb8')
        print(json.dumps(dict(A=a,C=c),ensure_ascii=False))
