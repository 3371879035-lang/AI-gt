"""A reporting-only recovery and a separate first local-RFM actual pair."""
from pathlib import Path
import sys,os,subprocess,ast,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now
import psutil
def start(name,H,gate,marker):
    if marker.exists():raise RuntimeError('Already executed: '+str(marker))
    command=[r'D:\python\python.exe','-X','utf8','-B',str(H)]
    for q in psutil.process_iter(['cmdline']):
        try:
            if q.info['cmdline']==command:raise RuntimeError('Exact owned launcher exists')
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    ram=psutil.virtual_memory().available/2**30;busy=psutil.cpu_percent(interval=1)/100*psutil.cpu_count()
    record=ROOT/'runtime'/(name+'_ACTUAL_PROCESS.json')
    if ram<5.9 or busy+2>20:
        put(record,dict(status='DEFERRED_RESOURCE',time=now(),available_gib=ram,total_used_cpu_cores=busy));return read(record)
    env=dict(os.environ)
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[k]='1'
    log=ROOT/'runtime'/(name+'_ACTUAL_LOG.txt')
    with log.open('w',encoding='utf8') as f:p=subprocess.Popen(command,cwd=str(H.parent),env=env,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    q=psutil.Process(p.pid);assert q.cmdline()==command
    put(record,dict(status='ACTUAL_EXECUTION_LAUNCHED_NOT_BENEFIT',time=now(),pid=q.pid,create_time=q.create_time(),exe=q.exe(),cmdline=q.cmdline(),helper_sha256=sha(H),source_gate_sha256=sha(gate),prelaunch_available_gib=ram,prelaunch_total_used_cpu_cores=busy,native_threads=1,outer_scored=False,log=str(log)))
    return read(record)
if __name__=='__main__':
    A=ROOT/'model_dream/open_frontier_A/reporting_repair'
    assert sha(A/'recover.py')=='ec7315a2bc55be4fcd567e61c0bee00c7c01d5088fa71634f33a47c8243ea985'
    assert sha(A/'FAILURE_BINDINGS.json')=='e6f3472b75718a9de62be64b9d9898964d9dddb3d062c4a6a1e47090008f9b98'
    assert all(sha(A.parent/n)==h for n,h in read(A/'FAILURE_BINDINGS.json')['old_files'].items())
    ast.parse((A/'recover.py').read_text('utf8'))
    gate=ROOT/'reviews/INPUT_DEFORMATION_REPORTING_RECOVERY_ROOT_REVIEW.json'
    put(gate,dict(status='ROOT_APPROVED_ZERO_FIT_REPORTING_RECOVERY',time=now(),recovery_helper_sha256=sha(A/'recover.py'),failure_bindings_sha256=sha(A/'FAILURE_BINDINGS.json'),root_read_complete_recovery_source=True,new_fits_authorized=0,new_epochs_authorized=0,outer_scored=False,old_evidence_preserved=True,missing_resource_and_unsaved_diagnostics_remain_unknown=True))
    a=read(ROOT/'runtime/input_deformation_recovery_ACTUAL_PROCESS.json',{}) if '--rfm-only' in sys.argv else start('input_deformation_recovery',A/'recover.py',gate,A/'COMPACT.json')
    S=ROOT/'model_dream/open_source_rfm';H=S/'actual_engineering/run_v2.py'
    assert sha(S/'main.py')=='404e3b63a436b28dc20e285657cdc8d6be1a7aa68948a0a34ca0cec108869591'
    assert sha(H)=='4654514942b5a80e800fff67504323e490f3348c6d28030d026e01d88e0c14e4'
    assert sha(S/'actual_engineering/run.py')=='922bdf77ba9341fb77a8550bbc3038b412e031b99c1f34bbae6965f854c3d825'
    report=read(S/'SYNTHETIC_REPORT.json');assert report['status']=='SYNTHETIC_ONLY_PASS' and report['contract_groups']==8 and not report['real_models_data_labels_loaded']
    plan=read(S/'PROPOSAL.json');assert all(sha(ROOT/n)==h for n,h in plan['input_bindings'].items())
    history=read(S/'HISTORY_BINDINGS.json');assert sha(Path(history['old_source_path']))==history['old_source_sha256']
    files=('main.py','leaf_core.py','test_synthetic.py','SYNTHETIC_REPORT.json','PROPOSAL.json','HISTORY_BINDINGS.json','PRIMARY_SOURCE_RECEIPT.json','PRIOR_SYNTHETIC_FAILURE.json')
    for n in files:
        if n.endswith('.py'):ast.parse((S/n).read_text('utf8'))
    gate=ROOT/'reviews/LOCAL_RFM_SOURCE_ROOT_REVIEW.json'
    put(gate,dict(status='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING',time=now(),engineering_helper_sha256=sha(H),proposal_sha256=sha(S/'PROPOSAL.json'),source_files={n:sha(S/n) for n in files},root_read_main_leaf_test_helper_and_reporting_repair_diff=True,actual_training_authorized=True,formal_training_authorized=False,approved_scope='One PCA-versus-AGOP partition paireddev0 selection-to-ownfitrefit; outertargetsNaN;54maximumsolves',reporting_v2_only_no_scientific_changes=True,old_helper_preserved=True,primary_source='https://github.com/dmbeaglehole/xRFM',full_paper_reproduction=False,external_data_weights_used=False,outer_scored=False,candidate=False))
    b=start('local_rfm',H,gate,H.parent/'START.json')
    print(json.dumps(dict(A_reporting_only=a,localRFM=b),ensure_ascii=False))
