"""Read-only readiness receipt; never prepare, freeze, fit, or start workers."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
import prepare

ROOT=Path(__file__).resolve().parent
NAMES=['common.py','column_runtime.py','deep_model.py','recovery_model.py','association_model.py','worker.py',
       'resource_gate.py','policy.py','controller.py','external_metric.py','prepare.py']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def require(x,m):
    if not x:raise ValueError(m)
def main():
    for n in NAMES:compile((ROOT/n).read_text(encoding='utf-8-sig'),str(ROOT/n),'exec')
    sources={n:sha(ROOT/n) for n in NAMES}
    ct=read(ROOT/'CONTROLLER_TESTS.json');mt=read(ROOT/'MODEL_TESTS.json');at=read(ROOT/'ACTUAL_FIT_EQUIVALENCE_GATE.json');rt=read(ROOT/'RESOURCE_TESTS.json')
    require(ct['passed'] and ct['sources']==sources and ct['new_model_worker_processes_launched']==0
            and ct['model_optimizer_updates']==0 and ct['completed_worker_retrained'] is False,
            'Final actual preserved-zero-worker/current-engine source binding')
    require(mt['passed'] and mt['tests']==14 and mt['failures']==mt['errors']==0,'Fourteen model checks')
    for n,h in mt['sources'].items():require(sources[n]==h,'Model tested source '+n)
    require(at['passed'] and at['actualfoldchecks']==3 and at['tensor_gradients_AdamW_RNG_bitexact']
            and not at['outer_truth_opened'] and not at['new_research_worker_started'],'Three actual FIT tiny equivalence checks')
    for n,h in at['source_hashes'].items():require(sources[n]==h,'Actual FIT tested source '+n)
    require(rt['status']=='passed' and rt['check_count']==6 and rt['helper_sha256']==sources['resource_gate.py'],
            'Same-source six resource checks')
    grammar=read(ROOT/'GRAMMAR.json')
    require(len(grammar['new_configs'])==1 and grammar['new_configs'][0]['association_risk']=='margin_association',
            'Root selected one new intervention only')
    ordinary=prepare.actual_ordinary_checkpoints(grammar['control_refs'])
    require(not any((ROOT/n).exists() for n in ('SESSION.json','READY.json','snapshot','DRIVER.json','STATE.json')),
            'Ready draft must not be falsely called frozen or started')
    receipts=['MODEL_TESTS.json','RESOURCE_TESTS.json','ACTUAL_FIT_EQUIVALENCE_GATE.json','CONTROLLER_TESTS.json',
              'PRE_FREEZE_ENGINEERING_REPAIRS.json','GRAMMAR.json','PROPOSAL.json','README.md']
    value=dict(status='final_source_and_protocol_ready_for_root_prepare_not_frozen',
        captured_UTC=datetime.now(timezone.utc).isoformat(),sources=sources,receipt_hashes={n:sha(ROOT/n) for n in receipts},
        current_controller_math_checks=prepare.math_gate(),current_protocol_checks=len(ct['checks']),
        model_tests=14,resource_tests=6,actual_FIT_equivalence_folds=3,actual_FIT_engineering_updates_per_arm=2,
        new_experimental_configs=1,new_chains=3,old_ordinary_control_chains=3,
        ordinary_observed_caps={f:v['observed_max_steps'] for f,v in ordinary.items()},
        ordinary_measured_checkpoint_counts={f:len(v['checkpoints']) for f,v in ordinary.items()},
        old_ordinary_training_repeated=False,unmeasured_scores_fabricated=False,equal_actual_FLOPs_claimed=False,
        correct_branch_score_only_reward=True,model_optimizer_updates_by_engine_protocol=0,
        source_frozen=False,long_training_started=False,outer_truth_opened=False,
        deadline_iso='2026-10-03T03:00:00+00:00',max_local_new_workers=3,global_own_workers=14,
        CPU_start_max_percent=92,free_RAM_start_min_GiB=3,worker_threads=1,
        prepare_command=[r'D:\python\python.exe','-X','utf8','-B',str(ROOT/'prepare.py'),'prepare'],
        planned_run_command=[r'D:\python\python.exe','-X','utf8','-B',str(ROOT/'snapshot/controller.py'),'run','--run-dir',str(ROOT)],
        root_unique_prepare_and_long_launch_required=True)
    (ROOT/'ENGINE_READY_NOT_FROZEN.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(value,ensure_ascii=False))
if __name__=='__main__':main()
