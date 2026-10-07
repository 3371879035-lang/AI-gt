"""Root-only unique prelaunch receipt and native hidden CPU driver launch."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, subprocess, sys, time
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent
TASK = ROOT.parent
sys.path.insert(0, str(ROOT / 'snapshot'))
from resource_gate import alive, read, save, recorded_workers, lock_status

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def need(value, message):
    if not value:
        raise ValueError(message)

def main():
    need(not (ROOT/'LAUNCH_ATTEMPT.json').exists() and not (ROOT/'DRIVER.json').exists(), 'Unique native launch only')
    s = read(ROOT/'SESSION.json')
    ready = read(ROOT/'ENGINE_READY_NOT_FROZEN.json')
    need(s['sources'] == ready['sources'], 'Final engineering source dictionary exact')
    for n, h in s['sources'].items():
        need(sha(Path(s['snapshot'])/n) == h == sha(ROOT/n), 'Final independent freeze exact: '+n)
    state = read(ROOT/'STATE.json')
    need(len(state['jobs']) == 18 and state['completed_segments'] == 0 and all(r['status']=='ready' and r['completed_steps']==-1 for r in state['jobs'].values()), '18 new cold chains, no old checkpoints')
    for fold, plan in s['plans'].items():
        need(sha(plan['metric_truth']) == plan['metric_truth_sha256'], 'Separate metric packet byte identity; not loaded')
        for origin, p in plan['origin_packets'].items():
            need(sha(p['path']) == p['sha256'], 'Origin packet hash exact')
            z = np.load(p['path'], allow_pickle=False)
            need(set(z.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'} and not (set(z['fit_ids']) & set(z['query_ids'])), 'Physical FIT/query disjoint five-key packet')
            for key in ('fit_x', 'query_x'):
                if origin=='absolute_time':
                    need(np.isnan(z[key][:,23]).all(), 'Independent Time parent physically absent')
                elif origin=='dual':
                    need(np.isnan(z[key][:,22:24]).all(), 'Independent dual parents physically absent')
                else:
                    need(np.isfinite(z[key][:,22:24]).all(), 'Residual actual own-FIT teacher finite')
    old = Path(s['previous_alias_owner_phase'])
    d = read(old/'DRIVER.json')
    need(sha(old/'DRIVER.json')==s['previous_owner_driver_sha256'] and not alive(d), 'Previous exact recorded own driver dead')
    need(sha(old/'COMPLETED.json')==s['previous_owner_completed_sha256'], 'Previous finite normal completion exact')
    need(not recorded_workers([Path(p) for p in s['resource_states']]), 'No recorded task workers before unique new launch')
    need(not lock_status()['exists'], 'No existing shared start transaction')
    need(read(old/'reviewed_jobs.json')['root_scientific_review_completed'], 'Previous root scientific review closed')
    engine=read(ROOT/'ENGINE_TESTS.json')
    need(engine['passed'] and engine['checks_count']==20 and engine['sources']==s['sources'], 'Final 20 engine checks bound')
    policy=read(ROOT/'POLICY_TESTS.json')
    need(policy['status']=='passed' and policy['tests']==20, 'Actual finite history/policy checks')
    runtime=ROOT/'RUNTIME_POLICY_FINAL_REVIEW.json'
    gate=dict(schema='root_personally_reviewed_rank_geometry_launch_gate_v1', captured_utc=datetime.now(timezone.utc).isoformat(),
        passed=True, SESSION_sha256=sha(ROOT/'SESSION.json'), sources=s['sources'], engineering_gates=s['engineering_gates'],
        actual_control_gate_sha256=sha(ROOT/'ACTUAL_CONTROLS_PROTOCOL_GATE.json'),
        root_causal_plan_sha256=sha(ROOT/'ROOT_CAUSAL_PLAN.json'), protocol_repair_sha256=sha(ROOT/'PROTOCOL_PRE_FREEZE_REPAIR.json'),
        independent_runtime_review_sha256=sha(runtime) if runtime.exists() else None,
        root_full_controller_metric_prepare_read=True, root_model_math_adapter_worker_policy_read=True,
        source_frozen_before_new_long_optimization=True, previous_driver_identity=d, previous_driver_dead=True,
        old_completed_training_repeated=False, new_chains=18, actual_new_configs=6, same_seed_and_origin_packet_paired=True,
        label_blind_origin_packets_checked=9, metric_truth_arrays_not_opened=True,
        policy_actual_history_points=99, real_decide_priority_fit_feedback_calls_reviewed=True,
        terminal_history_policy_uplift_claimed=False, full_Dream_RSI_RRSI_replication=False,
        candidate_or_official_improvement_claimed=False, GPU_execution=False,
        declaration='15 mathematical tests,18 actual two-update/resume checks,20 policy and20 engine checks are engineering evidence, not efficacy.',
        max_workers=14, single_thread=True, deadline_iso=s['deadline_iso'])
    save(ROOT/'ROOT_PRELAUNCH_GATE.json', gate)
    args=['D:\\python\\python.exe','-X','utf8','-B',str(Path(s['snapshot'])/'controller.py'),'run','--run-dir',str(ROOT)]
    save(ROOT/'LAUNCH_ATTEMPT.json',dict(captured_utc=datetime.now(timezone.utc).isoformat(),args=args,source_sha256=sha(__file__),native_hidden=True,unique_attempt=True))
    # Start-Process creates a detached native Windows process, not a visible PTY child.
    def quote(v):
        return "'"+str(v).replace("'","''")+"'"
    arguments='@('+','.join(quote('"'+v+'"' if ' ' in v else v) for v in args[1:])+')'
    script=("$rankProc = Start-Process -FilePath "+quote(args[0])+" -ArgumentList "+arguments+
            " -WorkingDirectory "+quote(s['snapshot'])+" -WindowStyle Hidden -PassThru -RedirectStandardOutput "+quote(ROOT/'driver.stdout.log')+
            " -RedirectStandardError "+quote(ROOT/'driver.stderr.log')+"; $rankProc.PriorityClass = 'BelowNormal'; $rankProc.Id")
    p=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',script],capture_output=True,text=True,encoding='utf-8',creationflags=subprocess.CREATE_NO_WINDOW)
    need(p.returncode==0, 'Native Start-Process launch failed; do not repeat: '+p.stderr[-1000:])
    pid=int(p.stdout.strip().splitlines()[-1]); proc=psutil.Process(pid); created=proc.create_time()
    identity=dict(pid=pid,created=created,exe=proc.exe(),cmdline=proc.cmdline())
    need(identity['cmdline']==args and identity['exe'].lower()==args[0].lower(), 'Exact own native driver identity')
    save(ROOT/'NATIVE_LAUNCH_RECEIPT.json',dict(identity=identity,args=args,native_hidden=True,priority='BelowNormal',SESSION_sha256=sha(ROOT/'SESSION.json'),root_gate_sha256=sha(ROOT/'ROOT_PRELAUNCH_GATE.json')))
    print(json.dumps(dict(native_started=True,identity=identity,root_gate_sha256=sha(ROOT/'ROOT_PRELAUNCH_GATE.json')),ensure_ascii=False))

if __name__=='__main__':
    main()
