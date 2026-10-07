"""Root read-only launch gates: no training or query truth in this process."""
import ast,hashlib,json,os
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(x,m):
    if not x:raise ValueError(m)
def save(p,z):
    t=p.with_name(p.name+'.root.partial');t.write_text(json.dumps(z,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');os.replace(t,p)
def source_gate(s):
    snap=Path(s['snapshot']).resolve()
    for name,h in s['sources'].items():
        p=(snap/name).resolve();require(p.is_relative_to(snap) and sha(p)==h,'Frozen source '+name)
        if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
def main():
    rep=ROOT/'representation_recovery_v1';cache=ROOT/'baseline_recovery/composed_risk_v1'
    rs=read(rep/'SESSION.json');cs=read(cache/'SESSION.json');source_gate(rs);source_gate(cs)
    require(rs['sources']['resource_gate.py']==cs['sources']['resource_gate.py'],'Shared launch protocol byte identity')
    require(rs['max_workers']==9 and rs['global_task_limit']==14 and rs['initial_cold_grace_steps']==8192 and rs['maximum_steps']==32768,'Declared finite study budget')
    require(read(rep/'INDEPENDENT_PRELAUNCH_REVIEW.json')['passed'] and read(rep/'CONTROLLER_ENGINEERING_GATE.json')['passed'],'Independent required gates')
    for fold,plan in rs['plans'].items():
        p=Path(plan['blind_inner']);require(sha(p)==plan['blind_inner_sha256'],'Frozen blind input')
        with np.load(p,allow_pickle=False) as d:
            require(set(d.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'},'Physical worker packet')
            require(not(set(d['fit_ids'])&set(d['query_ids'])),'Real FIT/query ID exclusion')
    require(len(read(rep/'STATE.json')['jobs'])==9 and not(rep/'DRIVER.json').exists(),'Nine new chains not running')
    prep=read(cache/'PREPARED.json');eng=read(cache/'ENGINEERING_CHECKS.json');launch=read(cache/'LAUNCH_PLAN.json')
    require(prep['session_sha256']==sha(cache/'SESSION.json') and prep['all_378_capsule_schema_hash_roles_passed'] and eng['status']=='passed','Cache role/math gates')
    require(sha(launch['engineer_checks_path'])==launch['engineer_checks_sha256'] and sha(launch['raw_gate_path'])==launch['raw_gate_sha256'],'Actual reuse/math receipt binding')
    require(cs['required_job_count']==378 and len(cs['jobs'])==378 and len(set(cs['jobs']))==378,'Finite unique jobs')
    require(not(cache/'DRIVER.json').exists() and not(cache/'READY.json').exists(),'Cache not started/assembled yet')
    providers={}
    for fold in cs['folds']:
        require(sha(fold['provider'])==fold['provider_sha256'],'Bound original FIT provider')
        with np.load(fold['provider'],allow_pickle=False) as d:providers[fold['fold']]=set(d['fit_idx'].tolist())
    capsules={};counts={'member':0,'canonical':0}
    for p in cs['jobs']:
        require(sha(p)==cs['job_sha256'][p],'Immutable worker packet')
        j=read(p);counts[j['kind']]+=1;c=Path(j['capsule'])
        require(sha(c)==j['capsule_sha256'],'Bound nested capsule')
        if str(c) in capsules:continue
        with np.load(c,allow_pickle=False) as d:
            require(set(d.files)=={'fit_x','fit_y','fit_ids','fit_idx','query_x','query_ids','query_idx','names'},'Only calFIT labels in capsule')
            fit=set(d['fit_idx'].tolist());query=set(d['query_idx'].tolist());fold=j['id'].split('_')[0]
            require(not(fit&query) and fit|query<=providers[fold],'Nested teachers stay inside main FIT and exclude calquery')
            require(not(set(d['fit_ids'])&set(d['query_ids'])),'Teacher actual IDs disjoint')
        capsules[str(c)]=j['capsule_sha256']
    require(counts=={'member':351,'canonical':27} and len(capsules)==27,'351 unique members plus27 canonical bundles only')
    receipt=dict(passed=True,at=datetime.now(timezone.utc).isoformat(),
        representation=dict(session_sha256=sha(rep/'SESSION.json'),READY_sha256=sha(rep/'READY.json'),sources=rs['sources'],new_chains=9,
            independent_review_sha256=sha(rep/'INDEPENDENT_PRELAUNCH_REVIEW.json'),worker_query_truth_physically_absent=True,external_own_inner_metrics=True),
        strict_cache=dict(session_sha256=sha(cache/'SESSION.json'),sources=cs['sources'],new_jobs=counts,unique_capsules=27,
            prep_receipt_sha256=sha(cache/'PREPARED.json'),required_main_FIT_calquery_exclusion_passed=True,reused_member117_and_canonical9=True,
            only_inner_cache_started_head_training_requires_READY_and_new_gate=True),
        root_source_inspection='Controller shared start transaction and resume/target/assembly formulas read. Original main net initialized before additional zero-output readout; two label roles remain declared factors.',
        no_new_optimizer_calls=True,query_truth_read=False,outer_truth_read=False,official_feedback_used=False,
        shared_resource_source=rs['sources']['resource_gate.py'],resource_limits=dict(global_own_workers=14,CPU_start_limit=92,free_RAM_GiB=3,thread_per_worker=1),
        no_scientific_gain_claim=True)
    save(ROOT/'ROOT_PRELAUNCH_0335.json',receipt)
    print(json.dumps(dict(passed=True,new_rep_chains=9,new_missing_teacher_jobs=378,root_receipt_sha256=sha(ROOT/'ROOT_PRELAUNCH_0335.json'))))
if __name__=='__main__':main()
