import json, hashlib, subprocess, sys, os
from pathlib import Path
import numpy as np
ROOT=Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\strict_program_trustgate_v1")
PY=sys.executable
required={'schema','fit_tokens','query_tokens','fit_targets','fit_parent_oof','query_parent','fold_train_0','fold_hold_0','fold_train_1','fold_hold_1','fold_train_2','fold_hold_2'}
forbid=('outer','test','query_y','query_target','label')
checks=[]; fail=[]
def ck(name,ok,detail=None):
    rec={'name':name,'pass':bool(ok)}
    if detail is not None: rec['detail']=detail
    checks.append(rec)
    if not ok: fail.append(name)
for name in ('runner.py','search_core.py','protocol.py','replay_v14.py','master_local.py','POLICY_SELECTION_TRUSTGATE_V1.json','DIAGNOSIS.json'):
    ck('source_exists:'+name,(ROOT/name).is_file())
for name in ('runner.py','search_core.py','protocol.py','replay_v14.py','master_local.py'):
    p=ROOT/name
    if p.is_file():
        q=subprocess.run([PY,'-X','utf8','-B','-m','py_compile',str(p)],cwd=ROOT,capture_output=True,text=True)
        ck('py_compile:'+name,q.returncode==0,q.stderr[-500:])
for d in range(3):
    p=ROOT/'caps'/f'dev{d}.npz'; ok=p.is_file(); ck(f'capsule_exists:dev{d}',ok)
    if ok:
        z=np.load(p,allow_pickle=False); keys=set(z.files)
        ck(f'capsule_keys:dev{d}',keys==required,{'missing':sorted(required-keys),'extra':sorted(keys-required)})
        bad=[k for k in keys if any(x in k.lower() for x in forbid)]
        ck(f'capsule_no_forbidden:dev{d}',not bad,bad)
        ck(f'capsule_schema:dev{d}',z['schema'].reshape(-1).tolist()==['strict_program_capsule_v12'])
        ck(f'query_labels_absent:dev{d}',not any(x in z.files for x in ('query_y','query_target','query_labels','outer_y','test_y')))
        q=subprocess.run([PY,'-X','utf8','-B','runner.py','--capsule',str(p)],cwd=ROOT,capture_output=True,text=True)
        try: out=json.loads(q.stdout)
        except Exception: out={}
        ck(f'dry_check:dev{d}',q.returncode==0 and out.get('effective_threads')==20 and out.get('query_labels_loaded') is False and out.get('correction_bound')==0.08, q.stderr[-500:])
pol=json.loads((ROOT/'POLICY_SELECTION_TRUSTGATE_V1.json').read_text(encoding='utf8'))
ck('policy_selected',isinstance(pol.get('selected_policy'),str))
ck('policy_no_outer_labels',pol.get('selection_uses_outer_labels') is False)
ck('policy_no_unknown_actions',pol.get('unknown_actions_fabricated') is False)
diag=json.loads((ROOT/'DIAGNOSIS.json').read_text(encoding='utf8')); mech=diag.get('mechanism',{})
ck('physical_l1_objective',mech.get('objective','').startswith('row-wise physical L1'))
ck('identity_zero_init','zero' in mech.get('identity_control','').lower() and 'initial' in mech.get('identity_control','').lower())
ck('trustgate_bound',float(mech.get('correction_bound',0))==0.08)
ck('gate_bias',float(mech.get('gate','').split('bias -')[-1])==4.0)
# no active local trustgate process; cloud WMAPE is a separate line and must not be touched
ps=subprocess.run(['powershell','-NoProfile','-Command',"Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*strict_program_trustgate_v1*' } | Select-Object -ExpandProperty ProcessId"],capture_output=True,text=True)
active=[x.strip() for x in ps.stdout.splitlines() if x.strip().isdigit() and x.strip()!=str(os.getpid())]
ck('no_active_trustgate_process',not active,active)
hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ('runner.py','search_core.py','protocol.py','replay_v14.py','master_local.py','POLICY_SELECTION_TRUSTGATE_V1.json','DIAGNOSIS.json')}
out={'schema':'strict_program_trustgate_admission_v1','status':'ADMITTED_FOR_LOCAL_RUN' if not fail else 'BLOCKED','checks':checks,'failed_checks':fail,'workers':10,'threads_per_worker':2,'effective_threads':20,'query_labels_loaded':False,'outer_labels_uploaded':False,'unknown_actions_fabricated':False,'candidate_zip_created':False,'source_hashes':hashes}
(ROOT/'ADMISSION_TRUSTGATE_V1.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'status':out['status'],'failed_checks':fail,'source_hashes':hashes},ensure_ascii=False,indent=2)); sys.exit(1 if fail else 0)

