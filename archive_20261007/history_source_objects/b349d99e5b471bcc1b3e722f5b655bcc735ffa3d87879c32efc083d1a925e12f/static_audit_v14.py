from __future__ import annotations
import hashlib, json, os, subprocess, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
PY=Path(r'D:\python\python.exe')
checks=[]
def ok(name, value=True):
    checks.append({'name':name,'pass':bool(value)})
    if not value: raise AssertionError(name)
for name in ('runner.py','search_core.py','protocol.py','replay_v14.py','master.py','master_cloud.py'):
    p=ROOT/name; ok(f'source_exists:{name}',p.exists());
    subprocess.run([str(PY),'-X','utf8','-B','-m','py_compile',str(p)],check=True)
policy=json.loads((ROOT/'POLICY_SELECTION_V14.json').read_text(encoding='utf-8'))
ok('policy_status',policy.get('status')=='COMPLETED_LOO_INNER_REPLAY')
ok('policy_selected',policy.get('selected_policy') in ('rank_greedy','dual_worst','balanced','novelty_recovery','cost_aware'))
ok('no_outer_labels',policy.get('selection_uses_outer_labels') is False and policy.get('query_labels_loaded') is False)
ok('no_unknown_fabrication',policy.get('unknown_actions_fabricated') is False)
ok('world_isolation',policy.get('cross_world_rewards_mixed') is False and len(policy.get('worlds',[]))==3)
ok('stateful_replay',policy.get('stateful_replay') is True)
ok('context_limit_recorded',policy.get('context_alternative_paths_unknown') is True and policy.get('candidate_actions_reordered_only') is True)
for cap in sorted((ROOT/'caps').glob('dev*.npz')):
    z=np.load(cap,allow_pickle=False); keys=set(z.files)
    ok(f'capsule_keys:{cap.name}',keys=={'schema','fit_tokens','query_tokens','fit_targets','fit_parent_oof','query_parent','fold_train_0','fold_hold_0','fold_train_1','fold_hold_1','fold_train_2','fold_hold_2'})
    bad=[k for k in keys if any(t in k.lower() for t in ('outer','test','query_y','label'))]; ok(f'capsule_no_forbidden:{cap.name}',not bad)
    out=subprocess.check_output([str(PY),'-X','utf8','-B','runner.py','--capsule',str(cap)],cwd=ROOT,text=True)
    d=json.loads(out); ok(f'dry_check:{cap.name}',d['query_labels_loaded'] is False and d['effective_threads']==20 and d['workers']==10)
env=dict(os.environ); env.update({'STRICT_WORKERS':'8','STRICT_THREADS':'2'})
out=subprocess.check_output([str(PY),'-X','utf8','-B','runner.py','--capsule',str(ROOT/'caps/dev0.npz')],cwd=ROOT,text=True,env=env); d=json.loads(out); ok('cloud_config_8x2',d['effective_threads']==16 and d['workers']==8 and d['threads_per_worker']==2)
# V13 remains a separate frozen source; no write is performed by this audit.
v13=ROOT.parent/'strict_program_dream_v13'/'runner.py'; ok('v13_frozen_source_present',v13.exists())
report={'schema':'strict_program_dream_static_audit_v14','status':'PASS','no_training_started':True,'checks':checks,'selected_policy':policy['selected_policy'],'local_workers':10,'local_threads_per_worker':2,'cloud_workers':8,'cloud_threads_per_worker':2,'query_labels_loaded':False,'unknown_actions_fabricated':False,'candidate_zip_created':False}
(ROOT/'STATIC_AUDIT_V14.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(report,ensure_ascii=False,indent=2))
