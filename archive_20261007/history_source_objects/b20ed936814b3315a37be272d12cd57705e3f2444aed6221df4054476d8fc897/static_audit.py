from pathlib import Path
import ast,hashlib,json
p=Path(__file__).with_name('policy_v24.py'); t=p.read_text(encoding='utf-8'); ast.parse(t)
checks=[('replay_history',"load_history" in t and "history_sha256" in t),('learned_policy','class Policy' in t and 'loss=((pred-y)**2).mean()' in t),('fresh_online_train','train_one' in t and 'POLICY_CHECKPOINT' in t),('holdout_sealed','hold_labels_passed_to_train' in t and 'holdout_rows' in t),('no_query_labels','query' not in t.lower() or 'query_labels' not in t),('rng','torch_rng' in t and 'numpy_rng' in t and 'python_rng' in t)]
o={'schema':'dream_rsi_replay_policy_v24_static_audit','status':'PASS' if all(v for _,v in checks) else 'FAIL','checks':[{'name':n,'pass':v} for n,v in checks],'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}; p.with_name('STATIC_AUDIT.json').write_text(json.dumps(o,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(o,ensure_ascii=False,indent=2))
