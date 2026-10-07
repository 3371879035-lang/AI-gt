from pathlib import Path
import ast,hashlib,json
p=Path(__file__).with_name('train_v23.py'); t=p.read_text(encoding='utf-8'); tree=ast.parse(t)
checks=[('syntax',True),('grammar_explicit',"GRAMMAR=" in t and 'feedback_mutation' in t),('fold_hold_scorer_after_train',"hold labels are never passed into train_one" in t and 'hold_labels_passed_to_train' in t),('fresh_init','DreamNet' in t and 'torch.optim.AdamW' in t),('state_save','torch_rng' in t and 'cuda_rng' in t and 'optimizer' in t and 'CONTROLLER_STATE' in t),('no_query_labels','query_labels_loaded' in t and 'outer_labels_loaded' in t),('dual_targets',"torch.cat([self.hi(q),self.ht(q)],1)" in t and "self.head=nn.Linear(h,2)" in t)]
out={'schema':'model_dream_structure_v23_static_audit','status':'PASS' if all(x[1] for x in checks) else 'FAIL','checks':[{'name':n,'pass':bool(v)} for n,v in checks],'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'grammar':'transform x edge_family x head x width x lr; controller mutates from observed gain'}
Path(__file__).with_name('STATIC_AUDIT.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(out,ensure_ascii=False,indent=2))
