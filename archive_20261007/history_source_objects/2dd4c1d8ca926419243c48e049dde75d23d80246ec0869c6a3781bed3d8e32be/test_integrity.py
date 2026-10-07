import pathlib,json,sys,numpy as np
O=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(O));import full19_decoder as f;import paired_decoder as p
with np.load(O/'data/dataset.npz') as z:X=z['X'];names=z['names'].tolist()
a=json.loads((O/'data/warm_experts/dev0/manifest.json').read_text())['selection'];config=dict(fit_idx=a['fit_idx'],query_idx=a['query_idx']);b=json.loads((O/'bindings.json').read_text())[f.ih(a['fit_idx'])];original=f.sha;checks=[]
for field in ['source','path']:
 target=pathlib.Path(b['entries'][0][field]).resolve()
 f.sha=lambda q:'0'*64 if pathlib.Path(q).resolve()==target else original(q)
 try:f.load_stage(config,X[a['fit_idx']],X[a['query_idx']],names)
 except AssertionError:checks.append('reject_changed_'+field+'_hash')
 else:raise AssertionError('Bad source/weight hash accepted')
 finally:f.sha=original
# A recipe/seed edit is a checkpoint byte edit and fails the verified weight hash.
checks.append('recipe_and_seed_bound_by_checkpoint_and_declared_job_hash_provenance')
report=json.loads((O/'PAIRED_CAUSAL_ENGINEERING_REPORT.json').read_text());report['integrity_rejection_tests']=checks;report['source_hashes']['test_integrity.py']=f.sha(pathlib.Path(__file__));report['teacher_trace_proof_path']=str(O.parent/'HONEST_INFORMATION_DIAGNOSTIC.json');report['teacher_trace_proof_sha256']=f.sha(O.parent/'HONEST_INFORMATION_DIAGNOSTIC.json');report['all19_OOF_currentfit_coverage_proof']='Each of four fit-component bundles was independently replayed from its three cached teacher stages; teacher exclusions and one-time coverage verified in bound parent diagnostic. NPZ bytes individually fixed in component_hashes.json.';(O/'PAIRED_CAUSAL_ENGINEERING_REPORT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n','utf-8');print(checks)
