import pathlib,json,hashlib,ast
P=pathlib.Path(__file__).resolve().parent
old=json.loads((P.parent/'after_local_rfm_feedback/PROPOSAL.json').read_text(encoding='utf-8'))
proposal=dict(family='MODEL_DREAM_PRIVILEGED_CROSSFIT_TIME_DISTILLATION',status='SOURCE_AND_SYNTHETIC_ONLY_ROOT_GATE_REQUIRED',module='main.py',requires_warm_experts=False,arms=['zero_privilege','observed_iron'],fold='dev0',seed=2026100301,budget=dict(worker_fits=4,teacher_fits_max=12,student_fits_max=4,total_native_fits_max=16,total_boost_stages_max=1280,formal_authorized=False),resources=old['resources'],input_bindings=old['input_bindings'],parent_recipe_hash=old['parent_recipe_hash'],approval_gate='reviews/PRIVILEGED_DISTILLATION_SOURCE_ROOT_REVIEW.json',helper_status='Not authored or approved yet; no real fit authorized',unknown_benefit=True,outer_scoring=False,Iron_serving='matched parent unchanged',history_scope='bounded specific function audit, not universal novelty')
(P/'PROPOSAL.json').write_text(json.dumps(proposal,indent=2),encoding='utf-8')
for f in P.glob('*.py'):ast.parse(f.read_text(encoding='utf-8'))
manifest={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(P.iterdir()) if f.is_file() and f.name!='MANIFEST.json'}
(P/'MANIFEST.json').write_text(json.dumps({'status':'SOURCE_ONLY_NO_REAL_FIT','files':manifest},indent=2),encoding='utf-8')
print(json.dumps(manifest,indent=2))
