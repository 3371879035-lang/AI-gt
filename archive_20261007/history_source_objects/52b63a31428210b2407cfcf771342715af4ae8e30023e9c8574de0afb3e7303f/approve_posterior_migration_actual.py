from pathlib import Path
import ast,json,hashlib,shutil,importlib.util
from datetime import datetime,timezone
R=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text('utf-8'))
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n','utf-8')
S=R/'model_dream/after_partition_posterior_feedback';F=R/'model_dream/frozen_cherry_2cc1982f1267';G=R/'reviews/POSTERIOR_MIGRATION_SOURCE_ROOT_REVIEW.json'
assert sha(S/'posterior_migration.py')=='2cc1982f12678358b2aff3a0f3c5c55c9b2ebf7bff0d2e755b98b808a48fa5fd'
assert sha(S/'actual_engineering/run.py')=='6722931b38c4ed00fafe3dce1e72bf17def3332d42c95a0b3376a29e66d9b5bd'
t=read(S/'SYNTHETIC_CONTRACT_RESULTS.json');assert t['status']=='PASS' and t['count']==22 and not t['actual_training_executed']
review=R/'reviews/CHERRY_MIGRATION_INDEPENDENT_SOURCE_REVIEW.json';assert sha(review)=='596e5cba5adc9d1c9e1a146ef35ece1528500edd18bacf1ebf068708c4f34732'
bindings=read(S/'HISTORY_BINDINGS.json')['input_hashes'];historical=[]
for p,h in bindings.items():
 p=Path(p)
 if p.name in ('SUPERVISOR.txt','RESEARCH_PLAN.json','HISTORY_DEFECTS_AND_RESEARCH_RESET.txt'):historical.append(str(p));continue
 assert sha(p)==h,str(p)
assert not F.exists() and not (S/'actual_engineering/START.json').exists()
files=['posterior_migration.py','test_synthetic.py','PROPOSAL.json','PROTOCOL.json','MODEL_DECISION.json','HISTORY_BINDINGS.json','SYNTHETIC_CONTRACT_RESULTS.json','actual_engineering/run.py']
for n in files:
 p=F/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(S/n,p)
old=(F/'actual_engineering/run.py').read_text('utf-8');shutil.copyfile(F/'actual_engineering/run.py',F/'actual_engineering/run_v1_preserved.py')
# Mechanical load order: same pre-numeric resource threshold and unchanged model.
oldload="    import numpy as np\n    mod=load(SOURCE/'posterior_migration.py','_cold_bayesian_partition');me=psutil.Process()"
newload="    mod=load(SOURCE/'posterior_migration.py','_cold_bayesian_partition')\n    import numpy as np\n    me=psutil.Process()"
assert old.count(oldload)==1;new=old.replace(oldload,newload)
oldsave="        np.save(folder/'prediction.npy',final['prediction']);reserve()"
newsave="        np.save(folder/'prediction.npy',final['prediction'])\n        np.save(folder/'selection_prediction.npy',selected['prediction'])\n        curves=dict(selection=selected['curves'],refit=final['curves'],selection_diagnostics=selected['diagnostics'],refit_diagnostics=final['diagnostics'])\n        write(arm+'_CURVES.json',curves)\n        reserve()"
assert new.count(oldsave)==1;new=new.replace(oldsave,newsave)
(F/'actual_engineering/run.py').write_text(new,'utf-8')
for n in files:
 if n.endswith('.py'):ast.parse((F/n).read_text('utf-8'))
assert sha(F/'posterior_migration.py')==sha(S/'posterior_migration.py')
# No numerical or scientific computation changed by the two source replacements.
assert new.replace(newload,oldload).replace(newsave,oldsave)==old
write(F/'ENGINEERING_LOAD_ORDER_AND_EVIDENCE_PATCH.json',dict(old_helper_sha256=sha(F/'actual_engineering/run_v1_preserved.py'),new_helper_sha256=sha(F/'actual_engineering/run.py'),scientific_source_unchanged=True,patches=['Load gated main before cached numpy import','Persist both curves and expected selection prediction before fresh cold child'],extra_fits=0,extra_sweeps=0,synthetic_scientific_contracts_passed_on_unchanged_main=22,helper_resource_plan_unchanged=True,AST_and_exact_replacement_equivalence=True))
files+=['actual_engineering/run_v1_preserved.py','ENGINEERING_LOAD_ORDER_AND_EVIDENCE_PATCH.json']
write(F/'SOURCE_FREEZE_MANIFEST.json',dict(time=datetime.now(timezone.utc).isoformat(),source_files={n:sha(F/n) for n in files},history_dynamic_bindings_historical_only=historical,original_manifest_status_historical=True))
write(G,dict(status='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING',time=datetime.now(timezone.utc).isoformat(),snapshot=str(F),engineering_helper_sha256=sha(F/'actual_engineering/run.py'),source_files={n:sha(F/n) for n in files},actual_training_authorized=True,formal_training_authorized=False,root_read_entire_main_helper_tests_proposal_protocol=True,synthetic_contracts=22,independent_review_sha256=sha(review),same_family_inference_graph_deepening=True,actual_mixing_cause_unproved=True,scientific_source_unchanged_after_synthetic=True,mechanical_helper_patch_no_additional_fits=True,approved_fits=4,max_backfit_sweeps=640,native_threads=1,preimport_gib=5.9,reserve_gib=5,total_busy_core_cap=20,outer_scored=False,candidate=False))
sp=importlib.util.spec_from_file_location('_root_start',R/'reviews/approve_recovery_and_local_rfm.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
print(json.dumps(m.start('posterior_migration',F/'actual_engineering/run.py',G,F/'actual_engineering/START.json')))
