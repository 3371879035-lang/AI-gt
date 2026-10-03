"""Root mechanical export audit repair and zero-fit forensic authorization."""
from pathlib import Path
import json,hashlib,ast,datetime
R=Path(__file__).resolve().parents[1];S=R/'releases/information_candidate'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
old=S/'run_information_candidate.py';text=old.read_text('utf-8')
assert sha(old)=='52b28e313c8f6d8d1d78d5043704b4dcea855dc7e353c1d718d72b0e53384bac'
needle='    assert np.array_equal(oldiron.view(np.uint64),prediction[:,0].copy().view(np.uint64))'
replacement="""    newiron=np.asarray([float(r[1]) for r in new[1:]],dtype=np.float64)
    assert np.array_equal(oldiron.view(np.uint64),newiron.view(np.uint64))
    reference_model=warm.JointExperts.load(KIT/'e235_model.joblib')
    reference_prediction=reference_model.predict(frame[runtime.FEATURES].to_numpy(float),parent)
    assert all(a[1]==f'{v[0]:.10f}' and a[2]==f'{v[1]:.10f}' for a,v in zip(old[1:],reference_prediction))
    save('REFERENCE_COLD_VERIFICATION.json',{'all_322_reference_rows_reproduce_archived_E235_at_original_10_decimal_serialization':True,'reference_model_sha256':sha(KIT/'e235_model.joblib'),'reference_csv_sha256':hashlib.sha256(old_csv).hexdigest(),'same_target_free_current_runtime':True,'actual_fits':0,'query_labels_read':0,'Iron_raw_to_10decimal_roundtrip_maxAbs':float(np.max(np.abs(oldiron-prediction[:,0]))),'raw_candidate_Iron_bitwise_equals_parent':True,'exported_candidate_Iron_bits_and_strings_equal_E235':True,'original_v1_failed_only_raw_vs_serialized_bitwise_assertion':True})"""
assert text.count(needle)==1
new=text.replace(needle,replacement)
old_gate="def root_gate(command):\n    verify_sources();gate=read(OUT/'ROOT_EXECUTION_GATE.json')"
new_gate="""def root_gate(command):
    repair=read(OUT/'EXPORT_REPAIR_ROOT_GATE.json')
    if command!='cold' or repair.get('actual_fits_authorized')!=0 or repair.get('helper_sha256')!=sha(Path(__file__)) or repair.get('original_helper_sha256')!=sha(OUT/'run_information_candidate.py'):raise ValueError('Exact new zero-fit root export gate required')
    verify_sources();gate=read(OUT/'ROOT_EXECUTION_GATE.json')"""
assert new.count(old_gate)==1
new=new.replace(old_gate,new_gate).replace("choices=['train','cold']","choices=['cold']")
assert new.replace(new_gate,old_gate).replace(replacement,needle).replace("choices=['cold']","choices=['train','cold']")==text
ast.parse(new)
out=S/'run_cold_export_v2.py';assert not out.exists();out.write_text(new,'utf-8')
put(S/'EXPORT_REPAIR_ROOT_GATE.json',dict(status='ROOT_READ_APPROVED_ZERO_FIT_EXPORT_REPAIR',helper_sha256=sha(out),original_helper_sha256=sha(old),actual_fits_authorized=0,query_labels_authorized=0,changes=['compare the same exported ten-decimal Iron representation instead of raw binary float versus serialized float','zero-fit E235 reference model must reproduce all archived ten-decimal rows','CLI cold-only and exact new gate'],original_source_unchanged=True,model_unchanged_sha256=sha(S/'model.joblib'),v1_failure_preserved=True,scientific_recipe_unchanged=True,root_read_entire_new_helper=True,time=datetime.datetime.now(datetime.timezone.utc).isoformat()))

F=R/'reviews/function_train_roworder_forensic'
expected={'run.py':'d350522359adc89f25383ee166bf37bb92966302d1a9bb93d9fd4a715886582e','PROTOCOL.json':'3239d17f196c1688a5c350a4e695ad37263eb48ea87185b3dc3658f39c8a06bc','SOURCE_MANIFEST.json':'5517739ae6c1c0814b73261d604468e2a756ddca6c9d6c4fd267d5f50118ca34','AST_REPORT.json':'8ce88a3c449f450f507e183b5c4b12059d7c3faebf94873004a4fcfa1dbb3178'}
assert all(sha(F/n)==h for n,h in expected.items())
m=json.loads((F/'SOURCE_MANIFEST.json').read_text('utf-8'))
assert all(sha(R/p)==h for p,h in m['bound_sha256'].items())
ast.parse((F/'run.py').read_text('utf-8'))
put(R/'reviews/FUNCTION_TRAIN_ROWORDER_FORENSIC_ROOT_GATE.json',dict(status='ROOT_APPROVED_ONE_ZERO_FIT_ROWORDER_FORENSIC',helper_sha256=expected['run.py'],protocol_sha256=expected['PROTOCOL.json'],manifest_sha256=expected['SOURCE_MANIFEST.json'],AST_report_sha256=expected['AST_REPORT.json'],actual_fits_authorized=0,labels_authorized=0,root_read_entire_helper_and_protocol=True,no_tolerance_or_PASS_predefined=True,no_old_source_or_marker_edits=True,scope='measure three saved models, all rows batch variants, three fresh target-free cold loads, exact before/after hashes',time=datetime.datetime.now(datetime.timezone.utc).isoformat()))
print('Approved two distinct zero-fit checks; no training repetition.')
