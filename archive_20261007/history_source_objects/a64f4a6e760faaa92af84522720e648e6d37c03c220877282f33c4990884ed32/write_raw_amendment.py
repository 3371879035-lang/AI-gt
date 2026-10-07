"""Bind the raw-coordinate production choice without rewriting original proposal."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
proposal=BASE/'MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json'
assert sha(proposal)=='ab1460c34c4e95fe2abd38810d233e93a2eea9f679fbc52e8e8c3bf35f205026'
refs={}
for fold in range(3):
 p=HERE/'raw_packets_v1'/f'repeat_f{fold}_inner'/'MANIFEST.json'
 m=json.loads(p.read_text(encoding='utf-8'))
 assert m['engineering_or_training_updates']==0 and m['targets_physically_absent_from_SSL_features'] and m['query_truth_physically_absent']
 for f in m['files'].values():assert sha(f['path'])==f['sha256']
 refs[m['scope']]=dict(ref(p),files=m['files'])
value=dict(schema='feature_contrastive_raw_coordinate_production_amendment_v1',at_utc=datetime.now(timezone.utc).isoformat(),
 original_proposal=ref(proposal),status='source_engineering_only_not_frozen_not_running',
 production_input='fresh official raw21 float64 continuous fields + raw spout_no minus1, matching old exact ordered1468FIT/368query IDs',
 old_input='model_dream_v3 fit_x22 is already FIT standardized/clipped8. It is scope/ID/physical FIT label authority only, never an inverse-transformed raw bank.',
 coordinate_change_explicit=True,inverse_clip_used=False,
 objective_and_hypothesis_unchanged=True,
 controls='4arms x3fold12primaryheads6000; only identity/marginal SSL arms have fixed6000feature-only pretraining. Others skip SSL. No20k scientific admission solely from primitive ceiling.',
 paired_comparison_scope='All new arms share raw bank. Prior clipped-Mini/NCA/Transformer results are references and not exact input-coordinate causal controls. Actual cold T2 remains sameFIT raw-data performance control.',
 separated_packets=refs,
 builder_source=ref(HERE/'packet_builder.py'),contract_source=ref(HERE/'packet_contract.py'),
 packet_rebuild_updates=0,scientific_updates=0,official_feedback=None,
 parse_isolation='All official rows parsed for sample_id metadata only; numeric/category parse only thisfoldFIT+query union; physical targets parsed only FIT via skiprows before value columns. Original689 values and query targets unparsed.',
 staged_physical_isolation='SSL private capsule will whitelist code+features.pt only. Target/query feature files belong to head capsule, never copied into SSL capsule.',
 old_sources_and_records_preserved=True)
out=HERE/'RAW_COORDINATE_AMENDMENT.json'
assert not out.exists()
out.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(ref(out),ensure_ascii=False))
