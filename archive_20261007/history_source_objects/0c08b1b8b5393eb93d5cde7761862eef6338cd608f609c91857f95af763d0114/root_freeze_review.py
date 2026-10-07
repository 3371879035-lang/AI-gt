"""Root source/math/data/protocol approval for three fixed response pairs only."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json

ROOT = Path(__file__).resolve().parent
def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    proposal = read(ROOT/'PROPOSAL.json')
    checks = read(ROOT/'PROTOCOL_TESTS.json')
    review = read(ROOT/'PROTOCOL_SOURCE_REVIEW.json')
    math = read(ROOT/'ROOT_MATH_REVIEW_FINAL.json')
    fit = read(ROOT/'ACTUAL_FIT_RESPONSE_GATE.json')
    data = read(ROOT/'audit_data_binding/ROOT_DATA_BINDING_GATE.json')
    imports = read(ROOT/'PREPARE_IMPORT_PROTOCOL_GATE.json')
    assert review['passed'], 'Independent source review must finish before freeze'
    assert review['source_hashes']==checks['source_hashes'], 'Independent review must bind final source set'
    assert review['protocol_tests_sha256']==sha(ROOT/'PROTOCOL_TESTS.json')
    assert imports['passed'] and imports['source_hashes']==checks['source_hashes']
    assert Path(imports['metric_module']).resolve()==ROOT/'external_metric.py'
    assert imports['actual_controls']==12 and not imports['query_truth_opened']
    assert math['passed'] and math['mathematical_equations_accepted']
    assert fit['passed'] and data['passed'] and checks['passed']
    assert proposal['scope']=='own_inner_only_fixed_geometry_response_diagnostic'
    assert [(g['fold'],g['encoder_step']) for g in proposal['geometries']]==[('dev0',20480),('dev1',16384),('dev2',1280)]
    for name, h in checks['source_hashes'].items():
        path = ROOT/name if (ROOT/name).exists() else Path(proposal['canonical_source_snapshot'])/name
        assert sha(path)==h, 'Source moved after engineering checks: '+name
    assert fit['source_hashes']['response.py']==checks['source_hashes']['response.py']==math['source_reviewed_sha256']
    assert fit['TESTS_sha256']==math['TESTS_sha256']==sha(ROOT/'TESTS.json')
    assert fit['optimizer_updates']==fit['encoder_updates']==0
    assert not fit['query_labels_read'] and not fit['owninner_truth_read']
    assert data['strong_control_roles_verified']==12 and data['metric_or_outer_truth_file_reads']==0
    receipt = dict(schema='root_fixed_response_freeze_approval_v1', reviewer='root', passed=True,
        at_utc=datetime.now(timezone.utc).isoformat(), source_hashes=checks['source_hashes'],
        source_manifest_read=True, source_module_relocation_read=True,
        workers_physically_query_label_blind=True, whole_FIT_chunk_exclusion_read=True,
        all_three_and12_controls_before_metric_read=True,
        mathematical_risk='L2 free-intercept ridge slope in frozen same-FIT supervised RNC geometry; signed weights may extrapolate',
        source_identity_resource_and_deadline_read=True, measured_FIT_gate_is_engineering_only=True,
        independent_reviews={n:sha(ROOT/n) for n in ('PROTOCOL_SOURCE_REVIEW.json','ROOT_MATH_REVIEW_FINAL.json','ACTUAL_FIT_RESPONSE_GATE.json','audit_data_binding/ROOT_DATA_BINDING_GATE.json','PROTOCOL_TESTS.json','TESTS.json','PREPARE_IMPORT_PROTOCOL_GATE.json')},
        authorized_operations=['One independent source snapshot freeze','Three fixed own-inner response pairs with zero encoder/optimizer updates','One separate gated own-inner metric batch'],
        source_frozen=False, actual_jobs_launched=False, encoder_optimizer_updates=0,
        new_algorithm_claim=False, candidate_qualified=False, blind_outer_authorized=False,
        external_weights_or_data=False, outer_or689_orofficial_reward=False,
        predeclared_geometry_steps=[20480,16384,1280], ridge=.1, temperature=2., key_dimension=64,
        no_old_rank_restart=True, no_other_process_or_source_interference=True)
    (ROOT/'ROOT_FREEZE_GATE.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(passed=True,gate_sha256=sha(ROOT/'ROOT_FREEZE_GATE.json'),freeze=False,jobs=False)))

if __name__=='__main__': main()
