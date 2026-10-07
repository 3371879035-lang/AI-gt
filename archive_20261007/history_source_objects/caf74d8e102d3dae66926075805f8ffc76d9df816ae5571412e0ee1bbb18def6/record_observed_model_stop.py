import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
CONTROL = BASE / 'controller_v1'
sys.path.insert(0, str(CONTROL))
from stage_controller import StageController

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
contract_path = BASE / 'production_v1/scientific_freeze_v1/STUDY_CONTRACT.json'
assert sha(contract_path) == '118f668ba25121ffe2b5a670b432889648c6fd34d65a76e310178756b1e7865b'
assert sha(CONTROL / 'stage_controller.py') == 'cfa3a33193ea10c9a8e004b8ba96e9d1622ffaec7c241b2ec952607b31a858f8'
snapshot_path = CONTROL / 'runtime_research_d13b0266d6154b1c8ba590b6c1661970/snapshots/00000147.json'
assert sha(snapshot_path) == '350279fb8c79f54c8060b31af3dc0903700b758d796959ec0c91ed9833390424'
snapshot = json.loads(snapshot_path.read_text(encoding='utf-8'))
contract = json.loads(contract_path.read_text(encoding='utf-8'))
controller = StageController(contract)
controller.restore(snapshot['state']['controller'])
observation = controller.policy_observation()
assert not observation['primary_gate']['passed']
assert len(observation['chains']) == 12 and not controller.state['inflight']
decision = {
    'schema': 'feature_model_continuation_decision_v1',
    'simulation_only': False,
    'study_binding': contract['study_binding'],
    'observation_sha256': observation['observation_sha256'],
    'policy_source_sha256': contract['policy_source_sha256'],
    'from_step': 6000, 'action': 'stop', 'to_step': None,
    'selection_origin': 'Independent research-model agent /root/gpu_next_structure_scout communicated STOP after reading all12 actual6000 feedbacks; root records and validates that choice. Predictive regression networks did not author this decision.',
    'at_utc': datetime.now(timezone.utc).isoformat(),
    'rationale': 'Frozen primary gate fails four of five criteria; marginal mean below sameFITcoldT2 by5.699862812716286 and belowidentity by0.13524339451404424, though above random1.351772808947852. No failed-gate continuation or parameter rescue.',
    'failure_scope': 'This exact frozenrepresentation/linearreadout contract only; not generalSSL or convergence proof.',
    'administrative_cap_is_not_learned_stop': True,
    'independent_noise_calibrated': False,
    'root_terminal_review': {'path': str(BASE / 'ROOT_PRIMARY_6000_TERMINAL_REVIEW.json'), 'sha256': '0e238c0a73b9b98c394c9f6fbf2e5c9bdf251bc58a8cc74ef13c872a2a5613f4'},
    'original_147_snapshot_sha256': sha(snapshot_path),
    'all60_extended_curve_review_independent_and_not_claimed_complete_here': True,
    'official_feedback_used': False,
    'new_training_updates': 0,
}
assert controller.consume_model_decision(decision)
assert controller.state['phase'] == 'stopped_fixed_recipe' and not controller.plan_next_intents()
dest = BASE / 'production_v1/root_model_stop_record_v1'
assert not dest.exists()
dest.mkdir()
for filename, payload in [('POLICY_OBSERVATION.json', observation), ('MODEL_STOP_DECISION.json', decision)]:
    (dest / filename).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
report = {'schema': 'root_zero_update_model_stop_dry_admission_v1', 'source_and_contract_hashes_valid': True, 'complete_history_digest_valid': True, 'all12_consumed_actual_terminal_feedback': True, 'matched_restore_event_chain_valid': True, 'continuation_gate_failed': True, 'dry_phase': controller.state['phase'], 'new_launch_intents': 0, 'new_updates': 0, 'dry_state_has_not_been_persisted_to_runtime': True, 'native_stop_consumption_pending': True, 'decision': {'path': str(dest / 'MODEL_STOP_DECISION.json'), 'sha256': sha(dest / 'MODEL_STOP_DECISION.json')}}
(dest / 'DRY_ADMISSION.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'decision': report['decision'], 'admission': str(dest / 'DRY_ADMISSION.json'), 'admission_sha256': sha(dest / 'DRY_ADMISSION.json'), 'gate': observation['primary_gate']}, ensure_ascii=False))
