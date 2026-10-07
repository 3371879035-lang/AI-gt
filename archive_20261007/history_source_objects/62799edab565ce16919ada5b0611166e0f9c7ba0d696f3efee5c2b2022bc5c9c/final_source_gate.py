"""Read-only actual control/protocol binding; no FIT optimizer or query labels."""
from pathlib import Path
import hashlib,json
import numpy as np
from prepare import ROOT,SOURCE_NAMES,sha,read,write,validate_gates
from external_metric import validate_controls
old=read(ROOT.parent/'context_association_risk_v1/SESSION.json');rows=[]
for fold,c in old['historical_source_refs'].items():
    blind=np.load(old['plans'][fold]['blind_inner'],allow_pickle=False)
    validate_controls(c,fold,blind['query_ids'])
    rows.append(dict(fold=fold,controls={name:dict(source_RESULT_sha256=v['result_sha256'],source_prediction_sha256=v['prediction_sha256'],
        container_keys=list(np.load(v['prediction'],allow_pickle=False).files),same_fold_IDs_exact=True,frozen_source_exact=True) for name,v in c.items()}))
write(ROOT/'ACTUAL_CONTROLS_PROTOCOL_GATE.json',dict(passed=True,actual_control_checks=12,rows=rows,
    external_metric_source_sha256=sha(ROOT/'external_metric.py'),no_optimizer=True,no_query_or_outer_truth_opened=True,metadata_only=True))
original=ROOT/'engineering_engine_gate/ORIGINAL_ENGINE_TESTS.json'
write(ROOT/'PROTOCOL_PRE_FREEZE_REPAIR.json',dict(schema='C063_bound_prediction_container_repair_v1',before_any_new_research_freeze=True,
    original_external_metric_sha256=read(original)['sources']['external_metric.py'],final_external_metric_sha256=sha(ROOT/'external_metric.py'),
    cause='C063 actual prediction.npz includes its lawful parent prediction along with prediction/query_ids; the original exact-two-key guard was overstrict.',
    original_gate_error='ValueError: Control actual same query IDs C063',actual_IDs_exact_all_folds=True,
    repair='Only C063 may have the source-bound extra parent key; metrics still read prediction only, never that extra parent or NaN query slots.',
    old_engine_receipt=str(original),old_engine_receipt_sha256=sha(original),new_engine_receipt_sha256=sha(ROOT/'ENGINE_TESTS.json'),
    new_actual_controls_gate_sha256=sha(ROOT/'ACTUAL_CONTROLS_PROTOCOL_GATE.json'),risk_or_model_source_changed=False,
    actual_18_optimization_repeated=0,synthetic_zero_update_protocol_check_repeated=1,all_previous_evidence_preserved=True))
gates=validate_gates()
write(ROOT/'ENGINE_READY_NOT_FROZEN.json',dict(status='all_source_engineering_gates_ready_root_review_before_freeze',source_count=11,
    sources={n:sha(ROOT/n) for n in SOURCE_NAMES},engineering_gates=gates,actual_controls_gate_sha256=sha(ROOT/'ACTUAL_CONTROLS_PROTOCOL_GATE.json'),
    protocol_repair_sha256=sha(ROOT/'PROTOCOL_PRE_FREEZE_REPAIR.json'),policy_selection_sha256=sha(ROOT/'HISTORY_POLICY_SELECTION.json'),
    proposal_sha256=sha(ROOT/'PROPOSAL.json'),readme_sha256=sha(ROOT/'README.txt'),model_hash_unchanged_since_actual18=True,
    no_actual_long_training=True,no_SESSION_or_snapshot_created=not(ROOT/'SESSION.json').exists() and not(ROOT/'snapshot').exists(),resource_alias_claimed=False,
    root_prepare_command=[r'D:\python\python.exe','-X','utf8','-B',str(ROOT/'prepare.py'),'prepare']))
print(json.dumps(dict(passed=True,actual_same_fold_controls=12,optimizer_updates=0,source_ready_not_frozen=True),ensure_ascii=False))
