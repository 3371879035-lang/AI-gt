"""Bind and review a zero-fit descriptive diagnostic; never create corrections."""
from pathlib import Path
import datetime, hashlib, json

R = Path(__file__).resolve().parents[1]
H = R / 'model_dream/parent_world_causal_diagnostic/actual_caller'

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

a, c, d, start, gate = [read(H/n) for n in
    ('AGGREGATE_REPORT.json','COMPLETE.json','DECODE_RECEIPT.json','START.json','ROOT_GATE.json')]
assert c['status'] == 'COMPLETE_ZERO_FIT_DESCRIPTIVE_LOCAL_ONLY'
assert c['aggregate_report_sha256'] == sha(H/'AGGREGATE_REPORT.json')
assert c['private_binding_sha256'] == sha(H/'PRIVATE/INPUT_BINDING.json')
assert c['root_gate_sha256'] == sha(H/'ROOT_GATE.json') == start['root_gate_sha256']
assert c['identity'] == start['identity']
assert c['new_fits'] == c['checkpoint_loads'] == c['outer_labels_decoded'] == 0
assert d['decoded_rows'] == 1376 and d['outer_rows_left_NaN'] == 689
assert d['outer_target_values_decoded'] == 0
for rel, digest in gate['input_bindings'].items():
    assert sha(R/rel) == digest, rel
base = H.parent
for rel, digest in gate['source_files'].items():
    assert sha(base/rel) == digest, rel

bridges = {}
for part, count in (('A',1100),('B',276)):
    b = a['paired_world_bridges'][part]
    z = b['all_rows']
    assert z['n'] == count and z['same_rows'] and z['labels_cancel_in_residual_difference']
    assert not z['causal_effect_of_size']
    for grouping in ('by_feature_group','by_parent_block_pair'):
        groups = list(b[grouping].values())
        assert sum(x['n'] for x in groups) == count
        for field in ('mean','mean_abs'):
            weighted = sum(x['n'] * x['residual_right_minus_left'][field] for x in groups)/count
            assert abs(weighted-z['residual_right_minus_left'][field]) < 1e-12
    bridges[part] = dict(rows=count,
        mean_absolute_parent_change_min=z['residual_right_minus_left']['mean_abs'],
        mean_signed_residual_change_min=z['residual_right_minus_left']['mean'],
        residual_sign_flip_fraction=z['residual_sign_flip_fraction'],
        original_parent_mae_min=z['left']['residual_y_minus_parent']['mean_abs'],
        alternate_parent_mae_min=z['right']['residual_y_minus_parent']['mean_abs'])
decomp = a['cross_population_residual_gap']['decomposition']
assert abs(decomp['raw_restricted_mean_gap'] - decomp['within_feature_group_term'] - decomp['composition_term']) < 1e-12
assert decomp['within_term_still_contains_parent_world_and_unobserved_composition']
independent = read(H.parent/'INDEPENDENT_ACTUAL_REVIEW.json')
assert independent['failed_checks'] == [] and independent['check_count']==186
assert all(x['pass_'] for x in independent['checks'])
right_gap = (a['paired_world_bridges']['B']['all_rows']['right']['residual_y_minus_parent']['mean']
             - a['paired_world_bridges']['A']['all_rows']['right']['residual_y_minus_parent']['mean'])
assert abs(right_gap-independent['headline']['common_TR_OOF_A_B_signed_residual_gap_min']) < 1e-12
report = dict(status='ROOT_REVIEWED_ZERO_FIT_DESCRIPTIVE_SAME_ROW_PARENT_CHANGE',
    time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    source_sha256=gate['diagnostic_source_sha256'], helper_sha256=gate['helper_sha256'],
    recipe_hash=gate['parent_recipe_hash'], actual_fit_calls=0, checkpoint_loads=0,
    outer_target_values_decoded=0, official_scores_used=False,
    evidence_sha256={n:sha(H/n) for n in ('AGGREGATE_REPORT.json','COMPLETE.json','DECODE_RECEIPT.json','START.json','ROOT_GATE.json')},
    parent_world_origins=a['stage_origins'], same_row_bridges=bridges,
    signed_A_B_gap_min=decomp['raw_restricted_mean_gap'],
    alternate_TR_OOF_signed_A_B_gap_min=right_gap,
    paired_world_change_of_signed_A_B_gap_min=right_gap-decomp['raw_restricted_mean_gap'],
    independent_review=dict(path='model_dream/parent_world_causal_diagnostic/INDEPENDENT_ACTUAL_REVIEW.json',sha256=sha(H.parent/'INDEPENDENT_ACTUAL_REVIEW.json'),check_count=186,failed_checks=0,scope='Read-only source/hash and scalar arithmetic; no regeneration or new target decoding'),
    literal_spout_composition_term_min=decomp['composition_term'],
    within_spout_term_min=decomp['within_feature_group_term'],
    direct_findings=[
        'On identical rows parent predictions change with recipe-bound fit populations; residual labels cancel in the difference',
        'The alternate parent slightly improves A MAE and worsens B MAE; parent movement is not uniformly helpful',
        'Literal spout mixture proportions explain only the stated arithmetic composition term; within-group term is not a causal attribution',
        'A/B signed residual gap remains about0.508min in the common TR-OOF population versus0.528min originally; a simple global parent-origin mean offset does not explain the gap',
        'Both signed mean changes are much smaller than mean absolute parent movement; a global offset cannot reproduce the pointwise change'],
    boundaries=[
        'Retrospective TR-OOF B predictions depend on other B labels; never replace internal-selection parent or teacher with them',
        'Size, membership, preprocessing and fit-only calibration change together; causal size effect or unique root cause not established',
        'Overlapping OOF fits and reused development exposure prevent independent-trial or noise-bound claims',
        'No correction was fitted or served and no outer, test or official label/score was used'],
    next_research='Feed descriptive evidence to autonomous proposer; require any next mechanism to state its parent-origin dependence and exact control',
    sole_root_cause_established=False, official_gain=False, candidate_created=False,
    policy_reward_emitted=False)
(R/'reviews/PARENT_WORLD_DIAGNOSTIC_ROOT_RESULT_REVIEW.json').write_text(
    json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
print(json.dumps(dict(status=report['status'],bridges=bridges,sole_root_cause=False),ensure_ascii=False))
