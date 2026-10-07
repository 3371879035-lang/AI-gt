"""Adopt delegated evidence and reconcile actual state, no numeric imports or fits."""
from pathlib import Path
import datetime, hashlib, json, sys
R = Path(__file__).resolve().parents[1]
def read(p): return json.loads(p.read_text('utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p, v): p.write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False) + '\n', 'utf-8')
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
delegate = R / 'reviews/IRON_LATTICE_DELEGATED_ACTUAL_REVIEW.json'
d = read(delegate)
assert d['status'] == 'DELEGATED_ACTUAL_COMPLETE_EFFECTIVE_NEGATIVE_NO_ENGINEERING_FAILURE'
assert d['freshcold_verified'] == 8 and d['actual_originalworker_calls'] == 4 and d['actual_LPs'] == 2
for name, digest in d['evidence_sha256'].items():
    assert sha(R / name) == digest, name
H = R / 'model_dream/frozen_iron_lattice_5375cf9802dc/actual_engineering'
pair = read(H / 'PAIR_REPORT.json')
assert pair['status'] == 'COMPLETE_PAIRED_INTERNAL_ENGINEERING'
curve_review = {}
for arm in ('free', 'ordered'):
    p = H / 'PRIVATE' / arm
    curves = read(p / 'selection_CURVES.json')
    refit = read(p / 'refit_CURVES.json')
    diagnostics = read(p / 'selection_DIAGNOSTICS.json')
    assert len(curves) == 2 and len(refit) == 1
    assert read(p / 'selection_SETTINGS.json')['epochs'] == 0
    assert diagnostics['LP_status'] == 0 and diagnostics['primal_violation'] < 1e-6 and diagnostics['KKT_residual'] < 1e-6
    curve_review[arm] = dict(selection_curves=curves, refit_curves=refit,
        LP_status=diagnostics['LP_status'], LP_iterations=diagnostics['LP_iterations'],
        primal_violation=diagnostics['primal_violation'], KKT_residual=diagnostics['KKT_residual'],
        objective=diagnostics['objective'], terminal_fit_domain=diagnostics['terminal_fit_domain'])
review = dict(status='ROOT_ADOPTED_DELEGATED_COMPLETE_IRON_LATTICE_VALID_NEGATIVE', time=now(),
    delegated_review=delegate.relative_to(R).as_posix(), delegated_sha256=sha(delegate),
    source_sha256=sha(H / 'science/main.py'), helper_sha256=sha(H / 'run.py'),
    evidence_binding_count=len(d['evidence_sha256']), root_binding_check=True,
    root_read_complete_selection_and_refit_curves=True, actual_worker_calls=4, actual_LPs=2,
    arms=d['arms'], ordered_minus_free_inner_t=d['ordered_minus_free_same_checkpoint_inner_t'],
    fresh_cold_states=8, Time_all8_states_bitwise_parent=d['Time_all8_states_bitwise_parent'],
    persisted_file_checks=d['persisted_file_and_state_checks'],
    findings=d['findings'], disposition=d['disposition'], root_curve_review=curve_review,
    outer_scored=False, official_gain=False, candidate_created=False,
    limits=['All dev reused, internal 0/1 selection only', 'Small primal/stationarity/complementarity plus trusted solver status0, not complete independent dual certificate',
        'Free to ordered order-only slope difference proves this constraint changes the fit, not real physical causality or predictive benefit',
        'This family-specific fixed recipe stopped, not all shape functions disproved'])
rp = R / 'reviews/IRON_LATTICE_ROOT_ENGINEERING_RESULT_REVIEW.json'
put(rp, review)
compact = {k: review[k] for k in ('status','time','source_sha256','helper_sha256','actual_worker_calls','actual_LPs','arms','ordered_minus_free_inner_t','fresh_cold_states','Time_all8_states_bitwise_parent','disposition','limits','outer_scored','official_gain','candidate_created')}
put(R / 'reviews/IRON_LATTICE_PUBLIC_COMPACT.json', compact)
ledger = R / 'ENGINEERING_REVIEW_LEDGER.jsonl'
event = dict(id='MODEL_IRON_LATTICE_COMPLETE_INTERNAL_PAIR', time=review['time'], family='MODEL_IRON_CONDITIONAL_PARENT_LATTICE',
    root_review=rp.relative_to(R).as_posix(), root_review_sha256=sha(rp), status=review['status'],
    scope='internal paired engineering not formal outer reward', numeric_family_reward=False, official_reward=False, disposition=review['disposition'])
if not ledger.exists() or event['id'] not in ledger.read_text('utf-8'):
    with ledger.open('a', encoding='utf-8') as out: out.write(json.dumps(event, ensure_ascii=False) + '\n')
sys.path.insert(0, str(R / 'reviews'))
import monitor_open_frontiers
snap = monitor_open_frontiers.snapshot()
current = snap['actual_engineering']['metabalance']
entry = dict(status=review['status'], root_review=rp.relative_to(R).as_posix(), root_review_sha256=sha(rp),
    worker_fit_calls=4, actual_LPs=2, actual_passes=None, optimizer_updates=0, fresh_cold_states=8,
    outer_scored=False, official_gain=False, candidate_created=False, disposition=review['disposition'])
for name in ('CURRENT_STATE.json', 'RESEARCH_PLAN.json'):
    p = R / name
    state = read(p)
    state['latest_update_utc'] = now()
    state.setdefault('latest_root_reviewed_internal_pairs', {})['iron_lattice'] = entry
    state['next_model_selected_research'] = dict(status='META_BALANCE_ACTUAL_AND_MODEL_OWNED_NEXT_SOURCE',
        proposals=[dict(path='model_dream/frozen_metabalance_baf3cf927ab2/runtime_v2', status=current['status'],
            verified_launcher_alive=current['verified_launcher_alive'], arms=current.get('arms', {})),
            dict(model='independent_model_parallel_frontier', path='model_dream/after_iron_lattice_feedback', status='AUTONOMOUS_COMPLETE_FEEDBACK_HISTORY_AUDIT_NEXT_SOURCE_NOT_TRAINING')])
    state['actual_jobs_running_at_update'] = sum(a.get('worker_verified_alive', False) for a in current.get('arms', {}).values())
    state['candidate_preparation_delegated_to'] = 'physical_companion_independent_review'
    state['generalization_root_cause'] = 'Still unresolved; genuinely learned lower fit risk does not transfer, individual fixed mechanisms fail. Proposal model chooses next mechanism from complete feedback.'
    put(p, state)
text = ('Latest ' + now() + ': Iron conditional lattice actual four original calls/two solvedLP/eight fresh cold complete, both select0. '
    'Free/ordered inner20.256664/20.241707t vs parent20.111600t. Order constraint changes slope min-.135609 to0, fit falls but validation worsens; fixedrecipeSTOP, no knots/lambda/seed sweep. '
    'MetaBalance science/finalruntime independently reviewed, frozen baf3cf927 with root preflight before actual launch, unknown1.4GiB admission. '
    'Actual latest status=' + current['status'] + '. Model receives complete feedback and writes its own next mechanism; candidate audit delegated. '
    'No candidate/officialgain. All other AI and old dirs/Git untouched; native1/total20of22/pre5.9/reserve5. Prior paragraphs historical, current monitor prevails.\n')
for name in ('SUPERVISOR.txt', 'HISTORY_DEFECTS_AND_RESEARCH_RESET.txt'):
    with (R / name).open('a', encoding='utf-8') as out: out.write('\n' + text)
print(json.dumps(dict(status='ROOT_ADOPTED_IRON_ACTUAL_REVIEW_METADATA_RECONCILED', iron_review_sha256=sha(rp),
    metabalance_status=current['status'], metabalance_arms=current.get('arms'), time=now()), ensure_ascii=False))
