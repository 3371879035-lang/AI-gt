"""Root-gated first adaptive conditional hinge paired internal pilot."""
from pathlib import Path
import sys, ast, json
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runner import read, put, sha, now
from approve_recovery_and_local_rfm import start
S = ROOT / 'model_dream/after_leaf_competition_feedback'
E = S / 'actual_engineering'
H = E / 'SOURCE/launch.py'
assert sha(S / 'adaptive_hinge.py') == '7429c47d7283e8670d2478bb66ef09b894b22fb39c8987cae5917519bab330df'
assert all(sha(S / n) == h for n,h in read(S / 'SOURCE_MANIFEST.json')['files'].items())
history = read(S / 'HISTORY_BINDINGS.json')
assert sha(S / 'ACTUAL_HISTORY.json') == history['actual_history_sha256']
assert all(sha(Path(r['path'])) == r['sha256'] for r in history['nearest_actual_sources'])
assert all(sha(S / r['path']) == r['sha256'] for r in history['primary']['primary_sources'])
tree = ast.parse((E / 'SOURCE/common.py').read_text('utf-8'))
inputs = next(ast.literal_eval(z.value) for z in tree.body if isinstance(z,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='INPUTS' for t in z.targets))
assert all(sha(ROOT / n) == h for n,h in inputs.items())
syn = read(S / 'SYNTHETIC_REPORT.json'); num = read(S / 'NUMERIC_REPORT.json')
assert syn['status'] == 'PASS' and syn['count'] == 38 and all(syn['checks'].values()) and not syn['official_data_model_loaded']
assert num['status'] == 'PASS' and num['count'] == 5 and num['synthetic_only']
independent_path = ROOT / 'reviews/ADAPTIVE_HINGE_INDEPENDENT_SOURCE_REVIEW.json'
ind = read(independent_path)
assert not ind['blockers'] and ind['source_sha256'] == sha(S / 'adaptive_hinge.py')
assert all(v['match'] and sha(S / v['path']) == v['actual'] for v in ind['hash_checks'])
source_files = ('adaptive_hinge.py','synthetic_contracts.py','numeric_contracts.py',
                'PROPOSAL.json','MODEL_DECISION.md','HISTORY_BINDINGS.json',
                'SYNTHETIC_REPORT.json','NUMERIC_REPORT.json')
helpers = ('SOURCE/common.py','SOURCE/launch.py','SOURCE/worker.py')
for p in [S/n for n in source_files if n.endswith('.py')] + [E/n for n in helpers]:
    ast.parse(p.read_text('utf-8'))
gate = ROOT / 'reviews/ADAPTIVE_HINGE_SOURCE_ROOT_REVIEW.json'
put(gate, dict(status='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING',time=now(),
    source_files={n:sha(S/n) for n in source_files},
    actual_engineering_source_files={n:sha(E/n) for n in helpers},
    independent_source_review_sha256=sha(independent_path),
    root_read_complete_model_helpers_tests_numeric_protocol_and_history=True,
    actual_training_authorized=True,formal_training_authorized=False,
    approved_scope='One fixed dev0 adaptive additive versus two-distinct-field conditional hinge-product pilot, original selection and own-fit rebuilt refit; no outer targets decoded or scored',
    maximum_worker_fits=4,maximum_structural_transitions=144,maximum_LP_calls=1396,
    maximum_LP_calls_per_fit=349,LP_time_limit_seconds=10,
    exact_control='Same intercept origin, seven fit-support quantiles, support24, shortlist4, fixed-dictionary physical LAD, growth12 and backward deletion; degree1 versus degree2',
    active_search_capacity_compute_not_equal=True, greedy_search_not_global_optimal=True,
    LP_certificate_scope='Fixed current-fit dictionary only; not search or generalization optimality',
    query_features_labels_excluded_from_growth_LP_and_pruning=True,
    selected_growth_prune_counts_only_transfer=True, own_refit_unreachable_clock_failclosed=True,
    positivity_fit_constraint_and_serving_floor_measured=True,
    actual_ownfit_state_and_same_fresh_bitwise_required=True,
    derivatives_scope='Frozen transformed-input and coefficient serving function; not through search/LP training',
    native_threads=1,preimport_gib=5.9,memory_reserve_gib=5,allowed_total_machine_used_core_cap=20,
    resource_limits='Sampled idle admission, max two arm workers; no OS affinity enforcement; fresh replay resources separate and launcher PID persisted by root, children identified by live monitor',
    primary_source='https://github.com/scikit-learn-contrib/py-earth',full_author_reproduction=False,
    external_data_weights_used=False,official_feedback_used=False,
    development_reused=True,outer_scored=False,candidate=False,benefit_unknown=True))
print(json.dumps(start('adaptive_hinge',H,gate,E/'LAUNCH_STARTED.json'),ensure_ascii=False))
