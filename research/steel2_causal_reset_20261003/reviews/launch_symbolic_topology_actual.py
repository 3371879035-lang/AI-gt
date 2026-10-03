"""First bounded model-selected nonlinear expression lineage pilot."""
from pathlib import Path
import sys,ast,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now
from approve_recovery_and_local_rfm import start
S=ROOT/'model_dream/after_privileged_distillation_feedback';H=S/'actual_engineering/run.py'
assert sha(S/'main.py')=='edbc5b4afdf564eb34306491ba69b98c5874065e802e9ddeb24a56beec0e508a'
assert sha(H)=='a7c370ec31e45249e6faaebb2f82d57fa2a32d2af6af28770d6ded8b65545cc3'
assert all(sha(S/n)==h for n,h in read(S/'MANIFEST.json')['files'].items())
assert all(sha(Path(r['path']))==r['sha256'] for r in read(S/'HISTORY_BINDINGS.json'))
plan=read(S/'PROPOSAL.json');assert all(sha(ROOT/n)==h for n,h in plan['input_bindings'].items())
p=ROOT/'reviews/SYMBOLIC_TOPOLOGY_INDEPENDENT_SOURCE_REVIEW.json';ind=read(p)
assert ind['status']=='INDEPENDENT_SOURCE_REVIEW_NO_BLOCKERS' and ind['blocker_count']==0
assert all(sha(S/n)==h for n,h in ind['inspected_sha256'].items())
syn=read(S/'SYNTHETIC_REPORT.json');assert syn['status']=='SYNTHETIC_ONLY_PASS' and syn['contract_groups']==8 and not syn['real_data_models_labels_loaded']
files=('main.py','test_synthetic.py','PROPOSAL.json','MODEL_DECISION.md','PROTOCOL.md','SYNTHETIC_REPORT.json','HISTORY_BINDINGS.json','PRIMARY_SOURCE_RECEIPT.json','actual_engineering/run.py','actual_engineering/SOURCE_PLAN.md')
for n in files:
    if n.endswith('.py'):ast.parse((S/n).read_text('utf8'))
gate=ROOT/'reviews/SYMBOLIC_TOPOLOGY_SOURCE_ROOT_REVIEW.json'
put(gate,dict(status='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING',time=now(),engineering_helper_sha256=sha(H),proposal_sha256=sha(S/'PROPOSAL.json'),source_files={n:sha(S/n) for n in files},independent_source_review_sha256=sha(p),root_read_complete_main_helper_tests_protocol_history_decision=True,
    actual_training_authorized=True,formal_training_authorized=False,
    approved_scope='One fixed dev0 random nonlinear expression search versus supervised subtree lineage pair; original internal selection and own-fit rebuilt refit; outer NaN',
    maximum_worker_fits=4,maximum_candidate_fits=1536,maximum_IRLS_updates=18432,maximum_initial_ridge_solves=1536,maximum_total_linear_solves=19968,
    candidate_topology_scope='Four genes bounded15nodes/depth4 under finite arithmetic grammar; not arbitrary model self-rewriting or complete DreamRSI/RRSI',
    exact_control='Same seeded first population, candidate count, grammar, robust raw-plus-expression readout and champion retention; later independent random programs versus fitness tournament subtree mutation/crossover',
    current_fit_only_topology_fitness_readout_and_stats=True,query_outcomes_checkpoint_only=True,own_refit_restarts_own_world=True,
    objective_scope='12 finite smoothL1 ridge IRLS updates; no exact LAD/convergence/global-search claim',
    full_learned_and_selected_models_same_fresh_checks_required=True,
    remaining_actual_checks='Root verifies finite actual persisted predictions and reports pre-floor Time domain counts separately; clipping incidence absent from model report is not assumed zero',
    seed_settings_validation_scope='Science casts provenance seed/epoch; fixed original worker arguments are hash-bound and inspected, no general arbitrary-config validation claim',
    native_threads=1,preimport_gib=5.9,memory_reserve_gib=5,allowed_total_machine_used_core_cap=20,max_arm_workers=2,
    resource_scope='Sampled all-machine admission and candidate guards; no global OS lock or continuous interruption within small solve',
    primary_source='https://github.com/heal-research/operon',full_author_reproduction=False,external_data_weights_used=False,
    unknown_benefit=True,development_reused=True,official_feedback_used=False,outer_scored=False,candidate=False))
print(json.dumps(start('symbolic_topology',H,gate,H.parent/'START.json'),ensure_ascii=False))
