"""Root source review and bounded engineering gates; no live source rewrites."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now
from freeze import freeze
A=ROOT/'model_execution/cpu_parallel/analytic_head'
manifest=read(A/'SOURCE_FILE_HASHES.json')
for row in manifest:assert sha(row['Path'])==row['Hash'].lower()
for row in read(A/'DEPENDENCY_HASHES.json'):assert sha(row['Path'])==row['Hash'].lower()
put(ROOT/'reviews/ANALYTIC_HEAD_SOURCE_ROOT_REVIEW.json',dict(
 status='ROOT_SOURCE_SYNTHETIC_APPROVED_FOR_BOUNDED_ACTUAL_X_ONLY_BENCHMARK',time=now(),
 source_files={Path(r['Path']).name:r['Hash'].lower() for r in manifest},
 root_read_full_main_thread_tests_dependencies=True,
 forward_geometry_bitwise_synthetic=True,backward_bitwise_golden=False,
 numerical_reason='One backbone pullback after summing hidden cotangents changes float32 accumulation order. Synthetic float64 and directional FD evidence separate algebraic equivalence from rounding.',
 synthetic_VJP_max_absolute=1.9073486328125e-5,synthetic_VJP_relative_L2=1.18644e-7,
 actual_scope='One preimport RAM-gated 57-teacher first64 fit-X-only benchmark: golden/analytic/thread4/thread8/auto forward and arbitrary VJP; full implicit/stopped derivatives on explicitly synthetic probe targets only.',
 numerical_gate=dict(anchor_and_raw_geometry='Require bitwise; no posthoc relaxation',
  backward_relative_L2=1e-5,tensor_scaled_absolute_eps_multiplier=16,
  absolute_scaling='16*dtype_eps*max(1,maxabs(golden_tensor)); also require relative L2 unless golden norm zero',
  solver_acceptance='Same source tolerances and certificate pass states; no changed objective or tolerances'),
 dynamic_thread_admission=True,worker_native_threads=1,minimum_available_GiB=5,
 live_D1_changes_authorized=False,real_target_learning_authorized=False,
 actual_benefit_unknown=True,source_synthetic_speed_not_actual_speed=True))
H=ROOT/'model_dream/independent_frontier/next_open_source';E=H/'actual_engineering'
assert sha(H/'heredity.py')=='ad233c9f8fa44962bceace8a1540b2249b3fd93db9e92d179acdeb80851e39ec'
assert sha(E/'run.py')=='0c974bd7ef9d673982ab5a0220de7a5b1ae2df724f038a588ab804015195e6ff'
assert sha(E/'REPORT.json')=='6b5d2376d8f4cead7aa887ee5379814ff24bdd3c5b3e4bb9e375f457ead86e89'
p=read(H/'PROPOSAL.json');r=read(E/'REPORT.json')
assert p['number_of_formal_jobs']==4 and p['fixed_seed']==2026100301
assert r['status']=='ACTUAL_DEV0_PAIRED_ENGINEERING_PASS_PENDING_ROOT_REVIEW'
assert not r['outer_targets_decoded'] and not r['outer_scored'] and r['synthetic']['contracts']==10
assert all(a['same_process_cold_bitwise'] and a['fresh_process_cold_bitwise'] and a['outer_Iron_bitwise_unchanged'] for a in r['arms'].values())
gate=dict(status='ROOT_SOURCE_TESTS_REAL_SMOKE_APPROVED',time=now(),source_files={'heredity.py':sha(H/'heredity.py')},
 root_read_full_source_history_actual_run_and_both_selection_refit_curves=True,
 proposal_sha256=sha(H/'PROPOSAL.json'),history_sha256=sha(H/'HISTORY_AUDIT.json'),
 real_smoke_report_sha256=sha(E/'REPORT.json'),actual_source_sha256=sha(E/'run.py'),synthetic_contracts=10,
 source_author='Independent gpt-6.1-sol model; original fixed four-job paired proposal unchanged',
 causal_change='Pure pair-edge gate p_ij vs p_ij*m_i*m_j, same branch graph/capacity/init/draws/optimizer/seed',
 topology_cost_and_stochastic_serving_gap_declared=True,finite_positive_guard_in_worker_and_engineering=True,
 internal_treatment_minus_control_min=r['arms']['heredity']['selected_time_mae_min']-r['arms']['independent']['selected_time_mae_min'],
 internal_evidence_not_outer_transfer='Treatment trails control internally; both improve parent and select epoch1. Single unchanged completed outer comparison follows model proposal; no parameter rescue.',
 reused_dev0_engineering_not_independent=True,all_development_partitions_reused=True,
 memory_estimate_gib=.64,measured_main_RSS_gib=r['max_own_rss_gib'],
 minimum_actual_available_gib=r['min_available_gib'],hard_cap_jobs=4,
 fresh_formal_process_replay_required=True,mechanism_benefit_established=False,
 no_official_score_fit=True,independent_of_active_D1=True)
put(ROOT/'reviews/HEREDITY_ROOT_ENGINEERING_REVIEW.json',gate)
candidates=[dict(experiment_id='DREAM_P5_'+arm.title(),family=p['family'],module='heredity.py',
 config=dict(p['config_common'],arm=arm),exact_control='DREAM_P5_Independent',memory_estimate_gib=.64)
 for arm in p['arms']]
result=freeze(candidates,{'heredity.py':H/'heredity.py'},'MODEL_HEREDITY_PAIRED','HEREDITY_ROOT_ENGINEERING_REVIEW.json',worker_name='experiment_worker_v3.py',seed=p['fixed_seed'])
assert len(result['jobs'])==4
put(H/'FORMAL_FREEZE.json',result)
print(json.dumps(result))
