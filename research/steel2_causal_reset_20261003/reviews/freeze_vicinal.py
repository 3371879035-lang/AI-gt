"""Root-reviewed bounded model-selected P4 causal comparison; no new recipe."""
from pathlib import Path
import sys,json,ast
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import put,sha,read,now
from freeze import freeze
HERE=ROOT/'model_dream/next_after_power'
actual=HERE/'actual_engineering'
decision_path=ROOT/'model_dream/after_vicinal_feedback/DECISION.json'
decision=read(decision_path)
assert sha(decision_path)=='dec78c162574232b78da3630383dc426e9e4f04458883d9cf7840766b208b2f0'
assert decision['decision']=='RECOMMEND_ONE_UNCHANGED_FOUR_JOB_FORMAL_COMPARISON'
report=read(actual/'REPORT.json')
assert sha(actual/'REPORT.json')=='bd265d6e82edc0c2e6a7616e234d49b2607c1a59083159655d60637f306018f3'
assert report['status']=='ACTUAL_DEV0_PAIRED_ENGINEERING_PASS_PENDING_ROOT_REVIEW'
assert not report['outer_targets_decoded'] and not report['outer_scored']
assert report['synthetic']['status']=='PASS' and len(report['synthetic']['checks'])==13
assert all(a['same_process_cold_bitwise'] and a['fresh_process_cold_bitwise'] and a['outer_Iron_bitwise_unchanged'] for a in report['arms'].values())
files={'local_vicinal.py':HERE/'local_vicinal.py','ordinal_geometry.py':actual/'dependencies/ordinal_geometry.py'}
assert sha(files['local_vicinal.py'])==decision['source']['sha256']
assert sha(files['ordinal_geometry.py'])==decision['source']['prep_sha256']
# Owned worker clone only adds a live memory-reserve callback. Learning_calls,
# target boundary, selection/refit, metrics and serving remain original.
old=(ROOT/'experiment_worker_v2.py').read_text('utf-8')
needle="    def callback():\n        if (root/'STOP').exists():raise RuntimeError('Explicit session stop requested')"
assert old.count(needle)==1
new=old.replace('import numpy as np\n','import numpy as np\nimport psutil\n',1).replace(needle,needle+"\n        if psutil.virtual_memory().available/2**30<5.0:raise MemoryError('Owned worker cannot preserve 5GiB reserve')")
worker=ROOT/'experiment_worker_v3.py'
if worker.exists():assert worker.read_text('utf-8')==new
else:worker.write_text(new,encoding='utf-8')
def function(tree,name):return next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
assert ast.dump(function(ast.parse(old),'learning_calls'))==ast.dump(function(ast.parse(new),'learning_calls'))
compile(new,str(worker),'exec')
gate=dict(status='ROOT_SOURCE_TESTS_REAL_SMOKE_APPROVED',time=now(),
    source_files={n:sha(p) for n,p in files.items()},
    causal_change='Fit-only same-spout local residual midpoint consistency versus same graph and two-forward-pass endpoint control.',
    source_author='Independent gpt-6.1-sol; independent feedback model recommends one unchanged complete comparison.',
    decision_path=str(decision_path),decision_sha256=sha(decision_path),
    real_smoke_report_sha256=sha(actual/'REPORT.json'),actual_engineering_source_sha256=sha(actual/'run.py'),
    root_read_full_source_and_actual_selection_refit_curves=True,synthetic_contracts=13,
    same_process_and_fresh_process_cold_replay=True,
    exact_controls='Same initialization/seed/optimizer/minibatches/two passes, half real endpoint L1 and half declared auxiliary residual regularizer. Midpoint W07 never claimed/evaluated.',
    internal_midpoint_minus_endpoint_mae_min=report['arms']['midpoint']['selected_time_mae_min']-report['arms']['endpoint']['selected_time_mae_min'],
    expected_benefit='Low; one bounded twofold outer comparison closes a still-unscored original causal contrast.',
    wording_overlay='Opening physical midpoint supervision docstring is inaccurate; actual auxiliary is a derived residual consistency assumption, not observed physical truth.',
    retired_ordinal_graph_imported=False,sole_prep_dependency_extracted=True,
    worker_sha256=sha(worker),worker_learning_calls_AST_identical_to_engineered_original=True,
    worker_change='Live 5GiB fail-closed callback only, no scientific or checkpoint changes.',
    formal_fresh_process_replay='Root performs separate source-bound cold-prediction verification after each completed formal job, without using labels.',
    independent_of_active_D1=True,official_feedback_for_fit=False,repeat_seed_or_parameter_only=False,
    development_partitions_reused=True,formal_dev0_replay_not_independent=True,
    outer_score_unknown=True,mechanism_benefit_established=False,seed=2026100301,
    hard_cap_formal_jobs=4,no_parameter_rescue=True,memory_estimate_gib=.6,
    measured_actual_RSS_gib=report['max_own_rss_gib'])
put(ROOT/'reviews/VICINAL_ROOT_ENGINEERING_REVIEW.json',gate)
family='MODEL_DREAM_P4_LOCAL_RESIDUAL_VICINAL_CONSISTENCY'
candidates=[dict(experiment_id='DREAM_P4_'+arm.title(),family=family,module='local_vicinal.py',
    config={'arm':arm},exact_control='DREAM_P4_Endpoint',memory_estimate_gib=.6)
    for arm in ('endpoint','midpoint')]
result=freeze(candidates,files,'MODEL_VICINAL_PAIRED','VICINAL_ROOT_ENGINEERING_REVIEW.json',
    worker_name='experiment_worker_v3.py',seed=2026100301)
assert len(result['jobs'])==4
put(HERE/'FORMAL_FREEZE.json',result)
print(json.dumps(result))
