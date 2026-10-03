"""Root engineering review and immutable paired model-proposed pilot."""
from pathlib import Path
import sys,json,hashlib
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from freeze import freeze
from runner import put,sha
HERE=ROOT/'model_dream/parallel_next'
report=json.loads((HERE/'actual_engineering/REPORT.json').read_text('utf-8'))
assert sha(HERE/'power_algebra.py')=='1307b4fd0a0edcf0ed4ca45f05c60e342ea40ec6050eea164294d0cda6d1a257'
assert report['status']=='ACTUAL_DEV0_PAIRED_ENGINEERING_PASS_PENDING_ROOT_REVIEW'
assert report['outer_targets_decoded'] is False and report['outer_scored'] is False
assert report['synthetic']['status']=='PASS' and len(report['synthetic']['checks'])==13
assert all(a['same_process_cold_bitwise'] and a['fresh_process_cold_bitwise'] for a in report['arms'].values())
gate=dict(status='ROOT_SOURCE_TESTS_REAL_SMOKE_APPROVED',time=datetime.now(timezone.utc).isoformat(),
  source_files={'power_algebra.py':sha(HERE/'power_algebra.py')},
  causal_change='Model-selected dense learned noninteger joint power channels versus same-stage fit-X normalized additive channels; exact W07 epoch0.',
  source_author='Independent live gpt-6.1-sol; root reviewed source and boundaries',
  bounded_history_audit='CP order2/3, RBF composition, rational and distribution sources reviewed; not mathematical universal novelty.',
  exact_controls='Additive same prep/parameter shapes/seed/minibatch/normalization/loss/epoch protocol. RMS floor means only channels above1e-4 have unit initial RMS.',
  independent_of_active_D1=True,official_feedback_for_fit=False,repeat_seed_or_parameter_only=False,
  seed=2026100301,development_partitions_reused=True,
  real_smoke_report_sha256=sha(HERE/'actual_engineering/REPORT.json'),
  actual_engineering_source_sha256=sha(HERE/'actual_engineering/run.py'),
  root_read_full_source_and_actual_curves=True,synthetic_contracts=13,
  same_process_and_fresh_process_cold_replay=True,
  internal_selection_gain_only=True,interaction_superiority_established=False,outer_score_unknown=True,
  epoch_settings_contract='Worker emits integer epochs; malformed external settings int-coercion weakness disclosed, no foreign settings accepted in frozen route.',
  formal_dev0_replay='Same real smoke partition/seed; formal outer evaluation and reproducibility replay, not independent new evidence.',
  memory_estimate_gib=.6,measured_smoke_rss_gib=report['max_own_rss_gib'])
put(ROOT/'reviews/POWER_ALGEBRA_ROOT_ENGINEERING_REVIEW.json',gate)
family='MODEL_DREAM_P3_NONINTEGER_POWER_ALGEBRA'
candidates=[dict(experiment_id='DREAM_P3_'+arm.title(),family=family,module='power_algebra.py',
  config={'arm':arm},exact_control='DREAM_P3_Additive',memory_estimate_gib=.6)
  for arm in ('additive','product')]
result=freeze(candidates,{'power_algebra.py':HERE/'power_algebra.py'},'MODEL_POWER_ALGEBRA_PAIRED',
  'POWER_ALGEBRA_ROOT_ENGINEERING_REVIEW.json',seed=2026100301)
put(HERE/'FORMAL_FREEZE.json',result)
print(json.dumps(result))
