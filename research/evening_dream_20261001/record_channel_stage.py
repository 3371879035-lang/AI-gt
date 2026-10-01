"""Record actual v15 preparation and execution without modifying frozen code."""
from pathlib import Path
import json
from datetime import datetime
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text('utf-8'))
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n','utf-8')
check=read(ROOT/'channel_context_v15/ENGINEERING_CHECKS.json')
cache=[read(p) for p in (ROOT/'channel_signature_cache_v15/results').glob('*/RESULT.json')]
write(ROOT/'CHANNEL_ENGINEERING_CHECKS.json',dict(channel_context_v15=check,blind_refit_tests_passed=3,cache_completed=len(cache),all_six_expert_replays_exact=all(x['expert_replay_exact'] for x in cache),maximum_forward_drift=max(x['expert_replay_max_drift'] for x in cache),maximum_channel_recomposition_error=max(x['channel_decomposition_max_error'] for x in cache),recomposition_threshold=1e-3,scientific_gain_not_established=True))
p=read(ROOT/'NEXT_CHANNEL_SIGNATURE_PROPOSAL.json');p.update(status='independently_frozen_actual_model_training_started',inner_driver=read(ROOT/'channel_context_v15/DRIVER.json'),finite_grammar=8,maximum_fold_evaluations=24,outer_cache_prepared=True,outer_choices_not_yet_selected=True,engineering_checks=str(ROOT/'CHANNEL_ENGINEERING_CHECKS.json'),direct_Time_teacher_independence_claim_forbidden=True)
write(ROOT/'NEXT_CHANNEL_SIGNATURE_PROPOSAL.json',p)
r=read(ROOT/'reviewed_jobs.json');r.update(current_phase='channel_context_v15_training_plus_blind_outer_effect_cache',NN_stage15_not_implemented_yet=False,latest_proposal='NEXT_CHANNEL_SIGNATURE_PROPOSAL.json',last_checked=datetime.now().astimezone().isoformat());write(ROOT/'reviewed_jobs.json',r)
with (ROOT/'SUPERVISOR.txt').open('a',encoding='utf-8') as f:f.write('\nLatest v15 override: inner named-channel cache finished60, all six expert forwards byte exact max drift0, recomposition max0.0001220703125 under declared1e-3. New channel_context_v15 independently frozen after5 unit checks and3 actual-fold short controls all exact; driver19960 created1790862466.9544804 launched21:47. Eight graphs Product/Attention x residual/Time x raw/signature, all PC, finite24fold evaluations. Direct-Time signature view still uses lawful FIT-trained teacher-function effects, do not call teacher-independent. channel_outer_cache_v15 has60 label-blind effects queued/launched; check its actual driver. channel_verification_v15 code prepared and3 blind tests passed but no frozen choices/session until both prerequisites completed and supervision review. Never restart completed v12-v14 or inner cache. First unit pc-schema mistake was repaired before real training, not negative scientific evidence. New hypothesis changes function representation, not depth/seed tuning. Delivery22:00 remains a checkpoint and finite reasonable lines may continue after it.\n')
with (ROOT/'STATUS.md').open('a',encoding='utf-8') as f:f.write('\n\nNamed-channel line is now implemented and independently frozen. At21:47 actual model search started (driver19960); 8 structures x3 folds at most24 inner evaluations. The60 inner representation jobs were derivative/artifact evaluations, not60 model trainings. Exact raw controls and label isolation tests passed. Outer representation cache is separately underway; label-blind refit code tested, choices not frozen yet. No new submission candidate or official-score improvement claimed.22:00 is a delivery checkpoint; finite useful research can continue.\n')
source=(ROOT/'publish_update.py').read_text('utf-8')
source=source.replace("PARENT='590c6648a3649729cf9ff89591417b063ebe5e66'","PARENT='b5020428b13daaa1c829ae8e6e7a1d7a3273fe0e'")
source=source.replace('GITHUB_UPDATE_RECORD.json','GITHUB_V15_RECORD.json').replace('Record official-FIT local table context and feature-task research','Record named expert function context and matched negative evidence')
(ROOT/'publish_v15.py').write_text(source,'utf-8')
print('V15 execution and exact-control evidence recorded; publication source prepared')
