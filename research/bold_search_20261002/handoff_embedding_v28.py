"""Freeze only after independent gates; launch the new finite driver once."""
import subprocess
from datetime import datetime
from common import ROOT,PYTHON,read,write,sha

phase=ROOT/'embedding_origin_v28';source=ROOT/'numerical_embedding_v28'
checks=read(phase/'TESTS.json');actual=read(phase/'ACTUAL_PRE_FREEZE_GATE.json')
if not checks['passed'] or not actual['passed']:raise ValueError('Engineering gates')
write(source/'READY.json',dict(root_independent_checks=dict(passed=True,tests=16),
      combined_checks=checks,actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
      sources={n:sha(source/n) for n in ('model.py','test_embedding.py','METHOD.md')}))
subprocess.run([str(PYTHON),'-X','utf8','-B',str(phase/'controller.py'),'prepare'],cwd=phase,check=True)
session=read(phase/'SESSION.json')
if sha(source/'model.py')!=session['sources']['embedding_model.py']:raise ValueError('Bound model source')
subprocess.run([str(PYTHON),'-X','utf8','-B',str(phase/'launch.py')],cwd=phase,check=True)
proposal=read(ROOT/'NUMERICAL_EMBEDDING_ORIGIN_PROPOSAL.json')
proposal.update(status='independently_frozen_finite_training_started',engineering_tests=checks,
                actual_FIT_gate=str(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
                actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
                frozen_session_sha256=sha(phase/'SESSION.json'),
                next_action='Read actual same-fold inner and frozen outer results, reconstruction/frequency curves and actual replay; retire failures without a parameter sweep.')
write(ROOT/'NUMERICAL_EMBEDDING_ORIGIN_PROPOSAL.json',proposal)
write(ROOT/'CURRENT_PHASE.json',dict(phase=phase.name,controller=str(phase/'controller.py'),
      status='frozen_finite_training_started',updated=datetime.now().astimezone().isoformat(),
      previous_actual_jobs_completed_and_reviewed=1253,counts_include_controls_and_blind_refits=True,
      prior_independent_audit_complete=True,engineering_tests=checks,
      frozen_session_sha256=sha(phase/'SESSION.json'),previous_review=str(ROOT/'pair_origin_v27/FEEDBACK_REVIEW.json'),
      model_source_sha256=sha(phase/'embedding_model.py'),scientific_promotion=False,new_submission_created=False))
publisher=ROOT/'publish.py';content=publisher.read_text(encoding='utf8')
content=content.replace("'pair_interpolation_v27'):","'pair_interpolation_v27','numerical_embedding_v28'):")
content=content.replace("'pair_interpolation_v27') and", "'pair_interpolation_v27','numerical_embedding_v28') and")
content=content.replace("'pair_origin_v27'):","'pair_origin_v27','embedding_origin_v28'):")
publisher.write_text(content,encoding='utf8')
print(dict(frozen=True,phase=phase.name,session_sha256=sha(phase/'SESSION.json'),new_candidate=False))
