"""Freeze lawful learned-support source and launch one finite phase."""
import subprocess
from datetime import datetime
from common import ROOT,PYTHON,read,write,sha

phase=ROOT/'retrieval_origin_v29';source=ROOT/'learned_retrieval_v29'
checks=read(phase/'TESTS.json');actual=read(phase/'ACTUAL_PRE_FREEZE_GATE.json')
if not checks['passed'] or not actual['passed'] or len(actual['records'])!=6:raise ValueError('Source/isolation gates')
write(ROOT/'RETRIEVAL_PRE_FREEZE_PROTOCOL.json',dict(
    standalone_first_test_invocation='Source imports task-common metric utility; first source-folder unittest invocation lacked parent PYTHONPATH and stopped before any test/FIT. Re-run with the parent import path passed16; the isolated phase has its own common.py and combined32 passed.',
    invalid_or_failed_training_evidence_used=False,
    paired_PC='Same tensors, FIT reconstruction exposure and budget; PC deliberately changes latent keys/support before the zero head. Not identical initial internal states.',
    turnover='Both position reordering and actual set-membership turnover recorded. Only set turnover supports changing the accessible reference set.',
    private_memory='Deployment depends on legal FIT features, actual IDs for exclusion/ties and target embeddings stored in model.pkl. These are not public aggregate artifacts.',
    source_sha256=sha(source/'model.py'),checks_sha256=sha(phase/'TESTS.json'),actual_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json')))
write(source/'READY.json',dict(root_independent_checks=dict(passed=True,tests=16),combined_checks=checks,
    actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),sources={n:sha(source/n) for n in ('model.py','test_retrieval.py','METHOD.md')}))
subprocess.run([str(PYTHON),'-X','utf8','-B',str(phase/'controller.py'),'prepare'],cwd=phase,check=True)
session=read(phase/'SESSION.json')
if sha(source/'model.py')!=session['sources']['retrieval_model.py']:raise ValueError('Bound source')
subprocess.run([str(PYTHON),'-X','utf8','-B',str(phase/'launch.py')],cwd=phase,check=True)
proposal=read(ROOT/'LEARNED_SUPPORT_RETRIEVAL_ORIGIN_PROPOSAL.json')
proposal.update(status='independently_frozen_finite_training_started',engineering_tests=checks,
    actual_FIT_gate=str(phase/'ACTUAL_PRE_FREEZE_GATE.json'),actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    frozen_session_sha256=sha(phase/'SESSION.json'),no_new_model_training_now=False,
    next_action='Read actual own-fold controls/curves and dynamic set turnover. Only after full gates launch the independent full FIT reconstruction auditor. Retire negative mechanisms without parameter sweeps.')
write(ROOT/'LEARNED_SUPPORT_RETRIEVAL_ORIGIN_PROPOSAL.json',proposal)
write(ROOT/'CURRENT_PHASE.json',dict(phase=phase.name,controller=str(phase/'controller.py'),status='frozen_finite_training_started',
    updated=datetime.now().astimezone().isoformat(),previous_actual_jobs_completed_and_reviewed=1339,
    counts_include_controls_and_blind_refits=True,prior_independent_audit_complete=True,engineering_tests=checks,
    frozen_session_sha256=sha(phase/'SESSION.json'),previous_review=str(ROOT/'embedding_origin_v28/FEEDBACK_REVIEW.json'),
    model_source_sha256=sha(phase/'retrieval_model.py'),scientific_promotion=False,new_submission_created=False,new_model_training_now=True))
publisher=ROOT/'publish.py';text=publisher.read_text(encoding='utf8')
text=text.replace("'numerical_embedding_v28'):","'numerical_embedding_v28','learned_retrieval_v29'):")
text=text.replace("'numerical_embedding_v28') and","'numerical_embedding_v28','learned_retrieval_v29') and")
text=text.replace("'embedding_origin_v28'):","'embedding_origin_v28','retrieval_origin_v29'):")
if "'RETRIEVAL_PRE_FREEZE_PROTOCOL.json'" not in text:text=text.replace('AGG={',"AGG={'RETRIEVAL_PRE_FREEZE_PROTOCOL.json',",1)
publisher.write_text(text,encoding='utf8')
print(dict(frozen=True,phase=phase.name,session_sha256=sha(phase/'SESSION.json'),new_candidate=False))
