"""Bind independently checked source/config to one finite phase, before launch."""
import subprocess
from datetime import datetime
from common import ROOT,PYTHON,read,write,sha
phase=ROOT/'axial_origin_v30';source=ROOT/'axial_context_v30'
checks=read(phase/'TESTS.json');actual=read(phase/'ACTUAL_PRE_FREEZE_GATE.json')
if not checks['passed'] or not actual['passed'] or len(actual['records'])!=6:raise ValueError('Engineering/actual FIT gates')
write(source/'READY.json',dict(root_independent_checks=read(source/'TESTS.json'),combined_checks=checks,
    actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),sources={n:sha(source/n) for n in ('model.py','test_axial.py','METHOD.md')}))
subprocess.run([str(PYTHON),'-X','utf8','-B',str(phase/'controller.py'),'prepare'],cwd=phase,check=True)
session=read(phase/'SESSION.json')
if sha(source/'model.py')!=session['sources']['axial_model.py']:raise ValueError('Bound source')
proposal=read(ROOT/'AXIAL_CONTEXT_ORIGIN_PROPOSAL.json')
proposal.pop('no_expected_official_score',None)
proposal.update(status='independently_frozen_ready_to_launch',engineering_tests=checks,actual_FIT_gate=str(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),session_sha256=sha(phase/'SESSION.json'),
    requested_official_target=96.53,official_score_predicted=None,no_new_model_training_now=True)
write(ROOT/'AXIAL_CONTEXT_ORIGIN_PROPOSAL.json',proposal)
publisher=ROOT/'publish.py';script=publisher.read_text()
if "'axial_context_v30'" not in script:script=script.replace('DIRS=[',"DIRS=['axial_context_v30','axial_origin_v30',",1)
if "'AXIAL_CONTEXT_ORIGIN_PROPOSAL.json'" not in script:script=script.replace('AGG={',"AGG={'AXIAL_CONTEXT_ORIGIN_PROPOSAL.json','GITHUB_METHOD_SCOUT_20261002.json','RECOVERY_EVIDENCE.json','RECOVERY_COMPLETED.json',",1)
publisher.write_text(script,encoding='utf8')
print(dict(frozen=True,source_sha256=session['sources']['axial_model.py'],session_sha256=sha(phase/'SESSION.json'),plan_inner_jobs=len(session['grammar'])*3,training_started=False))
