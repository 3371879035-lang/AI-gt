"""Freeze checked local source before any effect search; no network weights."""
import subprocess
from common import ROOT,PYTHON,read,write,sha
phase=ROOT/'grande_origin_v31';source=ROOT/'grande_origin_v31_source'
checks=read(phase/'TESTS.json');actual=read(phase/'ACTUAL_PRE_FREEZE_GATE.json')
if not checks['passed'] or not actual['passed'] or len(actual['records'])!=6:raise ValueError('Tests/actual FIT gate')
if sha(source/'model.py')!=sha(phase/'grande_model.py'):raise ValueError('Actual checked source binding')
write(source/'READY.json',dict(root_independent_checks=read(source/'TESTS.json'),combined_checks=checks,
    actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),sources={n:sha(source/n) for n in ('model.py','test_grande.py','METHOD.md')}))
subprocess.run([str(PYTHON),'-X','utf8','-B',str(phase/'controller.py'),'prepare'],cwd=phase,check=True)
session=read(phase/'SESSION.json')
if sha(source/'model.py')!=session['sources']['grande_model.py']:raise ValueError('Bound freeze')
proposal=read(ROOT/'GRADIENT_HARD_TREE_ORIGIN_PROPOSAL.json')
proposal.update(status='independently_frozen_ready_to_launch',engineering_tests=checks,
    actual_FIT_gate=str(phase/'ACTUAL_PRE_FREEZE_GATE.json'),actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    session_sha256=sha(phase/'SESSION.json'),official_score_predicted=None,training_started=False)
write(ROOT/'GRADIENT_HARD_TREE_ORIGIN_PROPOSAL.json',proposal)
publisher=ROOT/'publish.py';text=publisher.read_text()
text=text.replace("'axial_context_v30'):","'axial_context_v30','grande_origin_v31_source'):")
text=text.replace("'axial_context_v30') and", "'axial_context_v30','grande_origin_v31_source') and")
text=text.replace("'axial_origin_v30'):","'axial_origin_v30','grande_origin_v31'):")
text=text.replace('AGG={',"AGG={'ROOT_CURVE_INTERPRETATION.json',",1)
publisher.write_text(text,encoding='utf8')
print(dict(frozen=True,source_sha256=session['sources']['grande_model.py'],session_sha256=sha(phase/'SESSION.json'),planned_inner=len(session['grammar'])*3))
