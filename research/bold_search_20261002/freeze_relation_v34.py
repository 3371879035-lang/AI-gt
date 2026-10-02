"""Freeze engineering-checked source, finite grammar and source-bound plans."""
import subprocess
from common import ROOT,PYTHON,read,write,sha
phase=ROOT/'relation_origin_v34';source=ROOT/'relation_graph_v34'
checks=read(phase/'TESTS.json');actual=read(phase/'ACTUAL_PRE_FREEZE_GATE.json')
if not checks['passed'] or checks['tests']!=52 or not actual['passed'] or len(actual['records'])!=6:
    raise ValueError('Combined engineering or six actual FIT gates absent')
if sha(source/'model.py')!=sha(phase/'relation_model.py'):raise ValueError('Source binding')
write(source/'READY.json',dict(root_independent_checks=read(source/'TESTS.json'),combined_checks=checks,
    actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    sources={n:sha(source/n) for n in ('model.py','test_relation.py','METHOD.md')}))
subprocess.run([str(PYTHON),'-X','utf8','-B',str(phase/'controller.py'),'prepare'],cwd=phase,check=True)
session=read(phase/'SESSION.json')
if session['sources']['relation_model.py']!=sha(source/'model.py'):raise ValueError('Frozen source differs')
p=read(ROOT/'RELATION_GRAPH_ORIGIN_PROPOSAL.json')
p.update(status='independently_frozen_ready_to_launch',engineering_tests=checks,
    actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    session_sha256=sha(phase/'SESSION.json'),training_started=False,official_score_predicted=None)
write(ROOT/'RELATION_GRAPH_ORIGIN_PROPOSAL.json',p)
print(dict(frozen=True,source_sha256=session['sources']['relation_model.py'],planned_inner=len(session['grammar'])*3))
