"""Freeze checked local column-compression source before finite effect search."""
import subprocess
from common import ROOT,PYTHON,read,write,sha
phase=ROOT/'column_origin_v32';source=ROOT/'column_compression_v32'
checks=read(phase/'TESTS.json');actual=read(phase/'ACTUAL_PRE_FREEZE_GATE.json')
if not checks['passed'] or checks['tests']!=30 or not actual['passed'] or len(actual['records'])!=6:
    raise ValueError('Combined checks or six actual FIT paired gates missing')
if sha(source/'model.py')!=sha(phase/'column_model.py'):
    raise ValueError('Checked implementation identity')
write(source/'READY.json',dict(root_independent_checks=read(source/'TESTS.json'),combined_checks=checks,
    actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    sources={n:sha(source/n) for n in ('model.py','test_column.py','METHOD.md')}))
subprocess.run([str(PYTHON),'-X','utf8','-B',str(phase/'controller.py'),'prepare'],cwd=phase,check=True)
session=read(phase/'SESSION.json')
if sha(source/'model.py')!=session['sources']['column_model.py']:
    raise ValueError('Frozen source binding')
proposal=read(ROOT/'COLUMN_COMPRESSION_ORIGIN_PROPOSAL.json')
proposal.update(status='independently_frozen_ready_to_launch',engineering_tests=checks,
    actual_FIT_gate=str(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    session_sha256=sha(phase/'SESSION.json'),official_score_predicted=None,training_started=False)
write(ROOT/'COLUMN_COMPRESSION_ORIGIN_PROPOSAL.json',proposal)
publisher=ROOT/'publish.py';text=publisher.read_text(encoding='utf8')
text=text.replace("'grande_origin_v31_source'):","'grande_origin_v31_source','column_compression_v32'):")
text=text.replace("'grande_origin_v31_source') and", "'grande_origin_v31_source','column_compression_v32') and")
text=text.replace("'grande_origin_v31'):","'grande_origin_v31','column_origin_v32'):")
publisher.write_text(text,encoding='utf8')
print(dict(frozen=True,source_sha256=session['sources']['column_model.py'],
    session_sha256=sha(phase/'SESSION.json'),planned_inner=len(session['grammar'])*3))
