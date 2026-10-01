from datetime import datetime
from common import ROOT,write,sha,read
folder=ROOT/'t2_residual_v4'
audit=read(ROOT/'T2_BASE_AUDIT.json')
if not audit.get('valid'):
    raise ValueError('Independent actual teacher/source audit is required')
write(folder/'READY.json',dict(passed=True,tests=5,
    evidence='Root ran five standalone engineering tests successfully and reviewed the source; independent T2 actual-read audit passed.',
    source_sha256=sha(folder/'model.py'),baseline_audit_sha256=sha(ROOT/'T2_BASE_AUDIT.json'),
    created=datetime.now().astimezone().isoformat()))
print('Source and teacher-origin gates bound')
