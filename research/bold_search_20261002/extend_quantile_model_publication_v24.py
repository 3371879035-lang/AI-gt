"""Only checked source and aggregate metadata, never private latent states."""
from common import ROOT,read,sha
source=ROOT/'latent_quantile_v24';ready=read(source/'READY.json');phase=ROOT/'quantile_origin_v24'
if ready['root_independent_checks']!=dict(passed=True,tests=24):raise ValueError('Source gate')
for name,h in ready['sources'].items():
    if sha(source/name)!=h:raise ValueError('Checked source changed')
if not read(phase/'TESTS.json')['passed'] or not read(phase/'ACTUAL_PRE_FREEZE_GATE.json')['passed']:raise ValueError('Actual gate')
publisher=ROOT/'publish.py';t=publisher.read_text(encoding='utf8')
t=t.replace("'LATENT_QUANTILE_PRIMITIVE_GATE.json'}","'LATENT_QUANTILE_PRIMITIVE_GATE.json','LATENT_QUANTILE_PRE_FREEZE_PROTOCOL.json','AUDIT_COMPLETED.json'}")
t=t.replace("'rank_geometry_v23','latent_quantile_primitives_v24'):","'rank_geometry_v23','latent_quantile_primitives_v24','latent_quantile_v24'):")
t=t.replace("'rank_geometry_v23') and not", "'rank_geometry_v23','latent_quantile_v24') and not")
t=t.replace("'rank_origin_v23'):","'rank_origin_v23','quantile_origin_v24'):")
for required in ("'latent_quantile_v24'):","'quantile_origin_v24'):","'LATENT_QUANTILE_PRE_FREEZE_PROTOCOL.json'"):
    if required not in t:raise ValueError('Publication scope anchor')
compile(t,str(publisher),'exec');publisher.write_text(t,encoding='utf8');print('Source and aggregate-only scope extended')
