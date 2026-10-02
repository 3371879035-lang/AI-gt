"""Publish checked numerical prerequisites as prerequisites, never trained models."""
from common import ROOT,read
gate=read(ROOT/'LATENT_QUANTILE_PRIMITIVE_GATE.json')
if not gate['passed'] or gate['training_started']:raise ValueError('Prerequisite gate')
p=ROOT/'publish.py';t=p.read_text(encoding='utf8')
a="'RANK_GEOMETRY_PRE_FREEZE_PROTOCOL.json'";b="'RANK_GEOMETRY_PRE_FREEZE_PROTOCOL.json','RANK_METADATA_REPAIR.json','LATENT_QUANTILE_ORIGIN_PROPOSAL.json','LATENT_QUANTILE_PRIMITIVE_GATE.json'"
if a not in t:raise ValueError('Root aggregate anchor')
t=t.replace(a,b)
a="'shared_split_v22','rank_geometry_v23')";b="'shared_split_v22','rank_geometry_v23','latent_quantile_primitives_v24')"
# Only the source-folder tuple has this adjacency; the READY-gated folder tuple
# also matches, so do not require model READY for numerical primitives.
count=t.count(a)
if count!=2:raise ValueError('Expected source and model-gate allowlists')
t=t.replace(a,b,1)
p.write_text(t,encoding='utf8');compile(t,str(p),'exec')
print('Scoped publication includes numerical prerequisites and complete V23 aggregate review')
