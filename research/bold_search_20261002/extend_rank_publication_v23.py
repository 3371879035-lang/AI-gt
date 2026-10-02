"""Expand task-owned public source and aggregate allowlist, never private models."""
from common import ROOT
p=ROOT/'publish.py';t=p.read_text(encoding='utf8')
changes={"'RANK_GEOMETRY_ORIGIN_PROPOSAL.json','INNER_PROGRESS_READ.json'":"'RANK_GEOMETRY_ORIGIN_PROPOSAL.json','INNER_PROGRESS_READ.json','RANK_GEOMETRY_PRE_FREEZE_PROTOCOL.json'",
"'soft_posterior_v21','shared_split_v22')":"'soft_posterior_v21','shared_split_v22','rank_geometry_v23')",
"'soft_origin_v21','shared_origin_v22')":"'soft_origin_v21','shared_origin_v22','rank_origin_v23')"}
for a,b in changes.items():
    if a not in t:raise ValueError('Publisher anchor '+a)
    t=t.replace(a,b)
p.write_text(t,encoding='utf8');compile(t,str(p),'exec');print('Public source/aggregate list includes checked V23 source and phase')
