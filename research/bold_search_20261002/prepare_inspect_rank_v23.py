from common import ROOT
p=ROOT/'inspect_rank_v23.py'
if p.exists():raise FileExistsError('Progress reader already exists')
t=(ROOT/'inspect_shared_v22.py').read_text(encoding='utf8').replace("phase=ROOT/'shared_origin_v22'","phase=ROOT/'rank_origin_v23'").replace("('soft_posterior_trees','shared_field_posterior')","('shared_field_posterior','rank_field_posterior')")
p.write_text(t,encoding='utf8')
