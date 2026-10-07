import os
from pathlib import Path
W = Path(r'D:\AI+钢铁\repro_repo\work')
never = set()
queued = {}
for d in sorted(x for x in W.iterdir() if x.is_dir()):
    res = [p for p in d.rglob('result.json')]
    q = [p for p in d.rglob('queue/*.json')]
    if res or q:
        queued[d.name] = (len(q), len(res))
for n,(q,r) in queued.items():
    print('%-46s queue=%3d result.json=%3d' % (n,q,r))
lost = ['structural_dream_20260927_r14_graph','structural_dream_20260927_r14_scale','structural_dream_20260927_r15_topology_transfer',
        'structural_dream_20260927_r16_conditional','structural_dream_20260927_r17_roots','structural_dream_20260927_r18_local_leaves',
        'structural_dream_20260927_r19_oof_mix','structural_dream_20260927_r19b_oof_mix','structural_dream_20260927_r20_mechanisms',
        'structural_dream_20260927_r21_interaction_attention','structural_dream_20260927_r22_deployment_loss','structural_dream_20260927_r23_relations',
        'structural_dream_20260927_r24_relation_control','overnight_dream_20260927','massdream_rrsi_v2_20260926','local_history_20260927',
        'continuation_handoff_audit_20260927','agent_dream_20260927_v8']
print()
print('--- LOST rounds (queue/protocol + job results) ---')
for n in lost:
    d = W/n
    ok = d.exists()
    nres = len(list(d.rglob('result.json'))) if ok else -1
    nq = len(list(d.rglob('queue/*.json'))) if ok else -1
    print('%-46s exists=%-5s queue=%3d result.json=%3d' % (n, ok, nq, nres))
