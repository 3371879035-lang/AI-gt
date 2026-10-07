import os, glob, json
from pathlib import Path
w = Path(r'C:\Users\huani\.codex\worktrees\duration-ordinal\AI+钢铁')
print('restored worktree:', w.exists(), 'children:', len(os.listdir(w)))
print('  has .git:', os.path.exists(w/'.git'), ' has work:', (w/'work').is_dir())
work = w/'work'
rounds = sorted(d.name for d in work.iterdir() if d.is_dir())
print('rounds in restored work:', len(rounds))
print('  first:', rounds[:5]); print('  last :', rounds[-5:])
for k in ['v20y_final_20260926','overnight_dream_20260927','massdream_rrsi_v2_20260926','structural_dream_20260927_r20_mechanisms','agent_dream_20260927_v8','smooth_dream_20260927','feedback_dream_20260927','local_history_20260927','continuation_handoff_audit_20260927']:
    p = work/k
    n = sum(1 for _ in p.rglob('*')) if p.exists() else -1
    print('  %-46s exists=%s files=%d' % (k, p.exists(), n))
nruns = 0; nres = 0
for root,dirs,files in os.walk(work):
    if os.path.basename(root)=='runs': nruns += 1
    nres += sum(1 for f in files if f=='result.json')
print('restored: dirs named runs =', nruns, ' result.json =', nres)
hold = Path(r'C:\Users\huani\.codex\worktrees\duration-ordinal\_repro_hold')
print('_repro_hold children:', [d.name for d in hold.iterdir()])
