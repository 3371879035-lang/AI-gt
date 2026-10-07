"""Prepare an independent post-completion audit without executing it."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
s=(ROOT.parent/'history_mechanism'/'audit_rfr.py').read_text(encoding='utf-8')
def rep(a,b):
    global s
    if a not in s:raise ValueError(a)
    s=s.replace(a,b)
rep("selected=[f'inner_RFR_absolute_dev{i}'","selected=[f'inner_RFR_crossfit_dev{i}'")
rep('artifacts=18','artifacts=12')
rep('other15 artifacts','other9 artifacts')
rep("seed=s['seed'])","seed=s['seed'],fit_ids=d['fit_ids'])")
rep('len(out)!=18','len(out)!=12')
rep('artifact_count=18','artifact_count=12')
(ROOT/'audit_crossfit.py').write_text(s,encoding='utf-8')
print('Prepared only: audit_crossfit.py; no audit/training started')
if __name__=='__main__':pass
