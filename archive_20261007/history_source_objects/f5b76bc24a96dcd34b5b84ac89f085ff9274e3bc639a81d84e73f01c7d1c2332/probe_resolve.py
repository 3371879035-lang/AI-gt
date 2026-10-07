from pathlib import Path
import re
W=Path(r'C:\Users\huani\.codex\worktrees\duration-ordinal\AI+钢铁\work')
hits=[]
for f in sorted(W.glob('structural_dream_20260927*/research.py'))+sorted(W.glob('agent_dream_20260927_v4/*.py')):
    t=f.read_text(encoding='utf-8',errors='replace')
    for m in re.finditer(r'^.*resolve\(\).*$', t, re.M):
        hits.append((f.parent.name, m.group(0).strip()))
for h in hits: print(h)
