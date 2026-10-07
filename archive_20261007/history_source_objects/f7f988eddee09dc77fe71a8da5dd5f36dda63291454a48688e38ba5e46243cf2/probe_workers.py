from pathlib import Path
import re
W=Path(r'C:\Users\huani\.codex\worktrees\duration-ordinal\AI+钢铁\work')
rounds=[d.name for d in sorted(W.iterdir()) if d.is_dir() and (d/'runs').is_dir()]
for n in rounds:
    d=W/n
    out=[]
    for f in sorted(d.glob('*.py')):
        t=f.read_text(encoding='utf-8',errors='replace')
        if re.search(r'def worker\b', t):
            m=re.search(r'^\s*(?:RUN|RUNS|ROOT)\w*\s*=\s*(.+)$', t, re.M)
            cli = 'cli' if re.search(r'worker', t) and re.search(r"argv|add_parser|argparse", t) else '?'
            out.append((f.name, (m.group(1).strip() if m else 'RUN=?'), cli))
    print('%-46s %s' % (n, out))
