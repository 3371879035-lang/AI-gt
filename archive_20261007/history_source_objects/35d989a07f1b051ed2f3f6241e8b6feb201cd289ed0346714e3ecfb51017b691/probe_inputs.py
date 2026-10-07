import json
from pathlib import Path
W=Path(r'C:\Users\huani\.codex\worktrees\duration-ordinal\AI+钢铁\work')
for rd in sorted(W.iterdir()):
    if not rd.is_dir(): continue
    for fold in sorted((rd/'runs').glob('*')):
        pp=fold/'PROTOCOL.json'
        if not pp.exists() or not (fold/'queue').is_dir(): continue
        p=json.loads(pp.read_text(encoding='utf-8'))
        ins=list((p.get('inputs') or {}).keys())
        cb=[k for k in ins if k.endswith('CURRENT_BEST.json')]
        print('%-46s %-14s n_inputs=%2d current_best=%s' % (rd.name, fold.name, len(ins), bool(cb)))
