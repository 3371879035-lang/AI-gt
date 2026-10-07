from pathlib import Path
p = Path(r'X:\work\repro\overnight.py')
t = p.read_text(encoding='utf-8')
old = 'MDV2 = {f: mdv2_dev(f) for f in FOLDS}'
new = '\n'.join([
 'try:',
 '    MDV2 = {f: mdv2_dev(f) for f in FOLDS}',
 'except Exception as _e:',
 '    say("dev mdv2 reference unavailable; dev screening uses expert-mean only")',
 '    MDV2 = {f: None for f in FOLDS}',
])
if old in t and 'try:' not in t.split(old)[0][-40:]:
    p.write_text(t.replace(old, new), encoding='utf-8')
    print('guard patched')
else:
    print('guard already present or pattern missing:', old in t)
