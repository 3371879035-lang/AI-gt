from pathlib import Path
p = Path(r'X:\work\repro\overnight.py')
lines = p.read_text(encoding='utf-8').splitlines()
i0 = next(i for i, l in enumerate(lines) if l.startswith('def digest(round_id, notes):'))
i1 = next(i for i, l in enumerate(lines) if l.startswith('    hist = [json.loads(l'))
digest_fn = [
 'BANNER = ("LOCAL-ONLY COMPARISON: all deltas are paired dev-fold MAE differences (seconds) versus the "',
 '          "local parent T2_dev_proxy on dev0/dev1/dev2. They are NOT comparable to any official score. "',
 '          "Official receipts are recorded separately and must never be subtracted from local numbers.")',
 'def digest(round_id, notes):',
 "    lines = ['# Overnight research digest (round %d)' % round_id, '', 'time: %s' % time.strftime('%F %T'), '',",
 "             '> ' + BANNER, '']",
]
lines[i0:i1] = digest_fn
j0 = next(i for i, l in enumerate(lines) if l.startswith("report = ['# Overnight research report'"))
j1 = next(i for i, l in enumerate(lines) if l.strip().startswith("'best candidate:"))
rep = [
 "report = ['# Overnight research report', '', '> ' + BANNER, '',",
 "          'finished: %s' % time.strftime('%F %T'), '',",
 "          '## official receipts (records only; NOT comparable to local numbers)',",
 "          '- T2_6seed 96.5116 | T1_4seed 96.5089 | ProductAugmented 96.5067 | R20_OOF5 96.5038 (user-reported, never subtracted)', '',",
]
lines[j0:j1] = rep
p.write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('repaired digest + report blocks')
