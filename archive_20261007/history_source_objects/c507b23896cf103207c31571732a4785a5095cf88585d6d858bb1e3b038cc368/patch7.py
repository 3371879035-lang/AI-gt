from pathlib import Path
p = Path(r'X:\work\repro\overnight.py'); t = p.read_text(encoding='utf-8')
banner = ("LOCAL-ONLY COMPARISON: all deltas below are paired dev-fold MAE differences (seconds) versus the\n"
          "local parent T2_dev_proxy on dev0/dev1/dev2. They are NOT comparable to any official score.\n"
          "Official receipts are recorded separately and must never be subtracted from local numbers.\n")
old_digest = "def digest(round_id, notes):\n    lines = ['# Overnight research digest (round %d)' % round_id, '', 'time: %s' % time.strftime('%F %T'), '']"
new_digest = ("def digest(round_id, notes):\n"
              "    lines = ['# Overnight research digest (round %d)' % round_id, '', 'time: %s' % time.strftime('%F %T'), '',\n"
              "             '> " + banner.replace('\n', '\n> ').rstrip() + "', '']")
assert old_digest in t, 'digest pattern missing'
t = t.replace(old_digest, new_digest)
old_rep = "report = ['# Overnight research report', '', 'finished: %s' % time.strftime('%F %T'), '',"
new_rep = ("report = ['# Overnight research report', '', '> " + banner.replace('\n', '\n> ').rstrip() + "', '',\n"
           "          'finished: %s' % time.strftime('%F %T'), '',\n"
           "          '## official receipts (records only; NOT comparable to local numbers)',\n"
           "          '- T2_6seed_ProductTime 96.5116 | T1_4seed 96.5089 | ProductAugmented 96.5067 | R20_IronOOF5+ProductTime 96.5038',\n"
           "          '- these are user-reported official results; no local number above has been subtracted from them', '',")
assert old_rep in t, 'report pattern missing'
t = t.replace(old_rep, new_rep)
p.write_text(t, encoding='utf-8')
print('local-only banner + receipts section patched')
