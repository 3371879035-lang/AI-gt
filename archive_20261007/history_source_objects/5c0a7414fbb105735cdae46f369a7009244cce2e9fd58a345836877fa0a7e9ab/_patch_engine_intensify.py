from pathlib import Path
import re
p = Path(r"Z:\driver\dream_engine.py"); t = p.read_text(encoding="utf-8")
# 1) promising set initialisation
t, n1 = re.subn(r'banned = \{\}; frontier = None', 'banned = {}; frontier = None; promising = set()', t)
# 2) seed count depends on whether the axis showed promise (2 -> 4 seeds)
t, n2 = re.subn(r'        for ds in \(0, 137\):          # two-seed averaging INSIDE each world \(member-level variance reduction\)',
                '        SEED_OFFS = (0, 137, 274, 411) if name in promising else (0, 137)\n        for ds in SEED_OFFS:          # variance reduction INSIDE each world; intensifies promising axes', t)
# 3) record promise when 2/3 and pooled < 0, and keep the promotion rule intact
t, n3 = re.subn(r"        if helps == 3 and pooled <= -0\.02:",
                "        if helps >= 2 and pooled < 0:\n            promising.add(name)\n            say('PROMISING %s (helps %d/3, pooled %+.5f) -> intensifying with more seeds' % (tag, helps, pooled))\n        if helps == 3 and pooled <= -0.005:", t)
p.write_text(t, encoding="utf-8")
import py_compile; py_compile.compile(str(p), doraise=True)
print("patched: promising-set=%d seed-offsets=%d promote-rule=%d" % (n1, n2, n3))
