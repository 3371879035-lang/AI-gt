from pathlib import Path
p = Path(r"Z:\driver\dream_engine.py"); t = p.read_text(encoding="utf-8")
old = " 'narrow':       ({'width': 10, 'depth': 3}, Dstd),\n}"
new = (" 'narrow':       ({'width': 10, 'depth': 3}, Dstd),\n"
       " 'huber_both':   ({'mode': 'huber', 'target_scope': 'both'}, Dext),\n"
       " 'huber_attn':   ({'mode': 'huber', 'interaction_kind': 'pair_attention'}, Dext),\n"
       " 'pin55':        ({'mode': 'aux_pinball', 'quantiles': [0.4,0.5,0.6], 'aux_weight': 0.2}, Dext),\n"
       " 'pin28_bi':     ({'mode': 'aux_pinball', 'quantiles': [0.2,0.5,0.8], 'aux_weight': 0.2, 'interaction_kind': 'bivariate'}, Dext),\n"
       " 'deep':         ({'depth': 4}, Dstd),\n"
       " 'slow':         ({'learning_rate': 0.0005, 'epochs': 500}, Dstd),\n"
       " 'aux_low':      ({'aux_weight': 0.05}, Dstd),\n"
       "}")
assert old in t
t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8")
import py_compile; py_compile.compile(str(p), doraise=True); print("axes extended (+7 new worlds)")
