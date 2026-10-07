from pathlib import Path
p = Path(r"Z:\driver\dream_engine.py"); t = p.read_text(encoding="utf-8")
anchor = " 'aux_low':      ({'aux_weight': 0.05}, Dstd),\n}"
add = (" 'aux_low':      ({'aux_weight': 0.05}, Dstd),\n"
       " 'ep150':        ({'epochs': 150}, Dstd),\n"
       " 'ep600':        ({'epochs': 600}, Dstd),\n"
       " 'bs64':         ({'batch_size': 64}, Dstd),\n"
       " 'bs512':        ({'batch_size': 512}, Dstd),\n"
       " 'wd01':         ({'weight_decay': 0.01}, Dstd),\n"
       " 'wd0001':       ({'weight_decay': 0.0001}, Dstd),\n"
       " 'lr2':          ({'learning_rate': 0.002}, Dstd),\n"
       " 'w32':          ({'width': 32}, Dstd),\n"
       " 'w20':          ({'width': 20}, Dstd),\n"
       " 'prod':         ({'interaction_kind': 'product'}, Dstd),\n"
       " 'wf10':         ({'inner_fraction': 0.3}, Dstd),\n"
       " 'pat20':        ({'patience': 20, 'min_epochs': 60}, Dstd),\n"
       " 'huber_w32':    ({'mode': 'huber', 'width': 32}, Dext),\n"
       "}")
assert anchor in t
t = t.replace(anchor, add, 1)
p.write_text(t, encoding="utf-8")
import py_compile; py_compile.compile(str(p), doraise=True)
import re
m = re.search(r"AXES = \{(.*?)\n\}", t, re.S)
print("axes now:", len(re.findall(r"'[a-z0-9_]+':\s*\(", m.group(1))))
