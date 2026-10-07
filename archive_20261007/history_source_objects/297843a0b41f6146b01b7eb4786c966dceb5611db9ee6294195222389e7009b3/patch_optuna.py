from pathlib import Path
p = Path(r"Z:\driver\optuna_recipe.py"); t = p.read_text(encoding="utf-8")
old = "    while time.time() - t0 < hours*3600:\n        study.optimize(objective, n_trials=1)"
new = ("    while time.time() - t0 < hours*3600:\n"
       "        try:\n"
       "            study.optimize(objective, n_trials=1)\n"
       "        except Exception as e:\n"
       "            with (Z/'logs'/('optuna_w%d.txt' % wid)).open('a', encoding='utf-8') as fh:\n"
       "                fh.write('retry after error: %s\\n' % str(e)[:120])\n"
       "            time.sleep(15)\n"
       "            continue")
if old in t:
    p.write_text(t.replace(old, new), encoding="utf-8"); print("patched retry")
else:
    print("anchor missing")
import ast; ast.parse(p.read_text(encoding="utf-8")); print("syntax ok")