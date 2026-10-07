from pathlib import Path
p = Path(r'X:\work\repro\overnight.py'); t = p.read_text(encoding='utf-8')
t = t.replace("if best is not None and pass_id >= 6: break  # search saturated: freeze and report",
              "if best is not None and pass_id >= 400: break  # long night run: keep exploring")
t = t.replace("CONFIGS = ['base','w12','w20','w24','w32','d3','d4','p2','p4','quant','prod']",
              "CONFIGS = ['base','w12','w20','w24','w28','w32','d3','d4','d5','p1','p2','p3','p4','p6','quant','prod','lr5','lr2','wd1']")
t = t.replace("SEEDS = [260931, 260932]", "SEEDS = [260931, 260932, 260935, 260936, 260937, 260938]")
t = t.replace("EXTRA_SEEDS = [260935, 260936]", "EXTRA_SEEDS = [260939, 260940]")
t = t.replace("    digest(pass_id, notes)\n", "    digest(pass_id, notes)\n    time.sleep(5)\n")
p.write_text(t, encoding='utf-8')
print('grammar extended; long-run threshold set')
