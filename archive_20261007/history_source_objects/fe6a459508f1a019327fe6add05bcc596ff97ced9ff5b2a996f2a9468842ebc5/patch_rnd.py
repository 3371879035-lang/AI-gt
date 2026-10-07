from pathlib import Path
p = Path(r"Z:\driver\train_rnd.py"); t = p.read_text(encoding="utf-8")
anchor = 'def sample(index):'
trust = '''def sample_trust(index):
    rng = np.random.default_rng(12000 + index)
    cfg = dict(BASE)
    cfg["width"] = int(rng.choice([16,20,24]))
    cfg["depth"] = 2
    cfg["learning_rate"] = float(np.exp(rng.uniform(np.log(6e-4), np.log(1.2e-3))))
    cfg["weight_decay"] = float(np.exp(rng.uniform(np.log(1e-3), np.log(6e-3))))
    cfg["aux_weight"] = float(rng.choice([0.1,0.15,0.2,0.25,0.3]))
    cfg["batch_size"] = int(rng.choice([128,256]))
    cfg["epochs"] = int(rng.choice([300,400,500]))
    cfg["patience"] = int(rng.choice([30,40,60]))
    cfg["min_epochs"] = int(rng.choice([80,100,120]))
    cfg["inner_fraction"] = float(rng.choice([0.28,0.3,0.32]))
    cfg["min_epochs"] = min(cfg["min_epochs"], cfg["epochs"]-50)
    return cfg
'''
if "sample_trust" not in t:
    t = t.replace(anchor, trust + anchor)
    t = t.replace('    cfg = sample(idx)', '    cfg = sample_trust(idx) if group.startswith("t") else sample(idx)')
    p.write_text(t, encoding="utf-8"); print("patched trust sampler")
else:
    print("already patched")
import ast; ast.parse(p.read_text(encoding="utf-8")); print("syntax ok")