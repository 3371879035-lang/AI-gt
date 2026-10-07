from pathlib import Path
p = Path(r"Z:\driver\rsi_loop.py"); t = p.read_text(encoding="utf-8")
old = """            try:
                pred, meta = D.fit_predict(cfg, x, y, xe, seed=seed, feature_names=core.ALL_FEATURES)
                tag = "rsi_%d_%s" % (it, axis)
                full = np.asarray(pred[:,1],float)
                mix = 0.5*B.fullpred_mean() if hasattr(B,"fullpred_mean") else None
            except Exception as e:
                say("  full train failed: %s" % str(e)[:80]); full = None
            hit = " | improved frontier -> full trained" if full is not None else " | improved (full failed)\""""
new = """            try:
                pred, meta = D.fit_predict(cfg, x, y, xe, seed=seed, feature_names=core.ALL_FEATURES)
                full = np.asarray(pred[:,1],float)
                np.savez_compressed(OUT/("pred_%d.npz" % it), pred=pred, cfg=json.dumps(cfg))
            except Exception as e:
                say("  full train failed: %s" % str(e)[:80]); full = None
            hit = " | improved frontier -> full saved" if full is not None else " | improved (full failed)\""""
if old in t:
    p.write_text(t.replace(old, new), encoding="utf-8"); print("patched")
else:
    print("anchor missing")
import ast; ast.parse(p.read_text(encoding="utf-8")); print("syntax ok")