from pathlib import Path
p = Path(r"Z:\driver\pc_attention.py"); t = p.read_text(encoding="utf-8")
# 1) use the stitched full-length parent (parent_t) instead of per-fold arrays, and mask uncovered rows
t = t.replace("y = Y[:, 1]\n", "y = Y[:, 1]\nCOVER = np.isfinite(parent_t)\n")
t = t.replace("        tr = np.asarray(folds[f]['train']); va = np.asarray(folds[f]['valid'])\n",
              "        tr = np.asarray(folds[f]['train']); va = np.asarray(folds[f]['valid'])\n"
              "        tr = tr[COVER[tr]]; va = va[COVER[va]]\n")
t = t.replace("        yt = torch.tensor(y[tr]/ym, dtype=torch.float32); t0t = torch.tensor(PAR[f][tr]/ym, dtype=torch.float32)\n",
              "        yt = torch.tensor(y[tr]/ym, dtype=torch.float32); t0t = torch.tensor(parent_t[tr]/ym, dtype=torch.float32)\n")
t = t.replace("        t0v = torch.tensor(PAR[f][va], dtype=torch.float32)\n", "        t0v = torch.tensor(parent_t[va], dtype=torch.float32)\n")
t = t.replace("        d = np.abs(y[va]-pred) - np.abs(y[va]-PAR[f])\n", "        d = np.abs(y[va]-pred) - np.abs(y[va]-parent_t[va])\n")
# 2) parameterise width / K / lam / seed from argv for parallel runs
t = t.replace("if __name__ == '__main__':\n    say('PC+ATTENTION: state refined by attention-weighted group errors, trained on final time loss')\n    for K, lam in ((3, 0.1), (6, 0.1), (3, 0.5)):\n        ds = folds_run(K, lam)\n        say('K=%d lam=%.1f  per-fold %s  pooled %+.5f s  helps %d/3' % (K, lam, ['%+.4f' % x for x in ds], float(np.mean(ds)), sum(1 for x in ds if x < 0)))\n    say('PC+ATTENTION done')",
              "if __name__ == '__main__':\n    K = int(sys.argv[1]) if len(sys.argv) > 1 else 3\n    lam = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1\n    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 262500\n    H = int(sys.argv[4]) if len(sys.argv) > 4 else 24\n    say('PC+ATTENTION start K=%d lam=%.2f seed=%d H=%d' % (K, lam, seed, H))\n    ds = folds_run(K, lam, seed=seed)\n    say('K=%d lam=%.2f seed=%d H=%d  per-fold %s  pooled %+.5f s  helps %d/3' % (K, lam, seed, H, ['%+.4f' % x for x in ds], float(np.mean(ds)), sum(1 for x in ds if x < 0)))\n    say('PC+ATTENTION done')")
# 3) H must be module-level (used inside the class) -> bind from argv before class definition
t = t.replace("H = 24\n", "H = int(sys.argv[4]) if len(sys.argv) > 4 else 24\n")
t = t.replace("def folds_run(K, lam_rec, epochs=250, seed=262500):", "def folds_run(K, lam_rec, epochs=250, seed=262500):")
p.write_text(t, encoding="utf-8")
import py_compile; py_compile.compile(str(p), doraise=True)
print("patched: parent_t + covered mask + argv params")
