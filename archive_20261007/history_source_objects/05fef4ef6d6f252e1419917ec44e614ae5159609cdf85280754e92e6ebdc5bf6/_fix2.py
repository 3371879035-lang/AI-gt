from pathlib import Path
# iron: replace the fragile baseline block with a single robust HGB path
p = Path(r"Z:\driver\iron_line.py"); t = p.read_text(encoding="utf-8")
a = t.index("def baseline_fit"); b = t.index("def rbf(")
t = t[:a] + '''def baseline_fit(Xtr, ytr, Xva):
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=7)
    m.fit(Xtr, np.log(ytr))
    return np.exp(m.predict(Xva)), "hgb"
''' + t[b:]
t = t.replace('            res = np.log(y[tr])-np.log(base_va if False else np.exp(np.log(y[tr])*0+np.log(y[tr])))\n', '')
p.write_text(t, encoding="utf-8"); print("iron patched")
# time controller: tuple(rng.choice(PAIRS)) returns arrays -> sample by index instead
p = Path(r"Z:\driver\overnight_rs.py"); t = p.read_text(encoding="utf-8")
bad = "p = tuple(rng.choice(PAIRS))"
assert bad in t
t = t.replace(bad, "p = PAIRS[rng.randint(len(PAIRS))]")
p.write_text(t, encoding="utf-8"); print("time controller patched")
