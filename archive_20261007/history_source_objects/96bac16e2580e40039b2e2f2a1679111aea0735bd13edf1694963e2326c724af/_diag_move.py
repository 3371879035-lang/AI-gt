import numpy as np, csv, io, zipfile
def load_csv(p):
    if p.lower().endswith(".zip"):
        with zipfile.ZipFile(p) as z: raw=z.read("result.csv").decode("utf-8-sig")
    else:
        raw=open(p,encoding="utf-8-sig").read()
    r=list(csv.reader(io.StringIO(raw)))[1:]
    return [x[0] for x in r], np.array([float(x[1]) for x in r]), np.array([float(x[2]) for x in r])
t2=load_csv(r"D:\AI+钢铁\T2_repro_kit\result.csv")
w07=load_csv(r"D:\AI+钢铁1\RESTORE\求放过_bf_tap_predict_round2.zip")
e235=load_csv(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\求放过_bf_tap_predict_round2.zip")
e217=load_csv(r"D:\AI+钢铁2\research\20261002_until22\user_requested_more_candidates\packages\E217_CorrectedPooledControl\求放过_bf_tap_predict_round2.zip")
unc=load_csv(r"Z:\DELIVER_22\unc_greedy\求放过_unc_s125_k175_bf_tap_predict_round2.zip")
print("ids all match T2:", all(t2[0]==d[0] for d in (w07,e235,e217,unc)))
for name,d,off in (("W07b  (+0.0014 off)",w07,0.0014),("E235  (+0.0020 off)",e235,0.0020),("E217  (-0.0052 off)",e217,-0.0052),("unc   (-0.0194 off)",unc,-0.0194)):
    di=d[1]-t2[1]; dt=d[2]-t2[2]
    print("%-22s |iron d mean%+0.5f abs%0.4f | time d mean%+0.5f abs%0.4f rms%0.4f max%0.2f" % (
        name, di.mean(), np.abs(di).mean(), dt.mean(), np.abs(dt).mean(), float(np.sqrt((dt**2).mean())), np.abs(dt).max()))
print()
print("corr(E235 time err, W07b time err) on dev? (not available) - skip")
