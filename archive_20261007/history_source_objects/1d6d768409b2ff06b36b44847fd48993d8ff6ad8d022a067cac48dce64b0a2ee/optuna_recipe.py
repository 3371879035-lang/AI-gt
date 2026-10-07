"""optuna_recipe: deep Bayesian HPO over the training recipe (optuna TPE, sqlite storage, resumable).
Objective: mean fold MAE over dev0/1/2 with one seed per trial. Workers share the DB.
Usage: python optuna_recipe.py <worker_id> [hours]"""
import os, sys, json, importlib.util, time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
import optuna
Z = Path("Z:/"); CODE = Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA = Z/"repro_repo"/"work/v20y_final_20260926"/"data"
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load("disto", r"Z:\driver\distribution_x.py"); core = load("dioo", CODE/"data_io.py")
BASE = json.loads((CODE/"recipe.json").read_text(encoding="utf-8"))
tr = core.read_train(DATA); te = core.read_test(DATA)
x = tr[core.ALL_FEATURES].to_numpy(float); y = tr[["tap_iron","tap_time_len"]].to_numpy(float)
FOLDS = {}
for f, src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    FOLDS[f] = np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
FL = ("dev0","dev1","dev2")
def objective(trial):
    cfg = dict(BASE)
    cfg["width"] = trial.suggest_categorical("width", [12, 16, 20, 24, 32])
    cfg["depth"] = trial.suggest_int("depth", 1, 3)
    cfg["learning_rate"] = trial.suggest_float("lr", 3e-4, 3e-3, log=True)
    cfg["weight_decay"] = trial.suggest_float("wd", 5e-4, 2e-2, log=True)
    cfg["aux_weight"] = trial.suggest_float("aux", 0.02, 0.5)
    cfg["batch_size"] = trial.suggest_categorical("batch", [128, 256, 512])
    cfg["epochs"] = trial.suggest_categorical("epochs", [300, 400, 500, 700])
    cfg["patience"] = trial.suggest_categorical("patience", [20, 30, 40, 60, 90])
    cfg["min_epochs"] = min(trial.suggest_categorical("min_epochs", [60, 80, 100, 150]), cfg["epochs"] - 50)
    cfg["inner_fraction"] = trial.suggest_float("inner", 0.25, 0.35)
    q = trial.suggest_categorical("quantiles", ["10_50_90", "05_50_95", "25_50_75", "15_50_85"])
    cfg["quantiles"] = {"10_50_90": [0.1,0.5,0.9], "05_50_95": [0.05,0.5,0.95], "25_50_75": [0.25,0.5,0.75], "15_50_85": [0.15,0.5,0.85]}[q]
    seed = 500000 + trial.number + 1000*int(sys.argv[1])
    maes = []
    for f in FL:
        va = FOLDS[f]; mask = np.ones(len(x), bool); mask[va] = False
        pred, meta = D.fit_predict(cfg, x[mask], y[mask], x[va], seed=seed, feature_names=core.ALL_FEATURES)
        maes.append(float(np.abs(y[va,1]-np.asarray(pred[:,1],float)).mean()))
    return float(np.mean(maes))
if __name__ == "__main__":
    wid = int(sys.argv[1]); hours = float(sys.argv[2]) if len(sys.argv) > 2 else 9.0
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", study_name="recipe_deep",
        storage="sqlite:///Z:/research/optuna_recipe.db", load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=777 + wid, n_startup_trials=12, multivariate=True))
    t0 = time.time()
    while time.time() - t0 < hours*3600:
        try:
            study.optimize(objective, n_trials=1)
        except Exception as e:
            with (Z/'logs'/('optuna_w%d.txt' % wid)).open('a', encoding='utf-8') as fh:
                fh.write('retry after error: %s\n' % str(e)[:120])
            time.sleep(15)
            continue
        best = study.best_trial
        with (Z/"logs"/("optuna_w%d.txt" % wid)).open("a", encoding="utf-8") as fh:
            fh.write("trial %d value %.5f best %.5f params %s\n" % (best.number, best.value, best.value, json.dumps(best.params)))