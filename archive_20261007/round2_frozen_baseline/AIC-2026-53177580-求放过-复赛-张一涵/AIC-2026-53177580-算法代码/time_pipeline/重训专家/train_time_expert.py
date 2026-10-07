# -*- coding: utf-8 -*-
"""从零重训单个时间专家（相对路径、离线、CPU）。

家族与配置来源：
  - cfgpool/<variant>：历史 train_cfg.py 的 CFG 表（c1..c14, d1..d6, e1..e6, o1），模型 distribution_x.py
  - xpool/<variant>  ：历史 train_x.py 的 VAR 表（x1..x8，inner_fraction=0.3），模型 distribution_x.py
  - poolT            ：历史 train_seed_pool.py（基础 recipe，tag=d16），模型 distribution.py

用法：
  python train_time_expert.py --family cfgpool --variant c10 --seed 340001 --out <输出.npy>
  python train_time_expert.py --family poolT --seed 500001 --out <输出.npy>
输出：322 行测试集时间预测（float64），与 AIC-2026-53177580-模型文件与运行环境/time/experts_full_time.npz 的对应行可直接比对。
"""
import argparse, hashlib, importlib.util, json, os, sys
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent

CFGPOOL = {
 "c1":{"batch_size":128,"learning_rate":0.002}, "c2":{"weight_decay":0.003,"aux_weight":0.1},
 "c3":{"epochs":300,"aux_weight":0.3}, "c4":{"epochs":500}, "c5":{"width":20},
 "c6":{"width":12,"weight_decay":0.001}, "c7":{"inner_fraction":0.1}, "c8":{"inner_fraction":0.3},
 "c9":{"eval_every":2,"patience":20}, "c10":{"min_epochs":150},
 "c11":{"patience":1000,"min_epochs":300}, "c12":{"mode":"auxiliary_quantiles","aux_weight":0.2},
 "c13":{"inner_fraction":0.35}, "c14":{"inner_fraction":0.25},
 "o1":{"width":24,"depth":3,"learning_rate":0.00030386462911361357,"weight_decay":0.018579542874669303,
       "aux_weight":0.15167817169817954,"batch_size":256,"epochs":300,"patience":60,"min_epochs":60,
       "inner_fraction":0.25597460602734246,"quantiles":[0.05,0.5,0.95]},
 "d1":{"weight_decay":0.01}, "d2":{"width":24}, "d3":{"depth":3}, "d4":{"aux_weight":0.35},
 "d5":{"learning_rate":0.0006}, "d6":{"epochs":500,"patience":60},
 "e1":{"inner_fraction":0.3,"width":20}, "e2":{"inner_fraction":0.3,"aux_weight":0.3},
 "e3":{"inner_fraction":0.3,"epochs":500}, "e4":{"inner_fraction":0.3,"patience":60},
 "e5":{"inner_fraction":0.3,"weight_decay":0.01}, "e6":{"inner_fraction":0.3,"batch_size":512},
}
XPOOL = {"x1":{"mixup_alpha":0.2},"x2":{"mixup_alpha":0.4},"x3":{"input_noise":0.01},"x4":{"input_noise":0.03},
         "x5":{"ema_decay":0.995},"x6":{"quantiles":[0.05,0.5,0.95]},"x7":{"quantiles":[0.25,0.5,0.75]},
         "x8":{"mixup_alpha":0.2,"ema_decay":0.99}}

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    return mod

def expert_recipe(family, variant):
    """Single recipe resolver shared by training and manifest verification."""
    cfg = dict(json.loads((HERE / "recipe.json").read_text(encoding="utf-8")))
    if family == "poolT":
        if variant is not None:
            raise ValueError("poolT has no variant")
        cfg["inner_fraction"] = 0.3
    else:
        table = CFGPOOL if family == "cfgpool" else XPOOL if family == "xpool" else None
        if table is None or variant not in table:
            raise ValueError("Invalid expert family/variant")
        if family == "xpool":
            cfg["inner_fraction"] = 0.3
        cfg.update(table[variant])
    return cfg

def data_hashes(data_dir):
    return {name: hashlib.sha256((Path(data_dir) / name).read_bytes()).hexdigest()
            for name in ("train_samples.csv", "train_features.csv", "test_samples.csv", "test_features.csv")}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=HERE.parents[2].parent / "官方数据",
                    help="官方数据目录（含 train_samples.csv 等四表）")
    ap.add_argument("--family", choices=["cfgpool", "xpool", "poolT"], required=True)
    ap.add_argument("--variant", default=None, help="cfgpool: c1..c14/d1..d6/e1..e6/o1；xpool: x1..x8；poolT 不需要")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True, help="输出 .npy 路径（322 行时间预测）")
    ap.add_argument("--model-out", type=Path, default=None,
                    help="可选：同时保存最终专家参数，支持独立加载推理")
    a = ap.parse_args()

    cfg = expert_recipe(a.family, a.variant)
    # 三个家族共用分布神经模型 distribution_x.py（poolT 亦如此，见历史脚本 repro_fresh_40.py）
    D = load("distx", HERE / "distribution_x.py")

    core = load("core", HERE / "data_io.py")
    tr = core.read_train(a.data_dir); te = core.read_test(a.data_dir)
    x = tr[core.ALL_FEATURES].to_numpy(float); y = tr[["tap_iron", "tap_time_len"]].to_numpy(float)
    xe = te[core.ALL_FEATURES].to_numpy(float)
    options = {} if a.model_out is None else {
        "model_out": a.model_out,
        "training_artifact": {"family": a.family, "variant": a.variant, "seed": a.seed,
                              "official_csv_sha256": data_hashes(a.data_dir),
                              "test_labels_used": False,
                              "source_files_sha256": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                                  for name in ("distribution_x.py", "data_io.py", "train_time_expert.py", "recipe.json")}},
    }
    pred, meta = D.fit_predict(cfg, x, y, xe, seed=a.seed, feature_names=core.ALL_FEATURES, **options)
    t = np.asarray(pred[:, 1], float)
    if a.model_out is not None:
        # Loading from disk here verifies that saved EMA/preprocessing and the
        # auxiliary median selection exactly preserve the historical output.
        active = D.predict_checkpoint(a.model_out, xe, feature_names=core.ALL_FEATURES)
        cols = meta["active_target_indices"]
        restored = np.asarray(active[:, cols.index(1)], float)
        if not np.array_equal(t, restored):
            raise SystemExit("Saved-model cold-load prediction differs from trained expert")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(a.out, t)
    row = {"family": a.family, "variant": a.variant, "seed": a.seed,
                      "selected_epochs": int(meta["selected_epochs"]), "rows": int(len(t)),
                      "time_mean": round(float(t.mean()), 6), "out": str(a.out)}
    if a.model_out is not None:
        row.update(model_out=str(a.model_out), model_sha256=meta["model_sha256"],
                   loaded_prediction_identical=True)
    print(json.dumps(row))

if __name__ == "__main__":
    main()
