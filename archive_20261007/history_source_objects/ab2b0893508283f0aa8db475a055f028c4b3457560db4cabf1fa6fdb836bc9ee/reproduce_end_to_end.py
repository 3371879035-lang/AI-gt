# -*- coding: utf-8 -*-
"""官方四表 -> 最终结果：端到端复现入口。

weights（默认）：直接加载 Iron、E235 与全部 181 个时长专家的训练参数，重新推理。
frozen：使用 Iron/E235 参数与专家冻结预测缓存，快速重放历史结果。
retrain：从官方训练数据重训 181 个时长专家，同时导出各专家参数。
full：重训 Iron、181 专家，并由随包的自有训练初始化权重进行 E235 暖专家 refit。
所有模式都检查最终 CSV 是否与历史提交逐字节一致。
"""
import argparse, csv, hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent          # .../代码工程
ROOT = HERE.parent                              # 作品根目录
MODELS = ROOT / "AIC-2026-53177580-模型文件与运行环境"
TIME = MODELS / "time"
INPUTS = MODELS / "inputs"
E235 = HERE / "e235_warm_expert"
EXPECT = "bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28"
LEVEL = 126.24783052173914     # 提交家族的水平锚定常量（= 参考时间列均值；见 README 第五节）

def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise SystemExit("命令失败: %s\n%s" % (" ".join(map(str, cmd)), (r.stderr or r.stdout)[-800:]))
    return r.stdout

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True, help="官方数据目录（含 test_features.csv 等四表）")
    ap.add_argument("--mode", choices=["weights", "frozen", "retrain", "full"], default="weights",
                    help="weights=直接加载全部模型参数；frozen=预测缓存重放；retrain=重训181专家；full=Iron/181重训+E235暖refit")
    ap.add_argument("--work", type=Path, default=ROOT / "_e2e_work")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.mode == "weights" and a.work.exists() and any(a.work.iterdir()):
        raise FileExistsError("参数推理验收须使用全新或空工作目录，不能复用旧输出: " + str(a.work))
    a.work.mkdir(parents=True, exist_ok=True)

    # ---- 1) E235 链路（铁次父代 + E235 时长列）----
    e235_out = a.work / "e235"
    e235_kit = E235
    if a.mode == "full":
        # 完整训练链：复制训练子包与自有初始化权重到工作目录，再执行 E235 暖专家 refit
        train_copy = a.work / "e235_train"
        if not train_copy.exists():
            import shutil; shutil.copytree(HERE / "e235_warm_expert_train", train_copy)
            shutil.copytree(HERE / "e235_warm_expert", a.work / "e235_warm_expert",
                            ignore=shutil.ignore_patterns("e235_model.joblib"))
        trained_kit = train_copy / "research" / "user_requested_E235" / "MODEL_REPRODUCTION"
        if not (trained_kit / "e235_model.joblib").exists():
            run([sys.executable, "-X", "utf8", "-B",
                 str(train_copy / "research" / "export_requested_e235.py"), "train",
                 "--data-dir", str(a.data_dir)])
        e235_kit = trained_kit
    if not (e235_out / "result.csv").exists():
        run([sys.executable, "-X", "utf8", "-B", str(e235_kit / "run_requested_e235.py"),
             "--kit", str(e235_kit), "--data", str(a.data_dir), "--out", str(e235_out)])
    rows = list(csv.reader((e235_out / "result.csv").open(encoding="utf-8-sig")))[1:]
    ids = [r[0] for r in rows]
    iron = np.array([float(r[1]) for r in rows])
    e235_t = np.array([float(r[2]) for r in rows])
    # 参数推理不读取任何参考预测缓存；其他模式的参考件只用于结果验收。
    iron_ref = e235_ref = None
    if a.mode != "weights":
        iron_ref = np.array([float(x) for x in (INPUTS / "e235_iron.txt").read_text(encoding="utf-8").split()])
        e235_ref = np.array([float(r[2]) for r in list(csv.reader((TIME / "e235_time_package_result.csv").open(encoding="utf-8-sig")))[1:]])
    if a.mode == "full":
        # 铁模型从官方训练数据冷训练 + 冷推理（替代父代铁列）
        cold = a.work / "cold_model"; cold_out = a.work / "cold_iron"
        if not (cold_out / "result.csv").exists():
            run([sys.executable, str(HERE / "iron_pipeline" / "run.py"), "train",
                 "--data-dir", str(a.data_dir), "--model-dir", str(cold)])
            run([sys.executable, str(HERE / "iron_pipeline" / "run.py"), "predict",
                 "--data-dir", str(a.data_dir), "--model-dir", str(cold), "--out-dir", str(cold_out)])
        cold_rows = list(csv.reader((cold_out / "result.csv").open(encoding="utf-8-sig")))[1:]
        iron = np.array([float(r[1]) for r in cold_rows])
        print("[0] 铁冷训练     铁列 vs 父代铁列 max|Δ|=%.3g" % np.abs(iron - iron_ref).max())
    if a.mode == "weights":
        parameter_iron_out = a.work / "parameter_iron"
        if not (parameter_iron_out / "result.csv").exists():
            run([sys.executable, str(HERE / "iron_pipeline" / "run.py"), "predict",
                 "--data-dir", str(a.data_dir), "--model-dir", str(MODELS / "iron"),
                 "--out-dir", str(parameter_iron_out)])
        iron_rows = list(csv.reader((parameter_iron_out / "result.csv").open(encoding="utf-8-sig")))[1:]
        if [r[0] for r in iron_rows] != ids:
            raise ValueError("Iron 与 E235 的 sample_id 顺序不同")
        independent_iron = np.array([float(r[1]) for r in iron_rows])
        independent_iron_delta = float(np.abs(independent_iron - iron).max())
        if independent_iron_delta > 1e-8:
            raise ValueError("独立 Iron 参数与部署父模型差异超过容差: " + str(independent_iron_delta))
        # Exact deployment uses the Iron column produced by the original E235
        # parent parameter object (t2/models/v20y.joblib). The independent Iron
        # object is an audit cross-check, not an alternative deployment column.
        # Neither column is looked up from any frozen reference output.
        print("[0] 独立铁参数复核 max|Δ|=%.3g；正式铁列保持 E235 父参数推理" % independent_iron_delta)
    if a.mode == "weights":
        print("[1] E235 参数加载  已重新推理；未读取参考预测缓存")
    else:
        print("[1] E235 链路   iron max|Δ|=%.3g   E235时间列 max|Δ|=%.3g" % (np.abs(iron - iron_ref).max(), np.abs(e235_t - e235_ref).max()))

    # ---- 2) 181 专家时长预测 ----
    if a.mode in ("retrain", "full"):
        run([sys.executable, str(HERE / "time_pipeline" / "重训专家" / "retrain_all_experts.py"),
             "--data-dir", str(a.data_dir), "--work", str(a.work / "experts"), "--workers", str(a.workers),
             "--model-dir", str(a.work / "expert_weights")])
        work = a.work / "experts"
        keys = json.loads((TIME / "expert_keys.json").read_text(encoding="utf-8"))
        t141 = np.vstack([np.load(work / ("%s_%s_%s.npy" % (f, v, s))) for f, v, s in keys])
        t40 = np.stack([np.load(work / ("poolT_base_%d.npy" % s)) for s in range(500001, 500041)])
    elif a.mode == "weights":
        work = a.work / "parameter_experts"
        run([sys.executable, str(HERE / "time_pipeline" / "重训专家" / "predict_all_experts.py"),
             "--data-dir", str(a.data_dir), "--model-dir", str(TIME / "weights"), "--work", str(work)])
        keys = json.loads((TIME / "expert_keys.json").read_text(encoding="utf-8"))
        t141 = np.vstack([np.load(work / ("%s_%s_%s.npy" % (f, v, seed))) for f, v, seed in keys])
        t40 = np.stack([np.load(work / ("poolT_base_%d.npy" % seed)) for seed in range(500001, 500041)])
    else:
        with np.load(TIME / "experts_full_time.npz") as z:
            t141 = z["pool"]
        t40 = np.stack([np.load(TIME / "poolT" / ("t_%d.npy" % s)) for s in range(500001, 500041)])
    print("[2] 专家池     141: %s  40: %s  合计 %d" % (t141.shape, t40.shape, len(t141) + len(t40)))

    # ---- 3) 组装 ----
    pool = np.median(np.vstack([t141, t40]), axis=0)
    pool = pool - (pool.mean() - e235_t.mean())
    t = 0.70 * e235_t + 0.30 * pool
    t = t - (t.mean() - LEVEL)
    buf = "sample_id,pred_tap_iron,pred_tap_time_len\n" + "".join(
        "%s,%s,%.10f\n" % (sid, ir, tv) for sid, ir, tv in zip(ids, (("%.10f" % x) for x in iron), t))
    out = a.work / "result.csv"
    out.write_text(buf, encoding="utf-8", newline="")
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    print("[3] 组装输出   %s" % out)
    print("[4] sha256     %s" % sha)
    print("[5] 与榜面提交逐字节一致: %s" % (sha == EXPECT))
    print("[6] 模式          %s%s" % (a.mode, "（铁模型 + 181 专家 + E235 暖专家均为现场重训）" if a.mode == "full" else ""))
    return 0 if sha == EXPECT else 1

if __name__ == "__main__":
    raise SystemExit(main())