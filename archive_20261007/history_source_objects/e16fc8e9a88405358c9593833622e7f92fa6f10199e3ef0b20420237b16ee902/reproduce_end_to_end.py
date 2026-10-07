# -*- coding: utf-8 -*-
"""官方四表 -> 最终结果：端到端复现入口。

链条：
  1) E235 暖专家链路（代码+权重随包）：由官方测试特征 + 冻结父代模型，生成
     铁次列（父代）与 E235 时长列；并与随包冻结件比对（max|Δ| 应为 0）。
  2) 时长专家池：默认用随包冻结预测（181 个专家）；加 --retrain-experts 则从官方训练数据
     现场重训 181 个专家（约 10 分钟 / 16 并行）。
  3) 组装：逐样本中位数 -> 与 E235 时长列按 0.70/0.30 混合 -> 水平锚定（LEVEL）-> 10 位小数输出。
  4) 与排行榜提交逐字节比对（sha256）。

用法：
  python reproduce_end_to_end.py --data-dir <官方数据目录> [--mode frozen|retrain] [--work <工作目录>] [--workers 16]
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
    ap.add_argument("--mode", choices=["frozen", "retrain", "full"], default="frozen",
                    help="frozen=随包冻结件；retrain=重训 181 专家；full=铁模型+181专家+E235 全部从零重训")
    ap.add_argument("--work", type=Path, default=ROOT / "_e2e_work")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)

    # ---- 1) E235 链路（铁次父代 + E235 时长列）----
    e235_out = a.work / "e235"
    e235_kit = E235
    if a.mode == "full":
        # 完整从零：先把训练子包复制到工作目录（保持材料只读），再现场重训 E235 暖专家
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
    print("[1] E235 链路   iron max|Δ|=%.3g   E235时间列 max|Δ|=%.3g" % (np.abs(iron - iron_ref).max(), np.abs(e235_t - e235_ref).max()))

    # ---- 2) 181 专家时长预测 ----
    if a.mode in ("retrain", "full"):
        run([sys.executable, str(HERE / "time_pipeline" / "重训专家" / "retrain_all_experts.py"),
             "--data-dir", str(a.data_dir), "--work", str(a.work / "experts"), "--workers", str(a.workers)])
        work = a.work / "experts"
        keys = json.loads((TIME / "expert_keys.json").read_text(encoding="utf-8"))
        t141 = np.vstack([np.load(work / ("%s_%s_%s.npy" % (f, v, s))) for f, v, s in keys])
        t40 = np.stack([np.load(work / ("poolT_base_%d.npy" % s)) for s in range(500001, 500041)])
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