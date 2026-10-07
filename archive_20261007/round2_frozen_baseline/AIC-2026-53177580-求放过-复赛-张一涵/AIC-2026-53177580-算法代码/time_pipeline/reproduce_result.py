#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""复现排行榜最高分结果（96.5146）—— 时间列端到端重建，确定性、可逐字节校验。

最高分提交 = 求放过_E235xmed18130_bf_tap_predict_round2.zip
  铁列: 官方数据目录/e235_iron.txt            （= V20Y 管线产物，见 AIC-2026-53177580-算法代码/iron_pipeline）
  时间列: 0.70 × E235时间列 + 0.30 × median181(141+40 专家)，再整体平移使均值=126.24783052173914

用法:
    python reproduce_result.py                # 生成 ./reproduced/result.csv 并校验哈希
    python reproduce_result.py --out 我的输出.csv
预期输出: result.csv sha256 = bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28
"""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np

LEVEL = 126.24783052173914          # 目标时间列均值（冻结常量，来自官方最高分提交）
W_MED181 = 0.30                     # E235 时间列 与 181 专家中位数 的混合权重
EXPECTED_SHA = "bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="官方数据目录（含 sample_ids.json 与 e235_iron.txt）；默认使用本包 官方数据目录，若材料未附带数据可指向组委会提供的数据目录")
    a = ap.parse_args()
    R = a.root
    MODELS = R / "AIC-2026-53177580-模型文件与运行环境"
    INPUTS = MODELS / "inputs"
    out = a.out or (R / "reproduced" / "result.csv")
    out.parent.mkdir(parents=True, exist_ok=True)

    ids = [str(x) for x in json.loads((INPUTS / "sample_ids.json").read_text(encoding="utf-8"))]
    iron = (INPUTS / "e235_iron.txt").read_text(encoding="utf-8").split()

    # ---- E235 时间列（冻结输入）----
    e235_rows = list(csv.reader((MODELS / "time" / "e235_time_package_result.csv").open(encoding="utf-8-sig")))
    assert [r[0] for r in e235_rows[1:]] == ids, "E235 时间列 id 顺序不一致"
    e235_t = np.array([float(r[2]) for r in e235_rows[1:]])

    # ---- 181 个自训专家 = 141(kit) + 40(poolT) ----
    with np.load(MODELS / "time" / "experts_full_time.npz") as z:
        a141 = z["pool"]
    a40 = np.stack([np.load(MODELS / "time" / "poolT" / f"t_{s}.npy") for s in range(500001, 500041)])
    assert a141.shape == (141, len(ids)) and a40.shape == (40, len(ids))

    pool = np.median(np.vstack([a141, a40]), axis=0)
    pool = pool - (pool.mean() - e235_t.mean())          # 水平对齐（不使用任何标签）
    t = (1.0 - W_MED181) * e235_t + W_MED181 * pool
    t = t - (t.mean() - LEVEL)                            # 目标均值平移

    lines = ["sample_id,pred_tap_iron,pred_tap_time_len"]
    lines += ["%s,%s,%.10f" % (sid, ir, tv) for sid, ir, tv in zip(ids, iron, t)]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="")

    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    print("输出:", out)
    print("行数: %d" % len(ids))
    print("result.csv sha256:", sha)
    print("与官方最高分(96.5146)提交逐字节一致:", sha == EXPECTED_SHA)
    print("铁列最大值 %.3f 时间列均值 %.9f" % (float(np.max(np.array(iron, dtype=float))), float(t.mean())))
    return 0 if sha == EXPECTED_SHA else 1

if __name__ == "__main__":
    raise SystemExit(main())