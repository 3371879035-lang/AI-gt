# -*- coding: utf-8 -*-
"""冷训练端到端复现校验：用冷训练得到的铁列 + 随包时间列公式重新组装，与榜面提交比对。
用法: python verify_cold_end_to_end.py <作品根目录> <冷训练推理结果目录>
"""
import sys, csv, hashlib, json
from pathlib import Path
import numpy as np
ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
COLD = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / "cold_iron_out")
EXPECT = "bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28"
ids = [str(x) for x in json.loads((ROOT / "AIC-2026-53177580-模型文件与运行环境" / "inputs" / "sample_ids.json").read_text(encoding="utf-8"))]
iron = [r[1] for r in list(csv.reader((COLD / "result.csv").open(encoding="utf-8-sig")))[1:]]
assert len(iron) == len(ids) == 322, "冷训练结果行数异常"
e = list(csv.reader((ROOT / "AIC-2026-53177580-模型文件与运行环境" / "time" / "e235_time_package_result.csv").open(encoding="utf-8-sig")))[1:]
e235 = np.array([float(r[2]) for r in e])
A141 = np.load(ROOT / "AIC-2026-53177580-模型文件与运行环境" / "time" / "experts_full_time.npz")["pool"]
A40 = np.stack([np.load(ROOT / "AIC-2026-53177580-模型文件与运行环境" / "time" / "poolT" / ("t_%d.npy" % s)) for s in range(500001, 500041)])
pool = np.median(np.vstack([A141, A40]), axis=0); pool = pool - (pool.mean() - e235.mean())
t = 0.70 * e235 + 0.30 * pool; t = t - (t.mean() - 126.24783052173914)
buf = "sample_id,pred_tap_iron,pred_tap_time_len\n" + "".join("%s,%s,%.10f\n" % (s, a, b) for s, a, b in zip(ids, iron, t))
sha = hashlib.sha256(buf.encode()).hexdigest()
print("冷训练铁列 + 时间列公式 组装结果 sha256:", sha)
print("与榜面提交 result.csv 一致:", sha == EXPECT)
frozen = np.array([float(x) for x in (ROOT / "AIC-2026-53177580-模型文件与运行环境" / "inputs" / "e235_iron.txt").read_text(encoding="utf-8").split()])
d = np.abs(np.array([float(x) for x in iron]) - frozen)
print("冷训练铁列 vs 冻结铁列: max|Δ|=%.3g  mean|Δ|=%.3g  行数=%d" % (d.max(), d.mean(), len(iron)))
sys.exit(0 if sha == EXPECT else 1)