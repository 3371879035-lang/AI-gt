#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""提交结果校验：行数 / id 顺序 / 有限 / 正数 / 时间列与最高分列一致性 / 与官方提交逐字节比对。"""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
MODELS = R / "AIC-2026-53177580-模型文件与运行环境"
INPUTS = MODELS / "inputs"
def load(p):
    rows = list(csv.reader(Path(p).open(encoding="utf-8-sig")))
    return rows[0], rows[1:]
def main(target=None):
    target = Path(target) if target else (R / "reproduced" / "result.csv")
    ids = [str(s) for s in json.loads((INPUTS / "sample_ids.json").read_text(encoding="utf-8"))]
    hdr, rows = load(target)
    iron = np.array([float(r[1]) for r in rows]); t = np.array([float(r[2]) for r in rows])
    ref_hdr, ref = load(DATA / "e235_iron.txt") if False else (None, None)
    ref_iron = np.array([float(x) for x in (INPUTS / "e235_iron.txt").read_text(encoding="utf-8").split()])
    print("target            :", target)
    print("表头正确          :", hdr == ["sample_id", "pred_tap_iron", "pred_tap_time_len"])
    print("行数 == 322       :", len(rows) == 322)
    print("id 顺序一致       :", [r[0] for r in rows] == ids)
    print("全部有限          :", bool(np.isfinite(iron).all() and np.isfinite(t).all()))
    print("全部为正          :", bool((iron > 0).all() and (t > 0).all()))
    print("铁列 == 冻结铁列   :", bool(np.allclose(iron, ref_iron, atol=1e-9)))
    sha = hashlib.sha256(target.read_bytes()).hexdigest()
    print("result.csv sha256 :", sha)
    print("== 官方最高分(96.5146)提交 :", sha == "bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28")
if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)