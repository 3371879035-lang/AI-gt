"""Copy four frozen result packages and verify identity, format and provenance.

This script does not train, recalibrate, combine predictions, or use test labels.
"""
from pathlib import Path
import csv
import hashlib
import io
import json
import math
import shutil
import zipfile


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
RELEASE = REPO / "releases" / "four_remaining_candidates_20260930"
ZIP_NAME = "求放过_bf_tap_predict_round2.zip"
FAILED_CSV = "70fbf7efebeba180ffe037dfd4e5b1ada1ae9efc6f47ba20470f6159f9a64775"
COLS = ["sample_id", "pred_tap_iron", "pred_tap_time_len"]
SELECTION = [
    {
        "id": "01_IronK3p5",
        "original_id": "04_IronK3p5_Parameter_Rebuilt",
        "source": "releases/five_candidates_20260930_late/04_IronK3p5_Parameter_Rebuilt",
        "csv_sha256": "a4ee59412053836100bd06862991870087ea44aff6b1784a61cde332bd16edec",
        "zip_sha256": "4078436152f84c7b397b0fda4b1b67ceb936e03ec528b841f05ca2b4b5009a40",
        "change": "Iron extrapolation coefficient 3.5; retain the T2 Time model.",
        "evidence_limit": "Exact-direction, fold-local historical development comparison was negative on average; this is a risk test, not a validated improvement.",
        "model_kit": "releases/five_candidates_20260930_late/MODEL_REPRODUCTION",
    },
    {
        "id": "02_T2W07b_TrainCal",
        "original_id": "01_T2W07b_TrainCal_Rebuilt",
        "source": "releases/five_candidates_20260930_late/01_T2W07b_TrainCal_Rebuilt",
        "csv_sha256": "be4d3d4d378241f475f3821e9337057f5f2583f4efa71b0090e32c982f644f45",
        "zip_sha256": "d218ba70650c0e143b9de58abc62826fbee310534bfca8872c5045344c755164",
        "change": "Time pool weights changed; fixed historical training-OOF calibration; no test-batch centering.",
        "evidence_limit": "Training-OOF calibration is not independent validation; no fresh independent rebuilt-model score is claimed.",
        "model_kit": "releases/five_candidates_20260930_late/MODEL_REPRODUCTION",
    },
    {
        "id": "03_WF10_c66",
        "original_id": "05_wf10_c66_Rebuilt",
        "source": "releases/five_candidates_20260930/05_wf10_c66_Rebuilt",
        "csv_sha256": "e754f00ae2224313b87a34296ae6d57be764e463d03c7368aa555a9d3570491e",
        "zip_sha256": "854b6bb7ec50f0b79354b5c3fb7787ec27d086d27d527f2b76fe814318f66eec",
        "change": "Time training internal selection fraction 0.3 instead of 0.2; two frozen seed models.",
        "evidence_limit": "Same additive/product-augmented backbone; historical cached comparison is not validation of this isolated-process refit.",
        "model_kit": "releases/five_candidates_20260930/MODEL_REPRODUCTION",
    },
    {
        "id": "04_Huber_c16",
        "original_id": "04_huber_c16_Rebuilt",
        "source": "releases/five_candidates_20260930/04_huber_c16_Rebuilt",
        "csv_sha256": "5aa303de1aa730910163b114c9896d159124ea6fe92ce0ff0f2bdecf02736225",
        "zip_sha256": "84e23c1fec6535021c8c3ac2b447fa37afb6b0dfdb4fdc72cf3eea4b2962e372",
        "change": "Time Huber loss replaces median-MAE; two frozen seed models.",
        "evidence_limit": "Largest Time movement in this set is not evidence of higher accuracy; no new independent rebuilt-model score is claimed.",
        "model_kit": "releases/five_candidates_20260930/MODEL_REPRODUCTION",
    },
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_result(path):
    with zipfile.ZipFile(path) as archive:
        assert archive.namelist() == ["result.csv"], path
        assert archive.testzip() is None, path
        assert not (archive.infolist()[0].flag_bits & 1), path
        data = archive.read("result.csv")
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    assert reader.fieldnames == COLS, path
    rows = list(reader)
    assert len(rows) == 322, path
    assert len({row["sample_id"] for row in rows}) == 322, path
    assert all(set(row) == set(COLS) and None not in row.values() for row in rows)
    assert all(math.isfinite(float(row[col])) and float(row[col]) > 0
               for row in rows for col in COLS[1:]), path
    return data, rows


def main():
    query_path = REPO / "research/t2_full_reproduction_20260930/data/test_samples.csv"
    with query_path.open(encoding="utf-8-sig", newline="") as stream:
        query = list(csv.DictReader(stream))
    expected_ids = [row["sample_id"] for row in query]
    parent_path = REPO / "求放过_T2_6seed_ProductTime_322_submission.zip"
    parent_bytes, parent_rows = read_result(parent_path)
    assert sha(parent_bytes) == "1716f4bad0db4424c33f5f97356b4a17241df95da66eaed946729a70f678837a"
    RELEASE.mkdir(parents=True, exist_ok=True)
    records = []
    parsed = {}
    for candidate in SELECTION:
        src = REPO / candidate["source"] / ZIP_NAME
        data, rows = read_result(src)
        assert sha(data) == candidate["csv_sha256"] != FAILED_CSV
        assert sha(src.read_bytes()) == candidate["zip_sha256"]
        assert [row["sample_id"] for row in rows] == expected_ids
        assert (REPO / candidate["model_kit"] / "run.py").is_file()
        dest = RELEASE / candidate["id"] / ZIP_NAME
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            assert sha(dest.read_bytes()) == candidate["zip_sha256"], dest
        else:
            shutil.copyfile(src, dest)
        assert dest.read_bytes() == src.read_bytes()
        changes = {}
        for col in COLS[1:]:
            delta = [float(row[col]) - float(parent[col])
                     for row, parent in zip(rows, parent_rows)]
            changes[col] = {
                "mean_absolute": sum(map(abs, delta)) / len(delta),
                "mean_signed": sum(delta) / len(delta),
                "max_absolute": max(map(abs, delta)),
            }
        records.append(dict(candidate, download_zip=str(dest), rows=322,
                            ids_exact_and_in_order=True, all_predictions_finite_positive=True,
                            official_score=None, changes_vs_frozen_T2=changes))
        parsed[candidate["id"]] = rows
    assert len({item["csv_sha256"] for item in records}) == 4

    combo_path = REPO / "releases/five_candidates_20260930_late/05_IronK3p5_x_W07bTrainCal_Rebuilt" / ZIP_NAME
    combo_bytes, combo_rows = read_result(combo_path)
    iron_rows = parsed["01_IronK3p5"]
    time_rows = parsed["02_T2W07b_TrainCal"]
    assert all(row["pred_tap_iron"] == iron["pred_tap_iron"] and
               row["pred_tap_time_len"] == time["pred_tap_time_len"]
               for row, iron, time in zip(combo_rows, iron_rows, time_rows))
    # Three Time values differ from the original parent only at sub-micro-minute
    # numerical precision. Do not call the score identity bit-exact.
    time_roundoff = records[0]["changes_vs_frozen_T2"]["pred_tap_time_len"]["max_absolute"]
    assert time_roundoff < 1e-6
    manifest = {
        "client_date": "2026-09-30",
        "purpose": "Four distinct frozen risk candidates, ready for user-controlled submission.",
        "order_is_experimental_not_predicted_score_ranking": True,
        "no_training_or_prediction_edits_in_this_delivery": True,
        "excluded_submitted_candidate": {"candidate": "deep_c238", "csv_sha256": FAILED_CSV,
                                           "user_reported_score": 96.499},
        "historical_best_user_reported_score": 96.5116,
        "candidates": records,
        "combination_reserved": {
            "zip": str(combo_path), "csv_sha256": sha(combo_bytes),
            "columns_exactly_equal_iron01_time02": True,
            "score_relation": "S_combo approximately S_01 + S_02 - S_T2 on the same scored split.",
            "parent_time_roundoff_max_minutes": time_roundoff,
            "reason": "Obtain single-target receipts first to avoid a redundant early submission.",
        },
        "scope": "Packaging checks only; historical refit verification remains in the linked model-kit evidence. No organiser compliance determination or official-score prediction.",
        "data_update_origin_documentation_pending": True,
    }
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    (ROOT / "DELIVERY_MANIFEST.json").write_text(manifest_text, encoding="utf-8")
    (RELEASE / "DELIVERY_MANIFEST.json").write_text(manifest_text, encoding="utf-8")
    readme = """另外四个候选（2026-09-30）

解压外层集合包后，按文件夹编号找到求放过_bf_tap_predict_round2.zip。
上传的是文件夹内的单个 ZIP；外层集合包不能直接提交。
每个提交 ZIP 只含 result.csv，322 行、3 列。

建议实验顺序（不是预测得分排名）：
01_IronK3p5：铁列外推 k=3.5，时长沿用 T2 模型。
02_T2W07b_TrainCal：时长池权重改变，采用固定训练期 OOF 校准，不做测试批均值校准。
03_WF10_c66：改变时长模型的内部选择集比例（0.2 -> 0.3）。
04_Huber_c16：时长模型改用 Huber 损失，属于较激进的损失函数候选。

这些是既有冻结模型生成的不同候选，本轮没有重新训练或修改预测。
四张均不同于刚提交、官方回执为 96.499 的 deep_c238；该版本已排除。
尚未收到这四张的官方回执，不保证超过历史 T2 96.5116。
历史本地比较不能当成本轮重建模型的新独立验证分数。

铁 + W07b 的组合先留作备用：取得 01 与 02 的回执后，
同一评测集下组合分约等于 01 分 + 02 分 - T2 分（仅存在微小数值精度差异）。
可据此判断是否值得实际提交组合，避免先占用一次名额。

本轮检查：来源 ZIP/CSV 哈希不变、四张 CSV 不重复、与 test_samples 编号逐行一致、
无缺行/额外列、数值全部有限且为正、ZIP 内只有 result.csv。
完整哈希、来源、模型复现目录与证据限制见 DELIVERY_MANIFEST.json。
"""
    (RELEASE / "README.txt").write_text(readme, encoding="utf-8-sig")
    (ROOT / "DELIVERY_NOTE.txt").write_text(readme, encoding="utf-8")
    bundle = REPO / "releases" / "另外四个候选_20260930.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for item in records:
            path = Path(item["download_zip"])
            archive.write(path, path.relative_to(RELEASE).as_posix())
        for name in ["README.txt", "DELIVERY_MANIFEST.json"]:
            archive.write(RELEASE / name, name)
    with zipfile.ZipFile(bundle) as archive:
        assert archive.testzip() is None
        assert len([name for name in archive.namelist() if name.endswith(".zip")]) == 4
        assert not any("deep_c238" in name for name in archive.namelist())
        for item in records:
            inner = archive.read(f"{item['id']}/{ZIP_NAME}")
            assert sha(inner) == item["zip_sha256"]
    verification = {
        "four_verified_distinct_csvs": True, "failed_csv_excluded": True,
        "all_source_package_hashes_preserved": True, "bundle": str(bundle),
        "bundle_sha256": sha(bundle.read_bytes()), "bytes": bundle.stat().st_size,
        "only_source_and_compact_evidence_intended_for_github": True,
    }
    (ROOT / "DELIVERY_VERIFICATION.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verification, ensure_ascii=False))
    print(json.dumps([{k: item[k] for k in ["id", "csv_sha256", "download_zip"]} for item in records], ensure_ascii=False))


if __name__ == "__main__":
    main()
