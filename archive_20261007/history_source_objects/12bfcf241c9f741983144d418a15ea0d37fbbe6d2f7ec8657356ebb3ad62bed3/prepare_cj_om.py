"""Read-only preparation audit for CJ-OM.

This script never trains, writes into the E235 capsule, reads test labels, or
creates a submission.  It validates the existing three-dev-fold E235 warm
expert manifests and records the row-excluding interfaces that a later
frozen CJ-OM runner may consume.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


E235_DATA = Path(
    r"D:\AI+钢铁2\research\20261002_until22\data"
)
OUT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit_stage(dev: str, stage: str, manifest: dict) -> dict:
    info = manifest[stage]
    fit = [int(x) for x in info["fit_idx"]]
    query = [int(x) for x in info["query_idx"]]
    if len(fit) != len(set(fit)) or len(query) != len(set(query)):
        raise AssertionError(f"{dev}/{stage}: duplicate row ids")
    if set(fit) & set(query):
        raise AssertionError(f"{dev}/{stage}: fit/query overlap")
    entries = info["entries"]
    if len(entries) != 13:
        raise AssertionError(f"{dev}/{stage}: expected 13 experts")
    checkpoints = []
    source_hashes = []
    metadata_hashes = []
    for e in entries:
        cp = Path(e["checkpoint_path"])
        meta = Path(e["metadata_path"])
        src = Path(e["source_path"])
        if sha256(cp) != e["checkpoint_sha256"]:
            raise AssertionError(f"{dev}/{stage}: checkpoint hash mismatch")
        if sha256(meta) != e["metadata_sha256"]:
            raise AssertionError(f"{dev}/{stage}: metadata hash mismatch")
        if sha256(src) != e["source_sha256"]:
            raise AssertionError(f"{dev}/{stage}: source hash mismatch")
        md = read_json(meta)
        if md.get("fit_idx") != fit:
            raise AssertionError(f"{dev}/{stage}: metadata fit_idx mismatch")
        if md.get("evaluation_labels_used") is True:
            raise AssertionError(f"{dev}/{stage}: evaluation labels used")
        if md.get("query_target_fields") is True:
            raise AssertionError(f"{dev}/{stage}: query target fields present")
        checkpoints.append(e["checkpoint_sha256"])
        source_hashes.append(e["source_sha256"])
        metadata_hashes.append(e["metadata_sha256"])
    if len(set(checkpoints)) != len(checkpoints):
        raise AssertionError(f"{dev}/{stage}: duplicate checkpoints")
    return {
        "fit_rows": len(fit),
        "query_rows": len(query),
        "fit_idx_sha256": hashlib.sha256(np.asarray(fit, dtype="<i8").tobytes()).hexdigest(),
        "query_idx_sha256": hashlib.sha256(np.asarray(query, dtype="<i8").tobytes()).hexdigest(),
        "expert_count": len(entries),
        "checkpoint_sha256": checkpoints,
        "source_sha256": sorted(set(source_hashes)),
        "metadata_sha256": metadata_hashes,
    }


def main() -> None:
    ds = np.load(E235_DATA / "dataset.npz", allow_pickle=False)
    if ds["X"].shape != (2754, 22) or ds["y"].shape != (2754, 2):
        raise AssertionError("unexpected E235 dataset shape")
    result = {
        "schema": "cj_om_prepare_v1",
        "training_only": True,
        "test_inputs_read": False,
        "test_labels_read": False,
        "official_feedback_read": False,
        "e235_dataset_shape": {k: list(ds[k].shape) for k in ("X", "y")},
        "dataset_sha256": sha256(E235_DATA / "dataset.npz"),
        "source_root": str(E235_DATA / "warm_experts"),
        "stages": {},
        "interfaces": {
            "selection_valid_is_row_excluding": True,
            "selection_valid_rows": 276,
            "outer_valid_is_unseen_by_refit": True,
            "cj_om_target": "time_only",
            "iron_policy": "preserve_frozen_parent",
        },
    }
    for dev in ("dev0", "dev1", "dev2"):
        manifest_path = E235_DATA / "warm_experts" / dev / "manifest.json"
        manifest = read_json(manifest_path)
        result["stages"][dev] = {
            "manifest_sha256": sha256(manifest_path),
            "selection": audit_stage(dev, "selection", manifest),
            "refit": audit_stage(dev, "refit", manifest),
        }
        sel = manifest["selection"]
        refit = manifest["refit"]
        if not set(sel["query_idx"]).issubset(set(refit["fit_idx"])):
            raise AssertionError(f"{dev}: selection query is not inside refit fit")
        if set(sel["query_idx"]) & set(refit["query_idx"]):
            raise AssertionError(f"{dev}: selection query overlaps outer query")
    out = OUT / "PREPARED.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"path": str(out), "devs": list(result["stages"]), "dataset_sha256": result["dataset_sha256"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
