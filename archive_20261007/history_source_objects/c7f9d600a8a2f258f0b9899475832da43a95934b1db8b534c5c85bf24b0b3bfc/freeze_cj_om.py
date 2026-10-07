"""Create the immutable K=4 CJ-OM freeze from existing E235 manifests.

Read-only with respect to the E235 capsule.  This writes only a new freeze
manifest; it does not train or read test data.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


ROOT = Path(r"D:\AI+钢铁2\research\20261002_until22\data")
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "warm_experts" / "source" / "distribution.py"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def block_key(dev: str, row: int) -> str:
    return hashlib.sha256(f"cj_om_v1|{dev}|{int(row)}".encode("ascii")).hexdigest()


def main() -> None:
    ds = np.load(ROOT / "dataset.npz", allow_pickle=False)
    protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
    source_hash = sha256(SOURCE)
    out = {
        "schema": "cj_om_freeze_v1",
        "mechanism": "strict_K4_crossfit_CJ_OM",
        "training_only": True,
        "source_sha256": source_hash,
        "dataset_sha256": sha256(ROOT / "dataset.npz"),
        "protocol_sha256": sha256(ROOT / "protocol.json"),
        "source_path": str(SOURCE),
        "data_rows": int(ds["X"].shape[0]),
        "feature_names": [str(x) for x in ds["names"]],
        "target_names": [str(x) for x in ds["target_names"]],
        "target": "tap_time_len",
        "iron_policy": "frozen_E235_parent",
        "inner_blocks": 4,
        "ridge_lambda": 0.01,
        "experts": {},
        "folds": {},
        "provenance": {
            "test_inputs_read": False,
            "test_labels_read": False,
            "official_feedback_read": False,
            "outer_labels_used_for_fit": False,
            "in_sample_fallback": False,
        },
    }
    for dev in ("dev0", "dev1", "dev2"):
        mpath = ROOT / "warm_experts" / dev / "manifest.json"
        m = json.loads(mpath.read_text(encoding="utf-8"))
        entries = m["refit"]["entries"]
        if len(entries) != 13:
            raise AssertionError(f"{dev}: expected 13 refit entries")
        recipes = []
        for i, entry in enumerate(entries):
            cp = Path(entry["checkpoint_path"])
            if sha256(cp) != entry["checkpoint_sha256"]:
                raise AssertionError(f"{dev}: checkpoint hash mismatch {i}")
            ck = torch.load(cp, map_location="cpu", weights_only=True)
            recipes.append({
                "index": i,
                "member_id": entry["member_id"],
                "recipe": ck["recipe"],
                "seed": int(ck["seed"]),
                "source_sha256": entry["source_sha256"],
                "original_checkpoint_sha256": entry["checkpoint_sha256"],
                "original_fit_rows": len(m["refit"]["fit_idx"]),
            })
            if entry["source_sha256"] != source_hash:
                raise AssertionError(f"{dev}: source hash mismatch {i}")
        out["experts"][dev] = recipes
        train = [int(x) for x in protocol["splits"][dev]["train"]]
        valid = [int(x) for x in protocol["splits"][dev]["valid"]]
        if set(train) & set(valid):
            raise AssertionError(f"{dev}: outer split overlap")
        ordered = sorted(train, key=lambda row: block_key(dev, row))
        blocks = [ordered[j::4] for j in range(4)]
        if sorted(sum(blocks, [])) != sorted(train):
            raise AssertionError(f"{dev}: block coverage failure")
        out["folds"][dev] = {
            "outer_train_rows": len(train),
            "outer_valid_rows": len(valid),
            "outer_train_idx_sha256": hashlib.sha256(np.asarray(train, dtype="<i8").tobytes()).hexdigest(),
            "outer_valid_idx_sha256": hashlib.sha256(np.asarray(valid, dtype="<i8").tobytes()).hexdigest(),
            "block_key": "sha256('cj_om_v1|dev|global_row_id')",
            "blocks": blocks,
            "block_sizes": [len(b) for b in blocks],
            "block_idx_sha256": [hashlib.sha256(np.asarray(b, dtype="<i8").tobytes()).hexdigest() for b in blocks],
        }
    path = OUT / "FREEZE.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"path": str(path), "source_sha256": source_hash, "jobs": 3 * 4 * 13}, ensure_ascii=False))


if __name__ == "__main__":
    main()
