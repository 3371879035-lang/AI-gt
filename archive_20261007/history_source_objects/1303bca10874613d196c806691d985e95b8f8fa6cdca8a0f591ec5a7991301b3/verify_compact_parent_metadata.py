"""Verify or expand lossless compact parent metadata; read-only by default."""
from pathlib import Path
import argparse, json, hashlib

def expand(value):
    registry = value["_boundary_index_sets"]
    def walk(item):
        if isinstance(item, dict):
            if set(item) == {"$boundary_ref"}:
                index_set = registry[item["$boundary_ref"]]
                payload = (json.dumps(index_set, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                assert hashlib.sha256(payload).hexdigest() == item["$boundary_ref"], "Index registry hash mismatch"
                return index_set
            return {k: walk(v) for k, v in item.items()
                    if k not in ("_boundary_index_sets", "_compact_provenance")}
        if isinstance(item, list):
            return [walk(v) for v in item]
        return item
    return walk(value)

def reader_projection(value):
    trace = next(t for t in value["fit_trace"] if t["stage"] == "outer_valid")
    return {
        "full_training_weights_used": value["full_training_weights_used"],
        "fit_idx": trace["fit_idx"],
        "eval_idx": trace["eval_idx"],
        "full_data_calibration_used": trace["detail"]["full_data_calibration_used"],
        "calibration_fit_idx_sets": [t["fit_idx"] for t in trace["detail"]["calibration_trace"]],
        "canonical_fit_identity": trace["detail"]["outer_fit"]["canonical_fit"]["identity"],
        "calibration_shift_minutes": trace["detail"]["calibration_shift_minutes"],
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--expand-out", type=Path, help="Optional new output path; never overwrites.")
    args = parser.parse_args()
    raw = args.original.read_bytes()
    original = json.loads(raw.decode("utf-8"))
    compact = json.loads(args.compact.read_text("utf-8"))
    assert compact["_compact_provenance"]["original_metadata_sha256"] == hashlib.sha256(raw).hexdigest()
    restored = expand(compact)
    assert restored == original, "Expanded metadata differs from original"
    assert reader_projection(compact) == reader_projection(original), "Current trainer read fields differ"
    if args.expand_out:
        args.expand_out.parent.mkdir(parents=True, exist_ok=True)
        with args.expand_out.open("x", encoding="utf-8") as target:
            json.dump(restored, target, ensure_ascii=False, separators=(",", ":"))
            target.write("\n")
    print(json.dumps({"lossless_expansion": True, "current_trainer_read_fields_equal": True,
                      "original_sha256": hashlib.sha256(raw).hexdigest(),
                      "index_registry_entries": len(compact["_boundary_index_sets"])}))
if __name__ == "__main__":
    main()
