"""Queue-only W07b local baseline reconstruction; no autonomous process launch.

Load the protocol from job.root after checking it against its frozen snapshot.
The protocol's relative paths therefore stay correct. Legacy training functions
have no epoch callback: process-local wrappers check before/after each fit/stage;
the supervising daemon remains responsible for terminating an active stage at
the hard deadline.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text("utf-8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", "utf-8")
    os.replace(temporary, path)


def utc(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("Deadline must specify its timezone")
    return parsed.astimezone(timezone.utc)


def check_time(root, starting_job=False):
    settings = read(root / "SETTINGS.json")
    now = datetime.now(timezone.utc)
    if (root / "STOP").exists() or now >= utc(settings["stop_at"]):
        raise RuntimeError("Authorized deadline reached")
    if starting_job and now >= utc(settings["no_new_training_after"]):
        raise RuntimeError("New training is closed")


def _wrap_fit(owner, attribute, root):
    original = getattr(owner, attribute)
    if getattr(original, "_night1001_deadline_guard", False):
        return

    @functools.wraps(original)
    def guarded(*args, **kwargs):
        check_time(root)
        result = original(*args, **kwargs)
        check_time(root)
        return result

    guarded._night1001_deadline_guard = True
    setattr(owner, attribute, guarded)


def install_fit_guards(protocol, root):
    """Wrap only this worker's in-memory functions; never edit archived source."""
    canonical = protocol.canonical()
    original_loader = canonical.load_file

    def guarded_loader(name, path):
        module = original_loader(name, path)
        if Path(path).resolve() == (protocol.OLD / "canonical_source/runtime.py").resolve():
            if not getattr(module.load_sources, "_night1001_deadline_guard", False):
                original_sources = module.load_sources

                @functools.wraps(original_sources)
                def guarded_sources():
                    v20, learners, distribution = original_sources()
                    _wrap_fit(v20.V20Y, "fit", root)
                    _wrap_fit(learners, "fit_predict", root)
                    _wrap_fit(distribution, "_stage", root)
                    return v20, learners, distribution

                guarded_sources._night1001_deadline_guard = True
                module.load_sources = guarded_sources
        return module

    canonical.load_file = guarded_loader
    original_module = protocol.module

    def guarded_module(name, path):
        module = original_module(name, path)
        if Path(path).resolve() == (protocol.FIVE / "source/distribution.py").resolve():
            _wrap_fit(module, "_stage", root)
            _wrap_fit(module, "fit_predict", root)
        return module

    protocol.module = guarded_module
    _wrap_fit(protocol, "_canonical_fit", root)
    _wrap_fit(protocol, "_member_predict", root)


def validate_job(job):
    root, source = Path(job["root"]).resolve(), Path(job["source_dir"]).resolve()
    if job["fold"] not in ("dev0", "dev1", "dev2"):
        raise ValueError("This queue entry supports historical development folds only")
    job_id = job["job_id"]
    if not isinstance(job_id, str) or not job_id or Path(job_id).name != job_id or any(c in job_id for c in ("/", "\\", ":")):
        raise ValueError("job_id must be a single safe directory component")
    hashes = job["source_files"]
    for required in ("baseline_worker.py", "baseline_protocol.py"):
        if required not in hashes:
            raise ValueError("Missing frozen baseline source: " + required)
    for name, expected in hashes.items():
        candidate = (source / name).resolve()
        if not candidate.is_relative_to(source) or sha(candidate) != expected:
            raise ValueError("Frozen source changed: " + name)
    if sha(__file__) != hashes["baseline_worker.py"]:
        raise ValueError("Running entrypoint differs from frozen baseline worker")
    if sha(root / "baseline_protocol.py") != hashes["baseline_protocol.py"]:
        raise ValueError("Root protocol differs from frozen baseline protocol")
    for name, key in (("dataset.npz", "dataset_hash"), ("protocol.json", "protocol_hash")):
        if sha(root / "data" / name) != job[key]:
            raise ValueError("Frozen training data changed: " + name)
    return root


def load_protocol(root, job):
    name = "_night1001_job_baseline_protocol"
    if name in sys.modules:
        raise RuntimeError("Run each baseline job in its own process")
    spec = importlib.util.spec_from_file_location(name, root / "baseline_protocol.py")
    protocol = importlib.util.module_from_spec(spec)
    sys.modules[name] = protocol
    spec.loader.exec_module(protocol)
    contract = protocol.source_contract("w07b")
    if protocol.fingerprint(contract) != job["baseline_contract_hash"]:
        raise ValueError("Canonical/W07 source dependency contract changed")
    if contract["data_sha256"] != job["dataset_hash"] or contract["protocol_sha256"] != job["protocol_hash"]:
        raise ValueError("Read-only reference data differ from frozen job data")
    if "parent_recipe_hash" in job and protocol.recipe_hash("w07b") != job["parent_recipe_hash"]:
        raise ValueError("W07b recipe changed")
    return protocol, contract


def run(path):
    started = time.monotonic()
    job = read(path)
    root = validate_job(job)
    check_time(root, starting_job=True)
    protocol, contract = load_protocol(root, job)
    artifact = root / "artifacts" / job["job_id"]
    done_path = artifact / "DONE.json"
    if done_path.exists():
        done = read(done_path)
        if done["job_hash"] != sha(path) or sha(done["prediction_path"]) != done["prediction_sha256"] or sha(done["metadata_path"]) != done["metadata_sha256"]:
            raise ValueError("Existing completed job differs or is corrupted")
        return done
    artifact.mkdir(parents=True, exist_ok=True)
    lock = artifact / "WORKER.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    try:
        install_fit_guards(protocol, root)
        result = protocol.get_outer_parent(job["fold"], kind="w07b", build=True)
        check_time(root)
        metadata = result["metadata"]
        prediction = np.asarray(result["valid_pred"], dtype=float)
        if prediction.shape != (len(result["valid_idx"]), 2) or not np.isfinite(prediction).all() or (prediction <= 0).any():
            raise ValueError("Invalid W07 validation prediction")
        prediction_path = artifact / f"{job['fold']}_w07b_predictions.npz"
        np.savez_compressed(prediction_path, train_idx=result["train_idx"],
                            valid_idx=result["valid_idx"], valid_pred=prediction)
        metadata_path = artifact / "PARENT_METADATA.json"
        save(metadata_path, metadata)
        outer = metadata["outer_fit"]
        fit_identities = {"canonical_t2": outer["canonical_fit"]["identity"],
                          "members": [member["identity"] for member in outer["members"]]}
        if outer["member_count"] != 19 or len(fit_identities["members"]) != 13:
            raise ValueError("Incomplete W07 19-member parent")
        # Detect any dependency/source edits that occurred while the job ran.
        if protocol.fingerprint(protocol.source_contract("w07b")) != job["baseline_contract_hash"]:
            raise ValueError("Source dependency changed during fitting")
        check_time(root)
        done = {"job_id": job["job_id"], "job_hash": sha(path), "status": "completed",
                "fold": job["fold"], "kind": protocol.W07_KIND,
                "prediction_path": str(prediction_path), "prediction_sha256": sha(prediction_path),
                "metadata_path": str(metadata_path), "metadata_sha256": sha(metadata_path),
                "parent_identity": metadata["identity"], "parent_recipe_hash": metadata["parent_recipe_hash"],
                "full_fit_hash": protocol.fingerprint(fit_identities), "full_fit_identities": fit_identities,
                "baseline_contract_hash": job["baseline_contract_hash"], "source_contract": contract,
                "calibration_shift_minutes": metadata["calibration_shift_minutes"],
                "calibration_scope": "current outer training subset three-fold OOF only",
                "local_only": True, "official_scores_used_for_fitting": False,
                "historical_development_partitions_reused": True,
                "deadline_checks": "before/after each fit or stage; daemon enforces active-stage hard deadline",
                "wall_seconds": time.monotonic() - started, "finished_at": datetime.now(timezone.utc).isoformat()}
        save(done_path, done)
        print(json.dumps({"job_id": job["job_id"], "fold": job["fold"], "status": "completed",
                          "prediction_path": str(prediction_path), "full_fit_hash": done["full_fit_hash"]}, ensure_ascii=False), flush=True)
        return done
    except Exception as error:
        save(artifact / "FAILED.json", {"job_id": job["job_id"], "fold": job["fold"],
                                      "error_type": type(error).__name__, "error": str(error),
                                      "finished_at": datetime.now(timezone.utc).isoformat()})
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    run(parser.parse_args().job)
