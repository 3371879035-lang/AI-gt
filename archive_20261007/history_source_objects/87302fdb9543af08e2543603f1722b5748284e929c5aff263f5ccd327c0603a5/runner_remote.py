"""CTES/DPSR runnable training runner, fail-closed until capsule admission.

The runner deliberately requires a precomputed nested-OOF token capsule.  It
will not silently substitute in-sample E235 expert outputs.  A root-reviewed
capsule must contain fit-only token arrays, exact row identities, source/data
hashes and the fold-local parent arrays.  Use ``--run --capsule <dir>`` only
after ROOT_GATE_REQUIRED.json is approved; this file itself does not launch a
job when imported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import torch

from ctes_model import ParentRelativeDualHead, TokenContract, validate_oof_partitions

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'dataset.npz'
WORKERS, THREADS = 10, 2
# This is a finite structural grammar, not a hyper-parameter sweep.  Every
# combination changes the token pooling/head or normalization graph.  The
# optimizer, seed schedule, update cap, and parent-relative scale are fixed
# for an admitted run; a research policy may select/deepen/stop a graph only
# after a complete segment is reviewed.
ARCHES = [
    {"pool": pool, "d_model": width, "head_style": head, "token_norm": norm}
    for pool in ("gated", "attention")
    for width in (8, 16)
    for head in ("linear", "mlp")
    for norm in (False, True)
]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load_capsule(capsule: Path) -> dict:
    required = [
        "manifest.json", "fit_tokens.npy", "query_tokens.npy", "fit_parent.npy",
        "query_parent.npy", "fit_targets.npy", "fit_row_ids.npy", "outer_train_row_ids.npy",
    ]
    missing = [name for name in required if not (capsule / name).is_file()]
    if missing:
        raise RuntimeError("nested OOF capsule missing: " + ", ".join(missing))
    manifest = json.loads((capsule / "manifest.json").read_text("utf-8"))
    if manifest.get("schema") != "ctes_nested_oof_capsule_v1":
        raise RuntimeError("wrong nested OOF capsule schema")
    if manifest.get("outer_valid_labels_in_worker", True) or manifest.get("test_labels_used", True):
        raise RuntimeError("capsule violates label boundary")
    if manifest.get("effective_threads") != WORKERS * THREADS:
        raise RuntimeError("capsule thread contract mismatch")
    if manifest.get("fit_targets_fit_only") is not True:
        raise RuntimeError("fit target provenance is not explicitly fit-only")
    if manifest.get("query_labels_present", False) or manifest.get("official_scores_present", False):
        raise RuntimeError("capsule manifest exposes query labels or official scores")
    source_hashes = manifest.get("source_hashes")
    if not isinstance(source_hashes, dict) or not source_hashes:
        raise RuntimeError("capsule source hash binding missing")
    if any(not isinstance(v, str) or len(v) != 64 for v in source_hashes.values()):
        raise RuntimeError("capsule source hash binding malformed")
    part_names = manifest.get("oof_partition_files")
    if not isinstance(part_names, list) or not part_names:
        raise RuntimeError("nested OOF partition file list missing")
    if any(Path(str(name)).is_absolute() or ".." in Path(str(name)).parts for name in part_names):
        raise RuntimeError("OOF partition path escapes capsule")
    missing_parts = [name for name in part_names if not (capsule / str(name)).is_file()]
    if missing_parts:
        raise RuntimeError("nested OOF partition files missing: " + ", ".join(missing_parts))
    outer_train = np.load(capsule / "outer_train_row_ids.npy", allow_pickle=False).astype(np.int64)
    held_parts = [np.load(capsule / str(name), allow_pickle=False).astype(np.int64) for name in part_names]
    validate_oof_partitions(outer_train, held_parts)
    fit_row_ids = np.load(capsule / "fit_row_ids.npy", allow_pickle=False).astype(np.int64)
    if not np.array_equal(np.sort(fit_row_ids), np.sort(outer_train)):
        raise RuntimeError("fit row ids do not match nested OOF outer-train ids")
    return {
        "manifest": manifest,
        "fit_tokens": np.load(capsule / "fit_tokens.npy", allow_pickle=False),
        "query_tokens": np.load(capsule / "query_tokens.npy", allow_pickle=False),
        "fit_parent": np.load(capsule / "fit_parent.npy", allow_pickle=False),
        "query_parent": np.load(capsule / "query_parent.npy", allow_pickle=False),
        "fit_targets": np.load(capsule / "fit_targets.npy", allow_pickle=False),
        "fit_row_ids": fit_row_ids,
    }


def _worker_fit(args):
    job, arch, tokens, parents, targets, query_tokens, query_parent, seed, steps, device_name, source_hashes = args
    torch.set_num_threads(THREADS)
    torch.manual_seed(seed)
    if torch.cuda.is_available() and str(device_name).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but CUDA is unavailable")
    values = torch.tensor(tokens[:, :, None], dtype=torch.float32, device=device)
    type_ids = torch.arange(tokens.shape[1], dtype=torch.long, device=device)
    parent_log = torch.tensor(np.log(np.maximum(parents, 1e-8)), dtype=torch.float32, device=device)
    truth = torch.tensor(np.log(np.maximum(targets, 1e-8)), dtype=torch.float32, device=device)
    qvalues = torch.tensor(query_tokens[:, :, None], dtype=torch.float32, device=device)
    qparent_log = torch.tensor(np.log(np.maximum(query_parent, 1e-8)), dtype=torch.float32, device=device)
    model = ParentRelativeDualHead(
        tokens.shape[1], d_model=arch["d_model"], pool=arch["pool"],
        head_style=arch["head_style"], token_norm=arch["token_norm"],
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.002)
    # Dream policy is deliberately finite and auditable: after each complete
    # segment it reads the actual loss/gradient state and directly chooses
    # deepen or stop for this architecture.  It is not a hidden-label reward
    # and cannot invent a score.  The cap and segment boundaries are frozen by
    # admission, so a decision is reproducible from the saved RNG/checkpoint.
    segment_count = 3
    segment_steps = max(1, int(np.ceil(int(steps) / segment_count)))
    curve, decisions = [], []
    previous = None
    stagnant = 0
    actual_steps = 0
    for segment in range(segment_count):
        segment_start = actual_steps
        segment_end = min(int(steps), segment_start + segment_steps)
        for step in range(segment_start, segment_end):
            opt.zero_grad(set_to_none=True)
            out = model(values, type_ids, parent_log)
            loss = torch.nn.functional.smooth_l1_loss(out, truth)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0))
            opt.step()
            actual_steps = step + 1
        current = float(loss.detach())
        improvement = None if previous is None else previous - current
        if improvement is not None and improvement <= 1e-6:
            stagnant += 1
        else:
            stagnant = 0
        action = "deepen" if segment < segment_count - 1 else "stop"
        if stagnant >= 2 and segment < segment_count - 1:
            action = "stop"
        decisions.append({"segment": segment, "start": segment_start, "end": actual_steps,
                          "loss": current, "improvement": improvement,
                          "grad_norm": grad_norm, "action": action})
        curve.append({"step": actual_steps - 1, "loss": current, "segment": segment})
        previous = current
        if action == "stop":
            break
    with torch.inference_mode():
        pred = torch.exp(model(qvalues, type_ids, qparent_log)).detach().cpu().numpy()
    Path(job).mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(), "optimizer": opt.state_dict(),
        "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
        "torch_cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        "python_rng": random.getstate(), "arch": arch, "seed": seed,
        "steps": steps, "actual_steps": actual_steps, "curve": curve,
        "segment_decisions": decisions, "policy": "loss_gradient_finite_segment_v1",
        "sampler": {"type": "full_batch", "state": None},
        "device": str(device), "source_hashes": source_hashes,
    }, Path(job) / "checkpoint.pt")
    np.save(Path(job) / "prediction.npy", pred)
    (Path(job) / "JOB.json").write_text(json.dumps({
        "schema": "ctes_dpsr_job_v1", "arch": arch, "seed": seed,
        "steps": steps, "actual_steps": actual_steps, "device": str(device), "threads": THREADS,
        "segment_decisions": decisions, "policy": "loss_gradient_finite_segment_v1",
        "source_hashes": source_hashes, "fit_targets_fit_only": True,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"job": str(job), "arch": arch, "pred": pred, "curve": curve,
            "segment_decisions": decisions, "actual_steps": actual_steps}


def _wmape(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.abs(pred - truth).sum(0) / np.maximum(np.abs(truth).sum(0), 1e-12)


def run(capsule: Path, out: Path, steps: int = 600, device: str = "cpu") -> dict:
    if int(steps) <= 0:
        raise ValueError("steps must be positive and frozen by admission")
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but CUDA is unavailable")
    cap = _load_capsule(capsule)
    fit_tokens = cap["fit_tokens"].astype(np.float32)
    query_tokens = cap["query_tokens"].astype(np.float32)
    fit_parent = cap["fit_parent"].astype(np.float64)
    query_parent = cap["query_parent"].astype(np.float64)
    fit_targets = cap["fit_targets"].astype(np.float64)
    manifest = cap["manifest"]
    if fit_tokens.ndim != 2 or query_tokens.ndim != 2 or fit_tokens.shape[1] != query_tokens.shape[1]:
        raise RuntimeError("token matrix shape mismatch")
    if fit_parent.shape != (len(fit_tokens), 2) or query_parent.shape != (len(query_tokens), 2):
        raise RuntimeError("parent matrix shape mismatch")
    if fit_targets.shape != (len(fit_tokens), 2) or not np.isfinite(fit_targets).all() or (fit_targets <= 0).any():
        raise RuntimeError("fit target matrix must be positive finite [rows,2]")
    if not np.isfinite(fit_tokens).all() or not np.isfinite(query_tokens).all():
        raise RuntimeError("nonfinite token values")
    if manifest.get("fit_oof_exact_cover") is not True:
        raise RuntimeError("fit OOF exact-cover gate missing")
    out.mkdir(parents=True, exist_ok=True)
    freeze = {
        "schema": "ctes_dpsr_freeze_v1", "source_sha256": sha(Path(__file__)),
        "model_source_sha256": sha(ROOT / "ctes_model.py"),
        "data_sha256": sha(DATA), "capsule_manifest_sha256": sha(capsule / "manifest.json"),
        "workers": WORKERS, "threads_per_worker": THREADS,
        "effective_threads": WORKERS * THREADS, "steps": int(steps),
        "test_labels_used": False, "official_feedback_used": False,
        "candidate_zip_created": False, "device": str(device),
        "architecture_count": len(ARCHES),
    }
    (out / "FREEZE.json").write_text(json.dumps(freeze, ensure_ascii=False, indent=2), encoding="utf-8")
    source_hashes = {
        "runner.py": sha(Path(__file__)), "ctes_model.py": sha(ROOT / "ctes_model.py"),
        "capsule_manifest.json": sha(capsule / "manifest.json"),
    }
    tasks = [(out / f"arch_{i:02d}", arch, fit_tokens, fit_parent,
              fit_targets, query_tokens, query_parent, 20261005 + i, steps, device, source_hashes)
             for i, arch in enumerate(ARCHES)]
    # CUDA workers must use spawn; Linux fork cannot re-initialize CUDA in a
    # child after the parent has touched the device.
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(_worker_fit, tasks))
    # The independent scorer owns query labels.  A deployment runner must pass
    # sealed truth here only after worker exit; this source never opens it.
    result = {
        "schema": "ctes_dpsr_result_v1", "status": "COMPLETED_RESEARCH_ONLY_NO_GATE",
        "architecture_rows": [{"arch": row["arch"], "job": row["job"], "curve": row["curve"],
                               "segment_decisions": row["segment_decisions"],
                               "actual_steps": row["actual_steps"]} for row in rows],
        "outer_scored": False, "candidate_zip_created": False, "official_score": None,
        "reflection": "Training runner completed only when a root-approved nested OOF capsule is supplied; outer scoring is a separate main-process action.",
        "freeze": freeze,
    }
    (out / "RESULT.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="run only with an admitted nested OOF capsule")
    parser.add_argument("--capsule", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "cuda:0"))
    args = parser.parse_args()
    if not args.run:
        raise SystemExit("inert by default; provide --run --capsule <admitted_capsule> --out <run_dir>")
    if args.capsule is None or args.out is None:
        raise SystemExit("--capsule and --out are required")
    print(json.dumps(run(args.capsule, args.out, args.steps, args.device), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
