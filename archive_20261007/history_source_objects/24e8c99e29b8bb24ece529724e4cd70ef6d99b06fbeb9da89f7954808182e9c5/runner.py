from __future__ import annotations

"""Independent nested OOF runner for the categorical graph branch.

This file is executable after a human/root protocol gate is written, but this
turn deliberately performs no training. Workers receive FIT rows with labels
and feature-only held rows. A scorer opens held labels only after a worker's
prediction and state hashes are sealed. The outer valid labels are therefore
never deserialized by a fit worker.

The structural grammar is fixed before training: 2 trunk modes x 3 feature
views x 2 categorical encodings x 2 pair-edge sets = 24 architectures. A
strategy policy may choose among these structures from inner dual-target gains;
it cannot alter seeds, widths, operators, optimizers, or budgets.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

import numpy as np
import torch
from torch import nn
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parent
DATA = Path(r"D:\AI+钢铁4\research\dual_oof5_v1\remote_package")
RUN = ROOT / "runner_runs"
SEED = 260927
WORKERS = 10
THREADS = 2
INNER_K = 5
UPDATES = 180
BATCH = 128
CHECKPOINTS = (0, 60, 120, 180)
MIN_GAIN = 1e-5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FEATURE_NAMES = (
    "air_volume", "cold_air_press", "hot_air_press", "oxygen", "hot_air_temp",
    "coal_rate", "humidity", "gas_rate", "furnace_top_press", "upper_press_diff",
    "lower_press_diff", "total_press_diff", "air_press_ratio", "furnace_top_temp_avg",
    "air_speed", "furnace_throat_temp", "pig", "all_quality", "consumption",
    "fuel_rate", "coke_rate",
)
PAIRS = tuple((i, j) for i in range(21) for j in range(i + 1, 21))
PAIR_SETS = (((5, 17),), ((5, 17), (10, 20)))
ARCHES = tuple((trunk, view, spout, edge_set) for trunk in ("shared", "split")
               for view in ("raw", "derived", "cross")
               for spout in ("onehot", "numeric") for edge_set in (0, 1))
ARCH_ID = {a: i for i, a in enumerate(ARCHES)}


def sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(path: str | Path, value: object) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def wmape(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.abs(pred - truth).sum(0) / np.abs(truth).sum(0)


def metric(pred: np.ndarray, truth: np.ndarray) -> dict[str, object]:
    w = wmape(pred, truth)
    return {"wmape": w.tolist(), "mae": np.abs(pred - truth).mean(0).tolist(),
            "local_score": float(100.0 - 50.0 * w.sum())}


def architecture_dict(arch: tuple[str, str, str, int]) -> dict[str, object]:
    return {"id": ARCH_ID[arch], "trunk": arch[0], "view": arch[1],
            "spout": arch[2], "edge_set": arch[3],
            "pairs": [list(x) for x in PAIR_SETS[arch[3]]]}


def fixed_gate(path: str | Path) -> dict[str, object]:
    gate = json.loads(Path(path).read_text(encoding="utf-8"))
    if gate.get("status") != "ROOT_APPROVED_GRPO_ARCHITECTURE_V1":
        raise RuntimeError("ROOT_GATE_REQUIRED: runner launch is not approved")
    for key in ("ready_sha256", "dataset_sha256", "source_sha256", "fold_scope", "label_boundary"):
        if not gate.get(key):
            raise RuntimeError(f"ROOT_GATE_REQUIRED: missing {key}")
    if gate.get("query_truth_absent_from_fit_worker") is not True:
        raise RuntimeError("ROOT_GATE_REQUIRED: query truth boundary not approved")
    return gate


def prep_fit(xfit: np.ndarray, xq: np.ndarray, view: str, spout: str):
    """Fit feature statistics on xfit and apply them to fit/query rows."""
    body, qbody = xfit[:, :21].astype(np.float32), xq[:, :21].astype(np.float32)
    mean = body.mean(0)
    scale = body.std(0)
    scale[scale < 1e-6] = 1.0
    b, qb = (body - mean) / scale, (qbody - mean) / scale
    if view == "raw":
        z, qz = b, qb
    elif view == "derived":
        def d(a):
            return np.column_stack((a[:, 0]-a[:, 1], a[:, 2]-a[:, 3], a[:, 5]-a[:, 6],
                                    a[:, 8]-a[:, 9], a[:, 10]-a[:, 11],
                                    a[:, 0]/(np.abs(a[:, 2])+1e-3), a[:, 4]/(np.abs(a[:, 7])+1e-3),
                                    a[:, 12]/(np.abs(a[:, 13])+1e-3)))
        z, qz = np.column_stack((b, d(b))), np.column_stack((qb, d(qb)))
    elif view == "cross":
        z = np.column_stack((b, *[b[:, i:i+1] * b[:, j:j+1]
                                   for i in (0, 3, 5, 7) for j in (1, 2, 8, 13)]))
        qz = np.column_stack((qb, *[qb[:, i:i+1] * qb[:, j:j+1]
                                    for i in (0, 3, 5, 7) for j in (1, 2, 8, 13)]))
    else:
        raise ValueError(view)
    cat, qcat = xfit[:, 21:22], xq[:, 21:22]
    if spout == "onehot":
        c = np.column_stack((cat == 1, cat == 2)).astype(np.float32)
        qc = np.column_stack((qcat == 1, qcat == 2)).astype(np.float32)
    elif spout == "numeric":
        c, qc = ((cat - 1.5) / .5).astype(np.float32), ((qcat - 1.5) / .5).astype(np.float32)
    else:
        raise ValueError(spout)
    return np.column_stack((z, c)), np.column_stack((qz, qc)), {"mean": mean, "scale": scale}


class Pair(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 20), nn.ReLU(), nn.Linear(20, 20),
                                 nn.ReLU(), nn.Linear(20, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class ArchitectureNet(nn.Module):
    def __init__(self, arch, dim, units):
        super().__init__()
        self.arch = arch
        self.register_buffer("units", units.float().clone())
        self.intercept = nn.Parameter(torch.zeros(2))
        self.spout_bias = nn.Parameter(torch.zeros(2, 2))
        self.cat_dim = 2 if arch[2] == "onehot" else 1
        if arch[0] == "shared":
            self.shared = nn.Sequential(nn.Linear(dim, 20), nn.ReLU(),
                                        nn.Linear(20, 20), nn.ReLU())
            self.head = nn.Linear(20, 2)
            self.left = self.right = None
        else:
            self.shared = None
            self.left = nn.Sequential(nn.Linear(dim, 20), nn.ReLU(),
                                      nn.Linear(20, 20), nn.ReLU(), nn.Linear(20, 1))
            self.right = nn.Sequential(nn.Linear(dim, 20), nn.ReLU(),
                                       nn.Linear(20, 20), nn.ReLU(), nn.Linear(20, 1))
            self.head = None
        self.pairs = nn.ModuleList([Pair() for _ in PAIR_SETS[arch[3]]])

    def forward(self, x):
        cat = x[:, -self.cat_dim:]
        if self.arch[0] == "shared":
            latent = self.head(self.shared(x))
        else:
            latent = torch.cat((self.left(x), self.right(x)), 1)
        if self.arch[2] == "onehot":
            latent = latent + cat @ self.spout_bias
        else:
            latent = latent + cat[:, :1] * self.spout_bias[0:1]
        # Pair modules are shared by both targets with fixed unit coefficient.
        for pair, (j, k) in zip(self.pairs, PAIR_SETS[self.arch[3]]):
            v = pair(x[:, [j, k]])
            latent = latent + v[:, None]
        out = latent.exp() * self.units
        if not bool(torch.isfinite(out).all()) or not bool((out > 0).all()):
            raise FloatingPointError("invalid positive output")
        return out


def save_checkpoint(path, model, optimizer, step, arch, fit_idx, seed):
    payload = {"schema": "grpo_architecture_checkpoint_v1", "step": step,
               "arch": architecture_dict(arch), "fit_idx": fit_idx.tolist(), "seed": seed,
               "model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
               "python_rng": random.getstate(), "device": str(next(model.parameters()).device)}
    if torch.cuda.is_available():
        payload["cuda_rng"] = torch.cuda.get_rng_state_all()
    torch.save(payload, path)


def train_worker(task):
    """Train one architecture on FIT and emit sealed feature-only prediction."""
    os.environ.update(OMP_NUM_THREADS=str(THREADS), MKL_NUM_THREADS=str(THREADS),
                      OPENBLAS_NUM_THREADS=str(THREADS))
    out = Path(str(task["out"]))
    out.mkdir(parents=True, exist_ok=True)
    try:
        arch = tuple(task["arch"])
        seed = int(task["seed"])
        device_name = str(task["device"])
        xfit = np.asarray(task["xfit"], np.float32)
        yfit = np.asarray(task["yfit"], np.float32)
        xq = np.asarray(task["xquery"], np.float32)
        fit_idx = np.asarray(task["fit_idx"], np.int64)
        query_idx = np.asarray(task["query_idx"], np.int64)
        np.savez_compressed(out/"INPUT.npz", xfit=xfit, yfit=yfit, xquery=xq,
                            fit_idx=fit_idx, query_idx=query_idx)
        torch.set_num_threads(THREADS)
        torch.set_num_interop_threads(THREADS)
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        a, q, stats = prep_fit(xfit, xq, arch[1], arch[2])
        units = torch.tensor(np.abs(yfit).mean(0), dtype=torch.float32)
        model = ArchitectureNet(arch, a.shape[1], units).to(device_name)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(.9, .999), weight_decay=0.)
        xa, ya = torch.tensor(a, device=device_name), torch.tensor(yfit, device=device_name)
        rng = torch.Generator(device="cpu").manual_seed(seed + 17)
        checkpoints = {}
        for step in range(UPDATES + 1):
            if step in CHECKPOINTS:
                ck = out / f"step{step:04d}.pt"
                save_checkpoint(ck, model, opt, step, arch, fit_idx, seed)
                checkpoints[str(step)] = sha(ck)
            if step == UPDATES:
                break
            idx = torch.randperm(len(xa), generator=rng)[:min(BATCH, len(xa))]
            pred = model(xa[idx])
            loss = ((pred-ya[idx]).abs()/model.units).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
        with torch.inference_mode():
            pred = model(torch.tensor(q, device=device_name)).detach().cpu().numpy()
        np.savez_compressed(out/"PREDICTION.npz", query_idx=query_idx, prediction=pred)
        seal = {"schema": "grpo_architecture_worker_seal_v1", "source_sha256": sha(__file__),
                "input_sha256": sha(out/"INPUT.npz"), "prediction_sha256": sha(out/"PREDICTION.npz"),
                "checkpoints": checkpoints, "query_truth_present": False, "fit_rows": len(xfit),
                "query_rows": len(xq), "arch": architecture_dict(arch), "seed": seed,
                "device": device_name, "threads": THREADS, "optimizer": {"name": "Adam",
                "lr": 1e-3, "betas": [.9, .999], "weight_decay": 0.0}, "updates": UPDATES,
                "batch": BATCH, "rng_saved_in_checkpoints": True}
        write(out/"SEAL.json", seal)
        return {"ok": True, "out": str(out), "seal": seal}
    except Exception as exc:
        write(out/"FAILED.json", {"schema": "grpo_architecture_worker_failed_v1",
                                  "ok": False, "error": repr(exc),
                                  "source_sha256": sha(__file__), "query_truth_present": False})
        return {"ok": False, "out": str(out), "error": repr(exc)}


def score_worker(task):
    """Attach held labels only after verifying worker prediction seal."""
    out = Path(str(task["out"]))
    labels = np.asarray(task["yquery"], np.float32)
    query_idx = np.asarray(task["query_idx"], np.int64)
    try:
        seal = json.loads((out/"SEAL.json").read_text(encoding="utf-8"))
        predz = np.load(out/"PREDICTION.npz", allow_pickle=False)
        if seal["prediction_sha256"] != sha(out/"PREDICTION.npz") or not np.array_equal(predz["query_idx"], query_idx):
            raise RuntimeError("prediction seal mismatch")
        result = {"schema": "grpo_architecture_score_v1", "ok": True,
                  "query_idx_sha256": hashlib.sha256(query_idx.tobytes()).hexdigest(),
                  "metric": metric(predz["prediction"], labels),
                  "labels_opened_after_seal": True, "prediction_sha256": seal["prediction_sha256"],
                  "labels_sha256": hashlib.sha256(labels.tobytes()).hexdigest()}
        write(out/"SCORE.json", result)
        return result
    except Exception as exc:
        write(out/"FAILED_SCORE.json", {"schema": "grpo_architecture_score_failed_v1",
                                        "ok": False, "error": repr(exc)})
        return {"ok": False, "error": repr(exc)}


def run_tasks(tasks):
    ctx = mp.get_context("spawn")
    results = []
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=ctx) as pool:
        fs = [pool.submit(train_worker, t) for t in tasks]
        for f in as_completed(fs):
            results.append(f.result())
    return results


def make_task(out, arch, xfit, yfit, xquery, fit_idx, query_idx, seed, device):
    return {"out": str(out), "arch": list(arch), "xfit": xfit, "yfit": yfit,
            "xquery": xquery, "fit_idx": fit_idx, "query_idx": query_idx,
            "seed": seed, "device": device}


def evaluate_inner_arch(arch, X, y, outer_train, splits, fold_root, device):
    tasks, score_inputs = [], []
    for k, (fit_pos, held_pos) in enumerate(splits):
        fit_idx, held_idx = outer_train[fit_pos], outer_train[held_pos]
        out = fold_root / f"inner_arch{ARCH_ID[arch]:02d}_fold{k}"
        tasks.append(make_task(out, arch, X[fit_idx], y[fit_idx], X[held_idx],
                               fit_idx, held_idx, SEED + ARCH_ID[arch]*101 + k, device))
        score_inputs.append((out, y[held_idx], held_idx))
    worker_results = run_tasks(tasks)
    scores = [score_worker({"out": str(out), "yquery": labels, "query_idx": idx})
              for out, labels, idx in score_inputs]
    if not all(bool(x.get("ok")) for x in worker_results + scores):
        raise RuntimeError(f"inner architecture {ARCH_ID[arch]} failed")
    wm = np.asarray([s["metric"]["wmape"] for s in scores], float)
    return {"arch": architecture_dict(arch), "fold_scores": scores,
            "mean_wmape": wm.mean(0).tolist(), "min_wmape": wm.min(0).tolist(),
            "worker_count": len(worker_results)}


def strategy_select(records, base):
    """Select only with dual inner feedback; one-target wins are rejected."""
    good = []
    for r in records:
        gain = base - np.asarray(r["mean_wmape"], float)
        r["gain_vs_control"] = gain.tolist()
        r["dual_positive"] = bool(np.all(gain >= MIN_GAIN))
        if r["dual_positive"]:
            good.append(r)
    if good:
        chosen = max(good, key=lambda r: float(np.sum(r["gain_vs_control"])))
    else:
        chosen = min(records, key=lambda r: float(np.sum(r["mean_wmape"])))
    return int(chosen["arch"]["id"]), {"chosen": chosen,
           "eligible_dual_positive_count": len(good),
           "policy_rule": "max_sum_gain among dual-positive; otherwise minimum mean WMAPE descriptive only"}


def run_outer(dev, X, y, splits_protocol, gate, device):
    fold_root = RUN / f"dev{dev}"
    fold_root.mkdir(parents=True, exist_ok=True)
    tr = np.asarray(splits_protocol[f"dev{dev}"]["train"], int)
    va = np.asarray(splits_protocol[f"dev{dev}"]["valid"], int)
    inner = list(KFold(INNER_K, shuffle=True, random_state=SEED).split(tr))
    write(fold_root/"INNER_SPLITS.json", {"seed": SEED,
          "folds": [{"fit": tr[a].tolist(), "held": tr[b].tolist()} for a,b in inner]})
    control = ("shared", "raw", "onehot", 0)
    records = [evaluate_inner_arch(a, X, y, tr, inner, fold_root, device) for a in ARCHES]
    base = np.asarray(next(r for r in records if r["arch"]["id"] == ARCH_ID[control])["mean_wmape"], float)
    chosen_id, decision = strategy_select(records, base)
    chosen = ARCHES[chosen_id]
    out = fold_root / f"outer_arch{chosen_id:02d}"
    task = make_task(out, chosen, X[tr], y[tr], X[va], tr, va, SEED + 50000 + dev, device)
    wr = run_tasks([task])[0]
    if not wr.get("ok"):
        raise RuntimeError("outer worker failed")
    score = score_worker({"out": str(out), "yquery": y[va], "query_idx": va})
    control_out = fold_root / "outer_control"
    ctask = make_task(control_out, control, X[tr], y[tr], X[va], tr, va,
                       SEED + 51000 + dev, device)
    cwr = run_tasks([ctask])[0]
    if not cwr.get("ok"):
        raise RuntimeError("outer control worker failed")
    cscore = score_worker({"out": str(control_out), "yquery": y[va], "query_idx": va})
    gain = np.asarray(cscore["metric"]["wmape"]) - np.asarray(score["metric"]["wmape"])
    result = {"dev": dev, "chosen": architecture_dict(chosen), "inner": records,
              "strategy": decision, "outer_candidate": score, "outer_control": cscore,
              "outer_gain_vs_control": gain.tolist(),
              "outer_dual_positive": bool(np.all(gain >= MIN_GAIN)),
              "outer_labels_after_seal": True, "device": device, "workers": WORKERS,
              "threads_per_worker": THREADS, "gate_ready_sha256": gate["ready_sha256"]}
    write(fold_root/"RESULT.json", result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root-gate", type=Path, default=ROOT/"ROOT_GATE_REQUIRED.json")
    ap.add_argument("--run-root", type=Path, default=RUN)
    args = ap.parse_args()
    started = time.time()
    args.run_root.mkdir(parents=True, exist_ok=True)
    try:
        gate = fixed_gate(args.root_gate)
        ds = np.load(DATA/"dataset.npz", allow_pickle=True)
        protocol = json.loads((DATA/"protocol.json").read_text(encoding="utf-8"))
        if sha(DATA/"dataset.npz") != protocol["dataset_sha256"]:
            raise RuntimeError("dataset hash mismatch")
        X, y = ds["X"].astype(np.float32), ds["y"].astype(np.float32)
        if X.shape != (2754,22) or y.shape != (2754,2) or not bool((y > 0).all()):
            raise RuntimeError("official train dimensions/positivity")
        write(args.run_root/"RUN_START.json", {"schema": "grpo_architecture_run_start_v1",
              "source_sha256": sha(__file__), "dataset_sha256": sha(DATA/"dataset.npz"),
              "protocol_sha256": sha(DATA/"protocol.json"), "device": DEVICE,
              "workers": WORKERS, "threads": THREADS, "arches": len(ARCHES),
              "updates": UPDATES, "started": time.time()})
        results = [run_outer(dev, X, y, protocol["splits"], gate, DEVICE) for dev in (0,1,2)]
        gains = np.asarray([r["outer_gain_vs_control"] for r in results], float)
        report = {"schema": "grpo_architecture_nested_outer_v1",
                  "status": "COMPLETED_LOCAL_OUTER", "folds": results,
                  "mean_gain": gains.mean(0).tolist(),
                  "all_three_dual_positive": bool(np.all(gains >= MIN_GAIN)),
                  "candidate_zip_created": False, "official_score": None,
                  "test_labels_used": False, "query_labels_used": False,
                  "source_sha256": sha(__file__), "elapsed_seconds": time.time()-started}
        write(args.run_root/"RESULT.json", report)
    except Exception as exc:
        write(args.run_root/"FAILED.json", {"schema": "grpo_architecture_run_failed_v1",
              "status": "FAILED", "error": repr(exc), "source_sha256": sha(__file__),
              "candidate_zip_created": False, "official_score": None,
              "elapsed_seconds": time.time()-started})
        raise


if __name__ == "__main__":
    main()
