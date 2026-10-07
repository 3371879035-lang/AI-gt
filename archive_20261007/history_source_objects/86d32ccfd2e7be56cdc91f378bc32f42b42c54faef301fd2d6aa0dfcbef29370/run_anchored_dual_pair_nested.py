from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DATASET = Path(r"D:\AI+钢铁3\research\cross_project_diagnosis_20261004\cj_om_v1\run_if_gated\remote_package\dataset.npz")
PROTOCOL = Path(r"D:\AI+钢铁3\research\cross_project_diagnosis_20261004\cj_om_v1\run_if_gated\remote_package\protocol.json")
PARENT_ROOT = Path(r"D:\AI+钢铁3\research\cross_project_diagnosis_20261004\cj_om_v1\run_if_gated\remote_package\parents_w07")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def metric(y, p):
    e = np.abs(p.astype(np.float64) - y.astype(np.float64))
    w = e.sum(0) / np.abs(y.astype(np.float64)).sum(0)
    return {"wmape_iron": float(w[0]), "wmape_time": float(w[1]),
            "mae_iron": float(e[:, 0].mean()), "mae_time": float(e[:, 1].mean()),
            "local_score": float(100.0 - 50.0 * w.sum())}


class Bank(nn.Module):
    def __init__(self, count=4, hidden=20):
        super().__init__()
        self.w1 = nn.Parameter(torch.empty(count, 2, hidden))
        self.b1 = nn.Parameter(torch.empty(count, hidden))
        self.w2 = nn.Parameter(torch.empty(count, hidden, hidden))
        self.b2 = nn.Parameter(torch.empty(count, hidden))
        self.w3 = nn.Parameter(torch.zeros(count, hidden, 2))
        self.b3 = nn.Parameter(torch.zeros(count, 2))
        nn.init.uniform_(self.w1, -2 ** -0.5, 2 ** -0.5)
        nn.init.uniform_(self.b1, -2 ** -0.5, 2 ** -0.5)
        nn.init.uniform_(self.w2, -hidden ** -0.5, hidden ** -0.5)
        nn.init.uniform_(self.b2, -hidden ** -0.5, hidden ** -0.5)

    def forward(self, x):
        x = torch.einsum("bmi,mio->bmo", x, self.w1) + self.b1
        x = torch.relu(x)
        x = torch.einsum("bmi,mio->bmo", x, self.w2) + self.b2
        x = torch.relu(x)
        return torch.einsum("bmi,mio->bmo", x, self.w3) + self.b3


class AnchoredDualPair(nn.Module):
    PAIRS = ((19, 17), (5, 17), (10, 20), (9, 20))

    def __init__(self, raw, units):
        super().__init__()
        raw = torch.as_tensor(raw, dtype=torch.float32)
        self.register_buffer("mean", raw[:, :21].mean(0))
        scale = raw[:, :21].std(0, unbiased=False)
        self.register_buffer("scale", torch.where(scale > 1e-8, scale, torch.ones_like(scale)))
        self.register_buffer("units", torch.as_tensor(units, dtype=torch.float32))
        self.register_buffer("pair_idx", torch.tensor(self.PAIRS, dtype=torch.int64))
        self.bank = Bank()

    def residual(self, raw):
        raw = torch.as_tensor(raw, dtype=torch.float32, device=self.mean.device)
        z = (raw[:, :21] - self.mean) / self.scale
        return self.bank(z[:, self.pair_idx]).sum(1) * self.units


def state_copy(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def main():
    torch.set_num_threads(int(os.environ.get("GAMI_THREADS", "4")))
    torch.use_deterministic_algorithms(True)
    ds = np.load(DATASET, allow_pickle=True)
    X = np.asarray(ds["X"], dtype=np.float32)
    y = np.asarray(ds["y"], dtype=np.float32)
    X[:, -1] -= 1.0
    ids = [str(v) for v in ds["ids"].tolist()]
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    report = {
        "schema": "anchored_dual_pair_nested_outer_v1",
        "status": "COMPLETED_LOCAL_CV",
        "source": {"dataset_sha256": sha(DATASET), "protocol_sha256": sha(PROTOCOL),
                   "recipe": "zero-init pair residual; inner 80/20 dual gate; checkpoints 0..500 every 50; seed742"},
        "folds": {}, "official_candidate": False,
    }
    for fold in ("dev0", "dev1", "dev2"):
        fold_no = int(fold[-1])
        train_idx = np.asarray(protocol["splits"][fold]["train"], dtype=np.int64)
        valid_idx = np.asarray(protocol["splits"][fold]["valid"], dtype=np.int64)
        parent = np.load(PARENT_ROOT / fold / "predictions.npz", allow_pickle=True)
        assert np.array_equal(train_idx, parent["train_idx"]) and np.array_equal(valid_idx, parent["valid_idx"])
        base_train = parent["train_oof"].astype(np.float32)
        base_valid = parent["valid_pred"].astype(np.float32)
        # Deterministic inner holdout, disjoint from outer valid and never used to select from outer labels.
        perm = np.random.default_rng(742 + int(fold[-1])).permutation(len(train_idx))
        cut = int(round(0.8 * len(train_idx)))
        fit_pos, inner_pos = perm[:cut], perm[cut:]
        fit_rows, inner_rows = train_idx[fit_pos], train_idx[inner_pos]
        units = np.abs(y[fit_rows]).mean(0).astype(np.float32)
        # Freeze model initialization separately from the batch sampler.  Without this
        # global seed, Bank's hidden weights depended on process history.
        torch.manual_seed(742 + fold_no)
        model = AnchoredDualPair(X[fit_rows], units)
        opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0, foreach=False, fused=False)
        gen = torch.Generator(device="cpu").manual_seed(742 + fold_no)
        base_inner = base_train[inner_pos]
        base_inner_metric = metric(y[inner_rows], base_inner)
        candidates = [{"step": 0, "gain_iron": 0.0, "gain_time": 0.0, "metric": base_inner_metric, "state": state_copy(model)}]
        events = []
        start = time.time()
        model.train()
        for step in range(1, 501):
            idx = torch.randint(len(fit_rows), (128,), generator=gen)
            xb = torch.from_numpy(X[fit_rows[idx.numpy()]])
            bb = torch.from_numpy(base_train[fit_pos[idx.numpy()]])
            yb = torch.from_numpy(y[fit_rows[idx.numpy()]])
            pred = bb + model.residual(xb)
            loss = ((pred - yb).abs() / model.units).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if step % 50 == 0:
                model.eval()
                with torch.inference_mode():
                    p_inner = base_inner + model.residual(torch.from_numpy(X[inner_rows])).numpy()
                mm = metric(y[inner_rows], p_inner)
                gi = base_inner_metric["wmape_iron"] - mm["wmape_iron"]
                gt = base_inner_metric["wmape_time"] - mm["wmape_time"]
                candidates.append({"step": step, "gain_iron": float(gi), "gain_time": float(gt), "metric": mm, "state": state_copy(model) if gi > 0 and gt > 0 else None})
                events.append({"step": step, "loss": float(loss.detach()), "gradient_norm": float(norm), "inner_gain_iron": float(gi), "inner_gain_time": float(gt)})
                model.train()
        good = [c for c in candidates if c["gain_iron"] > 0 and c["gain_time"] > 0]
        if good:
            chosen = max(good, key=lambda c: c["gain_iron"] + c["gain_time"])
            model.load_state_dict(chosen["state"])
        else:
            chosen = candidates[0]
            model.load_state_dict(chosen["state"])
        model.eval()
        with torch.inference_mode():
            pred_valid = base_valid + model.residual(torch.from_numpy(X[valid_idx])).numpy()
            pred_train = base_train + model.residual(torch.from_numpy(X[train_idx])).numpy()
        out = ROOT / "anchored_dual_pair_nested" / fold
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "seed": 742, "fold": fold, "chosen_step": chosen["step"]}, out / "checkpoint.pt")
        torch.save({"ids": [ids[int(i)] for i in valid_idx], "pred": torch.from_numpy(pred_valid)}, out / "valid_prediction.pt")
        write(out / "EVENTS.json", events)
        base_m = metric(y[valid_idx], base_valid)
        cand_m = metric(y[valid_idx], pred_valid)
        report["folds"][fold] = {
            "train_rows": len(train_idx), "inner_rows": len(inner_rows), "valid_rows": len(valid_idx),
            "base": base_m, "candidate": cand_m,
            "gain_iron": base_m["wmape_iron"] - cand_m["wmape_iron"],
            "gain_time": base_m["wmape_time"] - cand_m["wmape_time"],
            "inner_base": base_inner_metric, "chosen_step": int(chosen["step"]),
            "chosen_inner_gain_iron": float(chosen["gain_iron"]), "chosen_inner_gain_time": float(chosen["gain_time"]),
            "train_fit_metric": metric(y[train_idx], pred_train), "events": events,
            "checkpoint_sha256": sha(out / "checkpoint.pt"), "prediction_sha256": sha(out / "valid_prediction.pt"),
            "outer_labels_used_after_prediction_seal": True, "elapsed_seconds": time.time() - start,
        }
    rows = [report["folds"][f] for f in ("dev0", "dev1", "dev2")]
    report["all_folds_both_positive"] = all(r["gain_iron"] > 0 and r["gain_time"] > 0 for r in rows)
    report["mean_gain_iron"] = float(np.mean([r["gain_iron"] for r in rows]))
    report["mean_gain_time"] = float(np.mean([r["gain_time"] for r in rows]))
    report["warning"] = "Local row-excluded nested inner-gated test against W07 parent OOF predictions; not E235/T2 deployment and not an official candidate."
    write(ROOT / "ANCHORED_DUAL_PAIR_NESTED_RESULTS.json", report)
    print(json.dumps({k: report[k] for k in ("all_folds_both_positive", "mean_gain_iron", "mean_gain_time", "warning")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
