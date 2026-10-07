from __future__ import annotations

"""Model-driven Dream -> GRPO -> train -> feedback loop.

This is a train-only architecture search capsule.  A categorical policy samples a
finite set of target coordinates, physical feature views, trunk topology and
bottleneck sizes.  Fresh predictors are trained for each sample.  The main
process scores inner validation predictions, updates the policy from group
relative gains, writes a reflection, and only then evaluates the frozen choice on
the outer fold.  Workers never receive outer-fold labels.
"""

import hashlib
import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

ROOT = Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\dream_self_grpo_v1")
DATA = Path(r"D:\AI+钢铁4\research\dual_oof5_v1\remote_package\dataset.npz")
PARENT = Path(r"D:\AI+钢铁4\research\dual_oof5_v1\remote_package\parents_w07")
SEED = 260927
WORKERS = 10
THREADS_PER_WORKER = 2
ROUNDS = 4
GROUP = 4
STEPS = 260


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)


def wmape(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.sum(np.abs(pred - y), axis=0) / np.maximum(np.sum(np.abs(y), axis=0), 1e-12)


def derived(x: np.ndarray) -> np.ndarray:
    e = 1e-6
    air, cold, hot, oxy, temp, coal, hum, gas, top, up, low, total, ratio, topavg, speed, throat, pig, quality, cons, fuel, coke, spout = x.T
    return np.column_stack([
        total / (np.abs(cold) + np.abs(hot) + e),
        oxy / (np.abs(air) + e),
        fuel / (np.abs(coal) + np.abs(coke) + e),
        temp * speed,
        quality / (np.abs(cons) + e),
        low / (np.abs(total) + e),
        up / (np.abs(total) + e),
        gas / (np.abs(coal) + e),
    ])


def cross_features(d: np.ndarray) -> np.ndarray:
    return np.column_stack([d[:, 0] * d[:, 5], d[:, 0] * d[:, 6], d[:, 1] * d[:, 3], d[:, 2] * d[:, 4]])


def build_features(x: np.ndarray, arch: dict[str, Any], stats: dict[str, np.ndarray] | None = None):
    # spout is treated as a categorical two-column input, not a differentiable numeric covariate.
    raw = np.asarray(x[:, :21], dtype=np.float32)
    spout = np.asarray((x[:, 21] > np.median(x[:, 21])).astype(np.float32))[:, None]
    spout_oh = np.column_stack([1.0 - spout[:, 0], spout[:, 0]]).astype(np.float32)
    parts = [raw]
    if arch["features"] in ("phys", "phys_cross"):
        d = derived(x).astype(np.float32)
        parts.append(d)
        if arch["features"] == "phys_cross":
            parts.append(cross_features(d).astype(np.float32))
    parts.append(spout_oh)
    z = np.column_stack(parts).astype(np.float32)
    if stats is None:
        mu = np.nanmedian(z, axis=0).astype(np.float32)
        mad = np.nanmedian(np.abs(z - mu), axis=0).astype(np.float32)
        scale = np.maximum(1.4826 * mad, 1e-4)
        stats = {"mu": mu, "scale": scale}
    z = np.nan_to_num((z - stats["mu"]) / stats["scale"], nan=0.0, posinf=8.0, neginf=-8.0)
    return np.clip(z, -8.0, 8.0).astype(np.float32), stats


def target_encode(y: np.ndarray, parent: np.ndarray, coord: str):
    eps = 1e-4
    ly = np.log(np.maximum(y, eps)).astype(np.float32)
    if coord == "level_contrast":
        return np.column_stack([0.5 * (ly[:, 0] + ly[:, 1]), ly[:, 1] - ly[:, 0]]).astype(np.float32)
    if coord == "du_dv":
        lp = np.log(np.maximum(parent, eps)).astype(np.float32)
        du = ly[:, 1] - lp[:, 1]
        dv = (ly[:, 0] - 0.35 * ly[:, 1]) - (lp[:, 0] - 0.35 * lp[:, 1])
        return np.column_stack([du, dv]).astype(np.float32)
    return ly


def target_decode(out: np.ndarray, parent: np.ndarray, coord: str) -> np.ndarray:
    if coord == "level_contrast":
        l, c = out[:, 0], out[:, 1]
        z = np.column_stack([l - 0.5 * c, l + 0.5 * c])
    elif coord == "du_dv":
        lp = np.log(np.maximum(parent, 1e-4))
        du, dv = out[:, 0], out[:, 1]
        z = np.column_stack([lp[:, 0] + dv + 0.35 * du, lp[:, 1] + du])
    else:
        z = out
    return np.exp(np.clip(z, -2.0, 8.0)).astype(np.float64)


class Predictor(nn.Module):
    def __init__(self, input_dim: int, arch: dict[str, Any]):
        super().__init__()
        b = int(arch["bottleneck"])
        if arch["trunk"] == "shared":
            self.body = nn.Sequential(nn.Linear(input_dim, 32), nn.SiLU(), nn.Linear(32, b), nn.SiLU())
            self.head = nn.Linear(b, 2)
            self.split = None
        else:
            self.body = nn.Sequential(nn.Linear(input_dim, 32), nn.SiLU())
            self.split = nn.ModuleList([nn.Sequential(nn.Linear(32, b), nn.SiLU(), nn.Linear(b, 1)) for _ in range(2)])
            self.head = None

    def forward(self, x):
        h = self.body(x)
        if self.head is not None:
            return self.head(h)
        return torch.cat([m(h) for m in self.split], dim=1)


ARCHES = []
for coord in ("level_contrast", "log_raw", "du_dv"):
    for features in ("raw", "phys", "phys_cross"):
        for trunk in ("shared", "split"):
            for bottleneck in (2, 4):
                ARCHES.append({"coord": coord, "features": features, "trunk": trunk, "bottleneck": bottleneck})


def train_worker(task: tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]):
    # Exactly two torch threads per worker. Ten workers are admitted by the parent = 20 CPU threads.
    torch.set_num_threads(THREADS_PER_WORKER)
    torch.set_num_interop_threads(1)
    aid, xfit, yfit, pfit, xval, pval, seed = task
    arch = ARCHES[aid]
    seed_all(seed)
    xf, stats = build_features(xfit, arch)
    xv, _ = build_features(xval, arch, stats)
    tfit = target_encode(yfit, pfit, arch["coord"])
    xt = torch.from_numpy(xf)
    yt = torch.from_numpy(tfit)
    model = Predictor(xf.shape[1], arch)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=2e-4)
    model.train()
    for step in range(STEPS):
        opt.zero_grad(set_to_none=True)
        out = model(xt)
        loss = torch.mean(torch.abs(out - yt)) + 0.04 * torch.mean((out - yt) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
    model.eval()
    with torch.no_grad():
        pred = target_decode(model(torch.from_numpy(xv)).numpy(), pval, arch["coord"])
    return {"arch_id": aid, "arch": arch, "pred": pred, "train_loss": float(loss.detach()), "feature_hash": hashlib.sha256(xf.tobytes()).hexdigest()}


def save_json(path: Path, obj: Any):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")


def sample_distinct(logits: torch.Tensor, group: int, generator: torch.Generator):
    probs = torch.softmax(logits.detach(), 0)
    ids = []
    for _ in range(group):
        # temperature-free categorical sample; if duplicate, draw again from a masked distribution.
        p = probs.clone()
        if ids:
            p[torch.tensor(ids)] = 0
        if float(p.sum()) <= 1e-12:
            break
        p = p / p.sum()
        ids.append(int(torch.multinomial(p, 1, generator=generator).item()))
    return ids


def policy_update(logits, opt, ids, old_lp, rewards):
    rr = torch.tensor(rewards, dtype=torch.float32)
    if len(rr) < 2 or float(rr.std(unbiased=False)) < 1e-8:
        return {"skipped": True, "reason": "zero_variance_group"}
    adv = (rr - rr.mean()) / (rr.std(unbiased=False) + 1e-8)
    lp = torch.log_softmax(logits, 0)[torch.tensor(ids)]
    old = torch.tensor(old_lp, dtype=torch.float32)
    ratio = torch.exp(lp - old)
    clipped = torch.clamp(ratio, 0.8, 1.2)
    loss_pg = -torch.minimum(ratio * adv, clipped * adv).mean()
    # Keep a weak reference to the uniform grammar so the policy can branch instead of collapsing.
    probs = torch.softmax(logits, 0)
    entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum()
    loss = loss_pg - 0.005 * entropy
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_([logits], 1.0)
    opt.step()
    return {"skipped": False, "loss": float(loss.detach()), "entropy": float(entropy.detach()), "advantages": adv.tolist(), "ratio": ratio.detach().tolist()}


def run_fold(dev: int, X: np.ndarray, y: np.ndarray):
    p = np.load(PARENT / f"dev{dev}" / "predictions.npz", allow_pickle=True)
    outer_train = p["train_idx"].astype(int)
    outer_valid = p["valid_idx"].astype(int)
    p_train = p["train_oof"].astype(float)
    p_outer = p["valid_pred"].astype(float)
    rng = np.random.default_rng(SEED + dev)
    perm = rng.permutation(len(outer_train))
    cut = int(0.80 * len(outer_train))
    fit_pos, val_pos = perm[:cut], perm[cut:]
    xfit, yfit, pfit = X[outer_train[fit_pos]], y[outer_train[fit_pos]], p_train[fit_pos]
    xval, yval, pval = X[outer_train[val_pos]], y[outer_train[val_pos]], p_train[val_pos]
    parent_inner = wmape(pval, yval)
    logits = torch.zeros(len(ARCHES), requires_grad=True)
    opt = torch.optim.Adam([logits], lr=0.18)
    rng_t = torch.Generator().manual_seed(SEED + 1000 + dev)
    records = []
    best = None
    bad_rounds = 0
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for rd in range(ROUNDS):
            ids = sample_distinct(logits, GROUP, rng_t)
            old_lp = torch.log_softmax(logits.detach(), 0)[torch.tensor(ids)].tolist()
            tasks = [(aid, xfit, yfit, pfit, xval, pval, SEED + dev * 10000 + rd * 100 + j) for j, aid in enumerate(ids)]
            outs = list(pool.map(train_worker, tasks))
            scored = []
            rewards = []
            for o in outs:
                met = wmape(o["pred"], yval)
                gain = parent_inner - met
                reward = float(np.min(gain) + 0.25 * np.mean(gain))
                item = {"arch_id": o["arch_id"], "arch": o["arch"], "wmape": met.tolist(), "gain": gain.tolist(), "reward": reward, "train_loss": o["train_loss"], "feature_hash": o["feature_hash"]}
                scored.append(item); rewards.append(reward)
                if best is None or reward > best["reward"]:
                    best = item
            upd = policy_update(logits, opt, ids, old_lp, rewards)
            positive = [bool(np.all(np.asarray(s["gain"]) > 0)) for s in scored]
            if not any(positive):
                bad_rounds += 1
            else:
                bad_rounds = 0
            decision = "deepen" if any(positive) else ("branch" if bad_rounds < 3 else "continue_with_new_grammar")
            rec = {"round": rd, "sampled_ids": ids, "old_logp": old_lp, "trials": scored, "policy_update": upd, "policy_probs": torch.softmax(logits.detach(), 0).tolist(), "decision": decision, "bad_rounds": bad_rounds}
            records.append(rec); save_json(ROOT / f"dev{dev}_round_{rd}.json", rec)
            if bad_rounds >= 4:
                break
    assert best is not None
    # Freeze the chosen recipe before reading outer labels in the main process.
    final_task = (best["arch_id"], X[outer_train], y[outer_train], p_train, X[outer_valid], p_outer, SEED + 70000 + dev)
    final = train_worker(final_task)
    outer_pred = final["pred"]
    outer_parent = wmape(p_outer, y[outer_valid])
    outer_met = wmape(outer_pred, y[outer_valid])
    gain = outer_parent - outer_met
    result = {"dev": dev, "inner_parent_wmape": parent_inner.tolist(), "selected": best, "outer_parent_wmape": outer_parent.tolist(), "outer_candidate_wmape": outer_met.tolist(), "outer_gain": gain.tolist(), "both_positive": bool(np.all(gain > 0)), "outer_labels_scored_in_main_only": True, "selection_rows": int(len(val_pos)), "train_rows": int(len(outer_train)), "decisions": [r["decision"] for r in records], "rounds": len(records)}
    save_json(ROOT / f"dev{dev}_RESULT.json", result)
    save_json(ROOT / f"dev{dev}_REFLECTION.json", {"schema": "model_self_dream_reflection_v1", "dev": dev, "decision": "deepen" if result["both_positive"] else "branch_or_stop", "why": "The policy sampled distinct structural recipes, received dual-target inner feedback, and updated categorical logits with clipped group-relative ratios. Outer labels were withheld from workers and scored only after recipe freeze in the main process.", "outer_gain": gain.tolist(), "remaining_uncertainty": "This is a local outer-fold research gate, not an official score."})
    return result


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    seed_all(SEED)
    data = np.load(DATA, allow_pickle=True)
    X, y = data["X"].astype(np.float64), data["y"].astype(np.float64)
    source = {"data": str(DATA), "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(), "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "official_feedback_used": False, "test_labels_used": False, "external_pretrained_used": False, "workers": WORKERS, "threads_per_worker": THREADS_PER_WORKER, "requested_threads": WORKERS * THREADS_PER_WORKER, "grammar_size": len(ARCHES), "seed": SEED, "rounds": ROUNDS, "group": GROUP, "steps": STEPS}
    save_json(ROOT / "FREEZE.json", source)
    results = [run_fold(d, X, y) for d in range(3)]
    all_dual = bool(all(r["both_positive"] for r in results))
    out = {"schema": "model_self_dream_grpo_v1", "status": "COMPLETED_DUAL_GATE" if all_dual else "COMPLETED_RESEARCH_ONLY_NO_GATE", "results": results, "all_three_dual_positive": all_dual, "candidate_zip_created": False, "source": source, "reflection": "The policy itself generated structural trials and chose the next round from measured dual-target gains. A failed fold is retained as evidence; no deployment package is emitted without all three outer folds improving both targets."}
    save_json(ROOT / "RESULT.json", out)
    save_json(ROOT / "REFLECTION.json", {"schema": "model_self_dream_aggregate_reflection_v1", "status": out["status"], "all_three_dual_positive": all_dual, "decisions": [r["decisions"] for r in results], "why_success_or_failure": "If the gate fails, the policy found training-side winners that did not transfer across sealed folds; that indicates representation instability rather than a reason to repeat the same grammar.", "next": "Only a fully positive gate can advance to full-fit export; otherwise create a genuinely new representation and preserve this negative result."})
    print(json.dumps({"status": out["status"], "all_three_dual_positive": all_dual, "outer_gain": [r["outer_gain"] for r in results]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
