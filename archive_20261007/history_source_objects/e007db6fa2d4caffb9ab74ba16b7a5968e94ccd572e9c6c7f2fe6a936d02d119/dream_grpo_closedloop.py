from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
DATA = Path(r"D:\AI+钢铁4\research\dual_oof5_v1\remote_package\dataset.npz")
PARENT = Path(r"D:\AI+钢铁4\research\dual_oof5_v1\remote_package\parents_w07")
SEED = 20261005
TORCH_THREADS = 2
MAX_WORKERS = 10  # 10 x 2 = 20 CPU threads, as authorised by the user.

# New typed Dream grammar. The old line had raw/derived/cross x shared/split.
# Here the policy chooses two view transforms, a cross-view operator, a target
# coupling operator, and a bottleneck width. Width is a structural choice, not
# a sweep: only values in this frozen grammar can be sampled.
VIEW_A = ("a_raw", "a_centered_ratio", "a_log_ratio")
VIEW_B = ("b_raw", "b_centered_ratio", "b_log_ratio")
FUSION = ("concat", "film", "lowrank_bilinear")
COUPLING = ("independent_heads", "orthogonal_latent", "cross_target_lowrank")
BOTTLENECK = (12, 20, 32)


def wmape(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.abs(pred - y).sum(axis=0) / np.maximum(np.abs(y).sum(axis=0), 1e-12)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _views(x: np.ndarray, train_x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Create two fixed physical views using train-only statistics."""
    x = np.asarray(x, np.float32)
    tx = np.asarray(train_x, np.float32)
    body, cat = x[:, :-1], x[:, -1:]
    t_body = tx[:, :-1]
    mu = t_body.mean(0, keepdims=True)
    sd = t_body.std(0, keepdims=True) + 1e-5
    z = (body - mu) / sd
    # A: material/energy columns; B: pressure/thermal columns.
    ia = np.array([0, 3, 5, 7, 10, 12, 14, 16, 18], dtype=int)
    ib = np.array([1, 2, 4, 6, 8, 9, 11, 13, 15, 17, 19, 20], dtype=int)
    a = z[:, ia]
    b = z[:, ib]
    eps = 1e-3
    # Fixed, typed augmentations. The policy chooses which view transform to
    # retain; it never invents executable code or reads a target.
    ar = np.c_[a, a[:, 0:1] - a[:, 1:2], a[:, 2:3] - a[:, 3:4],
               a[:, 4:5] / (np.abs(a[:, 5:6]) + eps)]
    br = np.c_[b, b[:, 0:1] - b[:, 1:2], b[:, 4:5] - b[:, 5:6],
               b[:, 7:8] / (np.abs(b[:, 8:9]) + eps)]
    al = np.sign(a) * np.log1p(np.abs(a))
    bl = np.sign(b) * np.log1p(np.abs(b))
    # Carry spout only as a categorical indicator; no target-derived feature.
    one = np.c_[(cat == 1).astype(np.float32), (cat == 2).astype(np.float32)]
    return np.c_[a, one], np.c_[b, one], np.c_[ar, one], np.c_[br, one], np.c_[al, one], np.c_[bl, one]


def make_inputs(x: np.ndarray, train_x: np.ndarray, proposal: Dict) -> Tuple[np.ndarray, np.ndarray]:
    allv = _views(x, train_x)
    # (a,b,ar,br,al,bl)
    amap = {"a_raw": 0, "a_centered_ratio": 2, "a_log_ratio": 4}
    bmap = {"b_raw": 1, "b_centered_ratio": 3, "b_log_ratio": 5}
    return allv[amap[proposal["view_a"]]], allv[bmap[proposal["view_b"]]]


class DreamDualNet(nn.Module):
    def __init__(self, da: int, db: int, proposal: Dict):
        super().__init__()
        h = int(proposal["bottleneck"])
        self.fusion = proposal["fusion"]
        self.coupling = proposal["coupling"]
        self.a = nn.Sequential(nn.Linear(da, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        self.b = nn.Sequential(nn.Linear(db, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        if self.fusion == "concat":
            fdim = 2 * h
        elif self.fusion == "film":
            self.film = nn.Linear(h, 2 * h)
            fdim = h
        else:
            self.left = nn.Linear(h, h, bias=False)
            self.right = nn.Linear(h, h, bias=False)
            fdim = h
        if self.coupling == "orthogonal_latent":
            self.head = nn.Linear(fdim, 2)
        elif self.coupling == "cross_target_lowrank":
            self.head = nn.Linear(fdim, 2)
            self.cross = nn.Linear(2, 2, bias=False)
        else:
            self.head = nn.Linear(fdim, 2)

    def forward(self, xa: torch.Tensor, xb: torch.Tensor) -> torch.Tensor:
        qa, qb = self.a(xa), self.b(xb)
        if self.fusion == "concat":
            q = torch.cat([qa, qb], 1)
        elif self.fusion == "film":
            gamma, beta = self.film(qa).chunk(2, 1)
            q = qb * (1.0 + 0.1 * torch.tanh(gamma)) + 0.1 * torch.tanh(beta)
        else:
            q = self.left(qa) * self.right(qb)
        out = self.head(q)
        if self.coupling == "orthogonal_latent":
            out = torch.stack([out[:, 0] - 0.35 * out[:, 1], out[:, 1]], 1)
        elif self.coupling == "cross_target_lowrank":
            out = out + 0.1 * self.cross(torch.tanh(out))
        return out


def fit_trial(args):
    proposal, xtr, ytr, xv, yv, seed, steps = args
    torch.set_num_threads(TORCH_THREADS)
    # Inter-op threads are process-global and Windows spawn may initialise
    # them before this worker starts; setting them here can raise after the
    # first task.  The per-worker intra-op cap above is the resource contract.
    torch.manual_seed(int(seed)); np.random.seed(int(seed)); random.seed(int(seed))
    xa, xb = make_inputs(xtr, xtr, proposal)
    va, vb = make_inputs(xv, xtr, proposal)
    model = DreamDualNet(xa.shape[1], xb.shape[1], proposal)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-3)
    txa, txb = torch.tensor(xa), torch.tensor(xb)
    log_y = np.log(np.maximum(ytr, 1e-6)).astype(np.float32)
    # Centre/scale targets using outer-train rows only. Without this fixed
    # normalization Adam spends the short structural-search budget fitting the
    # two log offsets and the 20-thread loop falsely looks like underfitting.
    ymu = log_y.mean(0, keepdims=True); ysd = log_y.std(0, keepdims=True) + 1e-5
    ty = torch.tensor(((log_y - ymu) / ysd).astype(np.float32))
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        q = model(txa, txb)
        # Dual target loss plus a bounded synchronisation term. The second term
        # is target coupling, not a test/official reward.
        loss = ((q - ty) ** 2).mean() + 0.04 * (q[:, 0].mean() - 0.35 * q[:, 1].mean()) ** 2
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
    with torch.inference_mode():
        pred = np.exp(model(torch.tensor(va), torch.tensor(vb)).numpy() * ysd + ymu)
    met = None if yv is None else wmape(pred, yv)
    return {"proposal": proposal, "wmape": None if met is None else met.tolist(), "pred": pred}


def outer_worker(args):
    # Outer labels stay in the main process.  The worker receives only the
    # training fold labels and outer features, then returns predictions.
    d, j, proposal, xa, ya, xb, seed, steps = args
    out = fit_trial((proposal, xa, ya, xb, None, seed, steps))
    return {"dev": d, "seed": j, "pred": out["pred"]}


def proposal_space() -> List[Dict]:
    return [{"view_a": a, "view_b": b, "fusion": f, "coupling": c, "bottleneck": h}
            for a in VIEW_A for b in VIEW_B for f in FUSION for c in COUPLING for h in BOTTLENECK]


class DreamPolicy(nn.Module):
    def __init__(self, n: int):
        super().__init__()
        # Factorized logits let feedback branch in one dimension while retaining
        # probability mass for unexplored typed combinations.
        self.logits = nn.Parameter(torch.zeros(n))

    def sample(self, n: int, temperature: float, generator: torch.Generator, forbidden: Iterable[int]):
        logits = self.logits / max(float(temperature), 0.25)
        if forbidden:
            logits = logits.clone(); logits[list(forbidden)] = -torch.inf
        dist = torch.distributions.Categorical(logits=logits)
        acts = dist.sample((int(n),), generator=generator) if hasattr(dist, "sample") else dist.sample((int(n),))
        return acts, dist.log_prob(acts)


def feedback_decision(records: List[Dict], failed_segments: int) -> Dict:
    gains = np.asarray([r["gain"] for r in records], dtype=float)
    # A segment is a success only when both targets improve; one-target wins are
    # treated as a branch signal, never as a deployment pass.
    dual = bool(len(gains) and np.all(gains > 1e-5, axis=1).any())
    best = gains[np.argmax(np.min(gains, axis=1))] if len(gains) else np.zeros(2)
    if dual:
        return {"decision": "deepen", "temperature": 0.55, "forbid": [], "next_steps": 260, "best_gain": best.tolist()}
    if failed_segments >= 4:
        return {"decision": "stop", "temperature": 1.0, "forbid": [], "next_steps": 0, "best_gain": best.tolist()}
    # After a miss, force an architectural branch and increase exploration.
    seen = [int(r["action"]) for r in records]
    return {"decision": "branch", "temperature": 1.25, "forbid": seen, "next_steps": 180, "best_gain": best.tolist()}


def sealed_outer_check(proposal: Dict, x: np.ndarray, y: np.ndarray, steps: int) -> List[Dict]:
    """Evaluate a frozen proposal on the three W07 research capsules.

    This is deliberately after policy freeze. Four independent seeds are fit
    per fold and averaged; the outer labels are never sent to the policy. W07
    is only a research reference, so even a pass cannot authorize a ZIP.
    """
    tasks = []
    for d in range(3):
        p = np.load(PARENT / f"dev{d}" / "predictions.npz", allow_pickle=True)
        ti = p["train_idx"].astype(int); vi = p["valid_idx"].astype(int)
        for j in range(4):
            tasks.append((d, j, proposal, x[ti], y[ti], x[vi], SEED + 8000 + d * 100 + j, steps))

    with ProcessPoolExecutor(max_workers=min(MAX_WORKERS, len(tasks))) as pool:
        raw = list(pool.map(outer_worker, tasks))
    outs: List[Dict] = []
    for d in range(3):
        p = np.load(PARENT / f"dev{d}" / "predictions.npz", allow_pickle=True)
        vi = p["valid_idx"].astype(int); base = wmape(p["valid_pred"].astype(float), y[vi])
        pp = np.stack([q["pred"] for q in raw if q["dev"] == d], 0).mean(0)
        cand = wmape(pp, y[vi]); gain = base - cand
        outs.append({"dev": d, "wmape_parent": base.tolist(), "wmape_candidate": cand.tolist(), "gain_vs_parent": gain.tolist(), "both_positive": bool(np.all(gain > 1e-5))})
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--outer-mini", action="store_true", help="run 3 sealed train-fold checks after policy freeze")
    ap.add_argument("--segments", type=int, default=12)
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    args = ap.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    z = np.load(DATA, allow_pickle=True); x = z["X"].astype(np.float32); y = z["y"].astype(np.float32)
    rng = np.random.default_rng(SEED)
    # Fixed train-only selection split. Outer capsules are read only after the
    # policy loop has frozen and are never used as policy rewards.
    idx = rng.permutation(len(x)); cut = int(0.8 * len(x)); tr, va = idx[:cut], idx[cut:]
    props = proposal_space(); policy = DreamPolicy(len(props)); opt = torch.optim.Adam(policy.parameters(), lr=0.06)
    forbidden: List[int] = []; temperature = 1.0; failed = 0; timeline = []; all_trials = []
    segments = 1 if args.smoke else int(args.segments)
    steps = 50 if args.smoke else 180
    workers = 1 if args.smoke else int(args.workers)
    for seg in range(segments):
        gen = torch.Generator().manual_seed(SEED + seg * 101)
        # sample without replacement where possible, keeping a true group for GRPO
        logits = policy.logits.detach().clone() / max(temperature, 0.25)
        if forbidden: logits[forbidden] = -torch.inf
        acts = torch.multinomial(torch.softmax(logits, 0), num_samples=min(4, len(props)), replacement=False, generator=gen)
        old_lp = torch.log_softmax(logits, 0)[acts].detach()
        task = [(props[int(a)], x[tr], y[tr], x[va], y[va], SEED + seg * 1000 + j, steps) for j, a in enumerate(acts.tolist())]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            trials = list(pool.map(fit_trial, task))
        # dual reward is parent-free during search; parent comparison occurs only
        # in a sealed outer check after policy freeze.
        rewards = torch.tensor([-float(np.mean(t["wmape"])) for t in trials], dtype=torch.float32)
        adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)
        lp = torch.log_softmax(policy.logits / max(temperature, 0.25), 0)[acts]
        ratio = torch.exp(lp - old_lp); clip = ratio.clamp(0.8, 1.2)
        loss = -(torch.minimum(ratio * adv.detach(), clip * adv.detach())).mean()
        loss = loss - 0.003 * torch.distributions.Categorical(logits=policy.logits).entropy()
        opt.zero_grad(); loss.backward(); opt.step()
        for a, t, r in zip(acts.tolist(), trials, rewards.tolist()):
            t["action"] = int(a); t["reward"] = float(r); t.pop("pred", None)
            # No parent is needed for policy training, so gain here is a
            # train-only cross-target improvement relative to group median.
            med = np.median([q["wmape"] for q in trials], axis=0)
            t["gain"] = (med - np.asarray(t["wmape"])).tolist()
        seg_ref = feedback_decision(trials, failed)
        if seg_ref["decision"] in ("branch", "stop"): failed += 1
        forbidden = sorted(set(forbidden).union(seg_ref["forbid"]))
        temperature = float(seg_ref["temperature"]); steps = int(seg_ref["next_steps"] or steps)
        rec = {"segment": seg, "actions": acts.tolist(), "old_logp": old_lp.tolist(), "rewards": rewards.tolist(), "advantages": adv.tolist(), "loss": float(loss.detach()), "trials": trials, "reflection": seg_ref, "policy_hash": hashlib.sha256(policy.logits.detach().numpy().tobytes()).hexdigest()}
        timeline.append(rec); all_trials.extend(trials)
        (ROOT / f"segment_{seg}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        if seg_ref["decision"] == "stop": break
    # Seal policy before any outer comparison. This block is deliberately a
    # no-ZIP research gate; the W07 capsule is a reference only.
    best = int(torch.argmax(policy.logits).item()); best_prop = props[best]
    outer = []
    if args.outer_mini:
        outer = sealed_outer_check(best_prop, x, y, 50 if args.smoke else 180)
        (ROOT / "OUTER_MINI.json").write_text(json.dumps(outer, ensure_ascii=False, indent=2), encoding="utf-8")
    gate = ("PASSED_RESEARCH_ONLY" if outer and all(q["both_positive"] for q in outer)
            else "FAILED_RESEARCH_ONLY" if outer else "NOT_RUN_POLICY_MUST_BE_SEALED_FIRST")
    result = {"schema": "model_self_dream_grpo_closedloop_v1", "status": "SMOKE_COMPLETED" if args.smoke else "COMPLETED_TRAIN_ONLY_SEARCH", "segments": len(timeline), "failed_segments": failed, "selected_action": best, "selected_proposal": best_prop, "timeline": timeline, "grammar_size": len(props), "cpu_layout": {"workers": workers, "threads_per_worker": TORCH_THREADS, "effective_threads": workers * TORCH_THREADS}, "official_feedback_used": False, "test_labels_used": False, "historical_test_predictions_used": False, "external_pretrained_used": False, "candidate_zip_created": False, "parent_outer_gate": "NOT_RUN_POLICY_MUST_BE_SEALED_FIRST", "source_hash": sha256_file(Path(__file__))}
    result["parent_outer_gate"] = gate; result["outer"] = outer
    (ROOT / "RESULT.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "CONTROL_STATE.json").write_text(json.dumps({"status": result["status"], "next_decision": timeline[-1]["reflection"] if timeline else None, "policy_frozen": True, "failed_segments": failed}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "selected_proposal": best_prop, "failed_segments": failed, "segments": len(timeline)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
