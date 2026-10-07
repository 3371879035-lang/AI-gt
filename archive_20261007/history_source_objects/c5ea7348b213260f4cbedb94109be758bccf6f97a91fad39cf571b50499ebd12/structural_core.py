"""Structural interaction candidate for the Dream-RSI replay loop (v20).

This module is deliberately a separate mechanism from the v19 gated projection:
it learns a bank of raw-feature interactions, hardens the top pairs, throws away
the supernet, and trains a fresh dual-head residual model.  Every statistic and
every architecture decision is fit-only.  The parent prediction is an input,
never a target-derived feature, and the zero-initialized heads preserve parent
identity at initialization.
"""
from __future__ import annotations
import copy, hashlib, json, random
from pathlib import Path
from typing import Any
import numpy as np

PAIR_SCALE = 0.035
MAX_PAIRS = 6

def canon(x: Any) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

def spec_id(spec: dict) -> str:
    return hashlib.sha256(canon(spec).encode()).hexdigest()

def fit_stats(x: np.ndarray) -> dict:
    x = np.asarray(x, np.float64)
    lo, hi = np.quantile(x, [0.005, 0.995], axis=0)
    z = np.clip(np.nan_to_num(x), lo, hi)
    return {"lo": lo.tolist(), "hi": hi.tolist(), "mu": z.mean(0).tolist(),
            "sd": np.maximum(z.std(0), 1e-5).tolist()}

def transform(x: np.ndarray, s: dict) -> np.ndarray:
    x = np.asarray(x, np.float64)
    z = np.clip(np.nan_to_num(x), np.asarray(s["lo"]), np.asarray(s["hi"]))
    return ((z - np.asarray(s["mu"])) / np.asarray(s["sd"])).astype(np.float32)

def pair_list(n: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(n) for j in range(i + 1, n)]

def pair_bank(x, pairs):
    # x is already fit-only standardized.  Clip products to prevent one
    # extreme observation from determining the architecture gates.
    import torch
    ii = torch.as_tensor([p[0] for p in pairs], device=x.device)
    jj = torch.as_tensor([p[1] for p in pairs], device=x.device)
    return torch.clamp(x[:, ii] * x[:, jj], -9.0, 9.0)

def _rng_state():
    import torch
    return {"torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(), "python": random.getstate()}

def wmape_torch(pred, target):
    import torch
    den = torch.clamp(torch.abs(target).sum(0), min=1e-6)
    return torch.abs(pred - target).sum(0) / den

def model_factory(spec: dict, n_inputs: int, pairs: list[tuple[int, int]],
                  selected: list[int] | None = None, device="cpu"):
    import torch
    from torch import nn
    width = int(spec.get("head_width", 64))
    cands = list(range(len(pairs)))
    selected = cands if selected is None else list(selected)
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.pair_alpha = nn.Parameter(torch.zeros(len(pairs)))
            # Use raw standardized inputs and a non-linear interaction bank.
            d = n_inputs + len(selected)
            self.trunk = nn.Sequential(nn.Linear(d, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
            self.head_iron = nn.Linear(width, 1)
            self.head_time = nn.Linear(width, 1)
            nn.init.zeros_(self.head_iron.weight); nn.init.zeros_(self.head_iron.bias)
            nn.init.zeros_(self.head_time.weight); nn.init.zeros_(self.head_time.bias)
        def forward(self, x, hard=False):
            q = pair_bank(x, pairs)
            gate = torch.sigmoid(self.pair_alpha)
            if hard:
                mask = torch.zeros_like(gate); mask[selected] = 1.0
                gate = gate * mask
            # pair gates are applied before the MLP; only selected columns are
            # materialized, so the fresh hard graph has a genuinely smaller
            # input topology than the supernet.
            sel = torch.as_tensor(selected, dtype=torch.long, device=x.device)
            z = torch.cat([x, q[:, sel] * gate[sel]], dim=1)
            h = self.trunk(z)
            return torch.cat([self.head_iron(h), self.head_time(h)], dim=1)
    return Net().to(device)

def _train(net, opt, x, parent_log, target, steps, scale, hard=False, stats=None):
    import torch
    curve=[]; net.train()
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        delta = scale * torch.tanh(net(x, hard))
        pred = torch.exp(torch.clamp(parent_log + delta, -3.0, 8.0))
        loss = wmape_torch(pred, target).mean()
        loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0); opt.step()
        curve.append(float(loss.detach().cpu()))
    return curve

def train_candidate(spec, xtr, ytr, parent_tr, xhold, parent_hold, seed, out_dir,
                    steps_a=100, steps_b=80, steps_hard=180):
    """Train one candidate using A/B architecture selection and fresh hard fit."""
    import torch
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2); np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = len(xtr); perm = np.random.default_rng(seed).permutation(n); cut = max(1, n//2)
    ia, ib = perm[:cut], perm[cut:]
    st = fit_stats(xtr[ia]); A = torch.tensor(transform(xtr[ia], st), dtype=torch.float32, device=dev)
    B = torch.tensor(transform(xtr[ib], st), dtype=torch.float32, device=dev)
    H = torch.tensor(transform(xhold, st), dtype=torch.float32, device=dev)
    ya = torch.tensor(ytr[ia], dtype=torch.float32, device=dev); yb = torch.tensor(ytr[ib], dtype=torch.float32, device=dev)
    pa = torch.tensor(np.log(np.maximum(parent_tr[ia], 1e-5)), dtype=torch.float32, device=dev)
    pb = torch.tensor(np.log(np.maximum(parent_tr[ib], 1e-5)), dtype=torch.float32, device=dev)
    ph = torch.tensor(np.log(np.maximum(parent_hold, 1e-5)), dtype=torch.float32, device=dev)
    pairs = pair_list(A.shape[1]); top_k = min(int(spec.get("pair_top_k", MAX_PAIRS)), len(pairs)); scale = float(spec.get("pair_scale", PAIR_SCALE))
    supernet = model_factory(spec, A.shape[1], pairs, device=dev)
    # Architecture phase A fits prediction heads/trunk while gates are fixed;
    # phase B only updates pair gates against a disjoint fit-only split.
    supernet.pair_alpha.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in supernet.parameters() if p is not supernet.pair_alpha], lr=float(spec.get("lr", .002)), weight_decay=.001)
    curve_a = _train(supernet, opt, A, pa, ya, steps_a, scale, False)
    for p in supernet.parameters(): p.requires_grad_(False)
    supernet.pair_alpha.requires_grad_(True)
    opt_b = torch.optim.Adam([supernet.pair_alpha], lr=float(spec.get("gate_lr", .02)))
    curve_b = _train(supernet, opt_b, B, pb, yb, steps_b, scale, False)
    with torch.no_grad():
        vals = supernet.pair_alpha.detach().cpu().numpy(); selected = np.argsort(-np.abs(vals), kind="stable")[:top_k].astype(int).tolist()
    # Fresh hard graph: supernet weights are never reused.
    hard = model_factory(spec, A.shape[1], pairs, selected, device=dev)
    hard.pair_alpha.requires_grad_(False)
    opt_h = torch.optim.AdamW([p for n,p in hard.named_parameters() if n != "pair_alpha"], lr=float(spec.get("lr", .002)), weight_decay=.001)
    Xall, Yall, Pall = torch.cat([A,B]), torch.cat([ya,yb]), torch.cat([pa,pb])
    curve_h = _train(hard, opt_h, Xall, Pall, Yall, steps_hard, scale, True)
    with torch.inference_mode():
        pred = torch.exp(torch.clamp(ph + scale*torch.tanh(hard(H, True)), -3.0, 8.0)).cpu().numpy()
    ck = {"model": hard.state_dict(), "optimizer": opt_h.state_dict(), "super_pair_alpha": supernet.pair_alpha.detach().cpu(),
          "selected_pairs": selected, "pairs": pairs, "stats": st, "spec": spec, "seed": int(seed),
          "curves": {"A": curve_a, "B": curve_b, "hard": curve_h}, "rng": _rng_state(), "device": str(dev)}
    torch.save(ck, out_dir/"checkpoint.pt")
    rr = torch.load(out_dir/"checkpoint.pt", map_location=dev, weights_only=False)
    restored = model_factory(spec, A.shape[1], pairs, selected, device=dev); restored.load_state_dict(rr["model"]); restored.pair_alpha.requires_grad_(False); restored.eval()
    with torch.inference_mode(): pred2 = torch.exp(torch.clamp(ph + scale*torch.tanh(restored(H, True)), -3.0, 8.0)).cpu().numpy()
    diff=float(np.max(np.abs(pred-pred2))); restore={"max_abs":diff,"bitwise":bool(np.array_equal(pred,pred2)),"device":str(dev)}
    (out_dir/"RESTORE_CHECK.json").write_text(json.dumps(restore,indent=2),encoding="utf-8")
    return {"pred":pred,"selected_pairs":selected,"pair_names":[pairs[i] for i in selected],"restore":restore,
            "curves":{"A":curve_a,"B":curve_b,"hard":curve_h},"split_sizes":[len(ia),len(ib)],"device":str(dev)}
