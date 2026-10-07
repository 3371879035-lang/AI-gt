from __future__ import annotations

"""E235-anchored model-led structural Dream/GRPO search.

This is deliberately different from the earlier view/coordinate residual runs:
the policy chooses a finite shared/split graph and target-specific feature-pair
edges.  Every worker trains a fresh predictor from the fit rows only.  Outer
labels are held by the main process and are read only after the graph recipe is
frozen.  The worker contract is exactly 10 processes x 2 torch threads = 20.
"""

import hashlib
import importlib.util
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

BASE = Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005")
OUT = BASE / "e235_pair_graph_dream_run_20261005_0400"
MODPATH = BASE / "e235_parent_dream_grpo.py"
DATA = Path(r"D:\AI+钢铁2\research\20261002_until22\data\dataset.npz")
SEED = 20261005
WORKERS, THREADS = 10, 2
GROUP = 10
MAX_SEGMENTS = 8
TRAIN_STEPS = 260

FEATURE_NAMES = (
    "air_volume", "cold_air_press", "hot_air_press", "oxygen", "hot_air_temp",
    "coal_rate", "humidity", "gas_rate", "furnace_top_press", "upper_press_diff",
    "lower_press_diff", "total_press_diff", "air_press_ratio", "furnace_top_temp_avg",
    "air_speed", "furnace_throat_temp", "pig", "all_quality", "consumption",
    "fuel_rate", "coke_rate",
)
PAIRS = [(i, j) for i in range(21) for j in range(i + 1, 21)]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def wmape(pred, y):
    p, t = np.asarray(pred), np.asarray(y)
    return np.abs(p - t).sum(0) / np.maximum(np.abs(t).sum(0), 1e-12)


def graph_dict(mode, shared, iron, time):
    def edge(e):
        i, j = PAIRS[e]
        return {"pair_id": int(e), "fields": [i, j],
                "feature_names": [FEATURE_NAMES[i], FEATURE_NAMES[j]],
                "operator": "pair_mlp_2_16_16_1_silu"}
    return {"schema": "e235_structural_graph_v1", "mode": mode,
            "shared": None if shared is None else edge(shared),
            "iron": [edge(iron)], "time": [edge(time)],
            "fixed_quota": [1, 1]}


def decode_graph(d):
    mode = d["mode"]
    shared = None if d.get("shared") is None else int(d["shared"]["pair_id"])
    iron = int(d["iron"][0]["pair_id"])
    time = int(d["time"][0]["pair_id"])
    if len({e for e in (shared, iron, time) if e is not None}) != (3 if mode == "shared" else 2):
        raise ValueError("graph has duplicate edges")
    return mode, shared, iron, time


class PairMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class GraphResidual(nn.Module):
    def __init__(self, graph, dim=21):
        super().__init__()
        mode, shared, iron, time = decode_graph(graph)
        self.graph = graph
        h = 16
        def trunk():
            return nn.Sequential(nn.Linear(dim, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        if mode == "shared":
            self.shared = trunk(); self.heads = nn.ModuleList([nn.Linear(h, 1), nn.Linear(h, 1)])
            self.split = nn.ModuleList()
        else:
            self.shared = nn.Identity(); self.heads = nn.ModuleList()
            self.split = nn.ModuleList([nn.Sequential(nn.Linear(dim, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1)),
                                        nn.Sequential(nn.Linear(dim, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))])
        edges = [e for e in (shared, iron, time) if e is not None]
        self.pairs = nn.ModuleDict({str(e): PairMLP() for e in edges})
        # Start exactly at the frozen parent.  The correction is bounded.
        for m in list(self.heads) + list(self.split):
            if isinstance(m, nn.Linear): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
            else:
                nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)
        for m in self.pairs.values():
            nn.init.zeros_(m.net[-1].weight); nn.init.zeros_(m.net[-1].bias)

    def forward(self, z, parent):
        mode, shared, iron, time = decode_graph(self.graph)
        if mode == "shared":
            q = self.shared(z); q = torch.stack([self.heads[t](q).squeeze(-1) for t in range(2)], -1)
        else:
            q = torch.stack([self.split[t](z).squeeze(-1) for t in range(2)], -1)
        if shared is not None:
            i, j = PAIRS[shared]; v = self.pairs[str(shared)](z[:, [i, j]]); q = q + v[:, None]
        for t, e in enumerate((iron, time)):
            i, j = PAIRS[e]; q[:, t] = q[:, t] + self.pairs[str(e)](z[:, [i, j]])
        # Small log correction, preserving positivity and limiting extrapolation.
        return parent * torch.exp(0.006 * torch.tanh(q))


def prepare(xfit, xq):
    mu = xfit[:, :21].mean(0, keepdims=True)
    sd = xfit[:, :21].std(0, keepdims=True) + 1e-5
    a = ((xfit[:, :21] - mu) / sd).astype(np.float32)
    b = ((xq[:, :21] - mu) / sd).astype(np.float32)
    return a, b


def worker(args):
    graph, xfit, yfit, pfit, xq, pq, seed, steps, job_dir = args
    torch.set_num_threads(THREADS)
    np.random.seed(int(seed)); random.seed(int(seed)); torch.manual_seed(int(seed))
    a, b = prepare(xfit, xq)
    model = GraphResidual(graph)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.002)
    ta, ty, tp, tb, tq = map(torch.tensor, (a, yfit, pfit, b, pq))
    target = torch.log(ty.clamp_min(1e-5) / tp.clamp_min(1e-5))
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        pred = model(ta, tp)
        loss = ((torch.log(pred.clamp_min(1e-5) / tp.clamp_min(1e-5)) - target) ** 2).mean()
        loss = loss + 0.04 * ((pred / tp - 1.0) ** 2).mean()
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
    with torch.inference_mode():
        pred = model(tb, tq)
    job = Path(job_dir); job.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
                "python_rng": random.getstate(), "graph": graph, "seed": int(seed),
                "steps": int(steps), "preprocess_mu": a.mean(0), "preprocess_sd": a.std(0),
                "pred_sha256": hashlib.sha256(pred.numpy().tobytes()).hexdigest()}, job / "checkpoint.pt")
    np.save(job / "pred.npy", pred.numpy())
    return {"graph": graph, "pred": pred.numpy()}


def load_parent_module():
    spec = importlib.util.spec_from_file_location("e235_parent", MODPATH)
    mod = importlib.util.module_from_spec(spec); sys.modules["e235_parent"] = mod; spec.loader.exec_module(mod)
    return mod


def policy_fold(dev, X, Y, cap):
    # Selection rows are used for the Dream policy; the outer rows are not seen by workers.
    xtr, ytr, ptr = X[cap["a"]], Y[cap["a"]], cap["pa"]
    xq, yq, pq = X[cap["b"]], Y[cap["b"]], cap["pb"]
    parent = wmape(pq, yq)
    logits = torch.zeros(2 + 3 * len(PAIRS), requires_grad=True)
    opt = torch.optim.Adam([logits], lr=0.06)
    rng = np.random.default_rng(SEED + dev); forbidden = set(); fails = 0; timeline = []; best = None
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for seg in range(MAX_SEGMENTS):
            # Separate categorical logits: mode, shared pair, iron pair, time pair.
            temp = 0.65 if fails == 0 else 1.2
            lm, ls, li, lt = logits[:2] / temp, logits[2:2+len(PAIRS)] / temp, logits[2+len(PAIRS):2+2*len(PAIRS)] / temp, logits[2+2*len(PAIRS):] / temp
            graphs, logps, actions = [], [], []
            for j in range(GROUP):
                mode_i = int(torch.multinomial(lm.softmax(0), 1, generator=torch.Generator().manual_seed(SEED+dev*10000+seg*100+j)))
                mode = "shared" if mode_i == 0 else "split"
                used = set(); shared = None
                if mode == "shared":
                    shared = int(torch.multinomial(ls.softmax(0), 1, generator=torch.Generator().manual_seed(SEED+dev*10000+seg*100+j+17)))
                    used.add(shared)
                def draw(v, off):
                    q = v.clone(); q[list(used)] = -torch.inf
                    return int(torch.multinomial(q.softmax(0), 1, generator=torch.Generator().manual_seed(SEED+dev*10000+seg*100+j+off)))
                iron = draw(li, 29); used.add(iron); time = draw(lt, 41)
                g = graph_dict(mode, shared, iron, time); graphs.append(g)
                lp = lm.log_softmax(0)[mode_i]
                if mode == "shared": lp = lp + ls.log_softmax(0)[shared]
                ml = li.clone(); ml[list(used - {iron})] = -torch.inf; lp = lp + ml.log_softmax(0)[iron]
                mt = lt.clone(); mt[list(used)] = -torch.inf; lp = lp + mt.log_softmax(0)[time]
                logps.append(lp); actions.append(g)
            tasks = [(g, xtr, ytr, ptr, xq, pq, SEED+dev*100000+seg*100+j, TRAIN_STEPS,
                      str(OUT / f"dev{dev}_segment_{seg}_trial_{j}")) for j, g in enumerate(graphs)]
            outs = list(pool.map(worker, tasks)); rows = []; rewards = []
            for g, out in zip(graphs, outs):
                gain = parent - wmape(out["pred"], yq); reward = float(np.min(gain) + 0.25 * np.mean(gain))
                row = {"graph": g, "gain_vs_e235_inner": gain.tolist(), "reward": reward}; rows.append(row); rewards.append(reward)
                if best is None or reward > best["reward"]: best = row
            rr = torch.tensor(rewards); adv = (rr - rr.mean()) / (rr.std(unbiased=False) + 1e-8)
            lp = torch.stack(logps); entropy = sum(torch.distributions.Categorical(logits=v).entropy() for v in (lm, ls, li, lt))
            loss = -(lp * adv.detach()).mean() - 0.003 * entropy
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([logits], 1.0); opt.step()
            dual = any(np.all(np.asarray(r["gain_vs_e235_inner"]) > 1e-6) for r in rows)
            if dual: decision = "deepen"; fails = 0; forbidden = set()
            else: fails += 1; decision = "branch" if fails < 4 else "stop"; forbidden.update(range(0))
            rec = {"segment": seg, "trials": rows, "decision": decision, "failed_segments": fails,
                   "policy_loss": float(loss.detach()), "policy_logits_sha256": hashlib.sha256(logits.detach().numpy().tobytes()).hexdigest()}
            timeline.append(rec); (OUT / f"dev{dev}_segment_{seg}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            if decision == "stop": break
    # Freeze the best graph from inner evidence; train fresh outer-fit models only after policy is sealed.
    g = best["graph"]
    tasks = [(g, X[cap["ti"]], Y[cap["ti"]], cap["pt"], X[cap["vi"]], cap["pv"], SEED+70000+dev*100+j, TRAIN_STEPS,
              str(OUT / f"dev{dev}_outer_trial_{j}")) for j in range(GROUP)]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool: preds = [o["pred"] for o in pool.map(worker, tasks)]
    cand = np.mean(preds, 0); base = wmape(cap["pv"], Y[cap["vi"]]); out = wmape(cand, Y[cap["vi"]]); gain = base - out
    return {"dev": dev, "selected_graph": g, "inner_parent_wmape": parent.tolist(), "inner_best_gain": best["gain_vs_e235_inner"],
            "outer_parent_wmape": base.tolist(), "outer_candidate_wmape": out.tolist(), "outer_gain": gain.tolist(),
            "both_positive": bool(np.all(gain > 1e-6)), "segments": len(timeline), "failed_segments": fails,
            "outer_labels_scored_in_main_only": True}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(DATA, allow_pickle=False); X = z["X"].astype(np.float64); Y = z["y"].astype(np.float64); names = z["names"].tolist()
    freeze = {"schema": "e235_pair_graph_dream_freeze_v1", "dataset_sha256": sha(DATA), "source_sha256": sha(Path(__file__)),
              "workers": WORKERS, "threads_per_worker": THREADS, "effective_threads": WORKERS * THREADS,
              "grammar_pairs": len(PAIRS), "group": GROUP, "max_segments": MAX_SEGMENTS,
              "official_feedback_used": False, "test_labels_used": False, "external_pretrained_used": False,
              "candidate_zip_created": False}
    (OUT / "FREEZE.json").write_text(json.dumps(freeze, ensure_ascii=False, indent=2), encoding="utf-8")
    parent_mod = load_parent_module(); caps = parent_mod.build_parent_capsules(X, Y, names)
    (OUT / "PARENT_CAPSULE.json").write_text(json.dumps({str(k): {"maxdiff": v["maxdiff"], "retrain_maxdiff": v["retrain_maxdiff"]} for k, v in caps.items()}, indent=2), encoding="utf-8")
    results = [policy_fold(d, X, Y, caps[d]) for d in range(3)]
    passed = all(r["both_positive"] for r in results)
    out = {"schema": "e235_pair_graph_dream_result_v1", "status": "COMPLETED_DUAL_GATE" if passed else "COMPLETED_RESEARCH_ONLY_NO_GATE",
           "results": results, "all_three_dual_positive": passed, "candidate_zip_created": False,
           "source": freeze, "reflection": "Model-led categorical graph policy sampled shared/split topology and target-specific pairs; outer labels were scored only in main after policy freeze. No ZIP is allowed unless all three folds improve both targets."}
    (OUT / "RESULT.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "REFLECTION.json").write_text(json.dumps({"schema": "model_led_segment_reflection_v1", "status": out["status"], "decision": "continue_only_if_three_fold_dual_gate", "results": results, "why": out["reflection"]}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": out["status"], "outer_gain": [r["outer_gain"] for r in results]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
