from __future__ import annotations

"""E235-anchored structural Dream loop, version 2.

This file is intentionally inert unless ``--run`` is supplied.  ``--checks``
uses a tiny synthetic toy only.  The scientific run is a finite, auditable
structural search: a categorical policy samples ten distinct shared/split
pair graphs, ten fresh workers train them from fit rows, and the main process
scores the frozen winner on the held outer rows.  This is a group-relative
categorical on-policy update; it is not called full GRPO.

The process contract is 10 workers x 2 torch/BLAS threads = exactly 20 worker
threads.  Environment caps are set before NumPy/PyTorch imports.  Workers never
receive query/outer labels or official feedback.
"""

import argparse
import copy
import hashlib
import importlib.util
import math
import json
import multiprocessing as mp
import os
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# These must be set before importing numpy, torch, or a BLAS-backed extension.
WORKERS = 10
THREADS = 2
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = str(THREADS)

import numpy as np
import torch
from torch import nn

try:
    import psutil
except Exception:  # pragma: no cover - optional provenance helper
    psutil = None

ROOT = Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\pair_graph_20_causal_v1")
BASE = ROOT.parent
DATA_ROOT = Path(r"D:\AI+钢铁2\research\20261002_until22")
DATA = DATA_ROOT / "data" / "dataset.npz"
PARENT_SOURCE = BASE / "e235_parent_dream_grpo.py"
E235_ART = DATA_ROOT / "artifacts"
YARD = Path(r"D:\AI+钢铁1\HANDOVER_SUBMIT\02_code_materials\E235_DEV_YARDSTICK")
SNAP = DATA_ROOT / "snapshots" / "19c608ff0c59b37bfb9b"
SEED = 20261005
GROUP = 10
MAX_SEGMENTS = 12
TRAIN_STEPS = 260
LOGIT_DIM = 2 + 3 * 210
MAIN_THREADS = 1

FEATURE_NAMES = (
    "air_volume", "cold_air_press", "hot_air_press", "oxygen", "hot_air_temp",
    "coal_rate", "humidity", "gas_rate", "furnace_top_press", "upper_press_diff",
    "lower_press_diff", "total_press_diff", "air_press_ratio", "furnace_top_temp_avg",
    "air_speed", "furnace_throat_temp", "pig", "all_quality", "consumption",
    "fuel_rate", "coke_rate",
)
PAIRS = tuple((i, j) for i in range(21) for j in range(i + 1, 21))


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def json_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def worker_process_meta() -> dict:
    """Record only this worker's identity and resource caps."""
    pid = os.getpid()
    meta = {"pid": pid, "create_time": None, "exe": sys.executable,
            "cmdline": list(sys.argv), "torch_threads": THREADS,
            "torch_interop_threads": THREADS, "blas_env": {k: os.environ.get(k) for k in (
                "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}
    if psutil is not None:
        try:
            p = psutil.Process(pid)
            meta["create_time"] = p.create_time()
            meta["exe"] = p.exe()
            meta["cmdline"] = p.cmdline()
        except Exception as exc:
            meta["process_meta_error"] = repr(exc)
    return meta


def worker_init() -> None:
    # The environment is inherited from the parent before torch import; these
    # setters additionally cap the already loaded torch runtime.
    torch.set_num_threads(THREADS)
    try:
        torch.set_num_interop_threads(THREADS)
    except RuntimeError:
        pass


torch.set_num_threads(MAIN_THREADS)
try:
    torch.set_num_interop_threads(MAIN_THREADS)
except RuntimeError:
    pass


def wmape(pred, truth) -> np.ndarray:
    p, y = np.asarray(pred), np.asarray(truth)
    return np.abs(p - y).sum(axis=0) / np.maximum(np.abs(y).sum(axis=0), 1e-12)


def graph_key(graph: dict) -> tuple:
    return (graph["mode"], graph.get("shared_pair"), graph["iron_pair"], graph["time_pair"])


def graph_dict(mode: str, shared: int | None, iron: int, time_pair: int) -> dict:
    def edge(e: int) -> dict:
        i, j = PAIRS[e]
        return {"pair_id": int(e), "fields": [i, j],
                "feature_names": [FEATURE_NAMES[i], FEATURE_NAMES[j]],
                "operator": "pair_mlp_2_16_16_1_silu"}
    return {
        "schema": "e235_pair_graph_20_v2",
        "mode": mode,
        "shared_pair": None if shared is None else int(shared),
        "iron_pair": int(iron), "time_pair": int(time_pair),
        "shared": None if shared is None else edge(shared),
        "iron": edge(iron), "time": edge(time_pair),
        "fixed_quota": [1, 1],
    }


def decode_graph(graph: dict) -> tuple[str, int | None, int, int]:
    mode = str(graph["mode"])
    shared = None if graph.get("shared_pair") is None else int(graph["shared_pair"])
    iron, time_pair = int(graph["iron_pair"]), int(graph["time_pair"])
    vals = [iron, time_pair] + ([] if shared is None else [shared])
    if mode not in ("shared", "split") or len(vals) != len(set(vals)):
        raise ValueError(f"invalid graph {graph}")
    if any(e < 0 or e >= len(PAIRS) for e in vals):
        raise ValueError(f"pair outside grammar {graph}")
    if mode == "shared" and shared is None:
        raise ValueError("shared graph needs shared_pair")
    if mode == "split" and shared is not None:
        raise ValueError("split graph cannot have shared_pair")
    return mode, shared, iron, time_pair


class PairMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class GraphResidual(nn.Module):
    def __init__(self, graph: dict, dim: int = 21):
        super().__init__()
        mode, shared, iron, time_pair = decode_graph(graph)
        self.graph = copy.deepcopy(graph)
        # Causal-depth variant: the correction amplitude is learned from
        # fit-only residuals, per target.  It is positive and bounded rather
        # than a fixed global 0.006 multiplier.
        self.log_amp = nn.Parameter(torch.full((2,), math.log(0.012), dtype=torch.float32))
        h = 16
        def trunk():
            return nn.Sequential(nn.Linear(dim, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        if mode == "shared":
            self.shared_trunk = trunk()
            self.heads = nn.ModuleList([nn.Linear(h, 1), nn.Linear(h, 1)])
            self.split_heads = nn.ModuleList()
        else:
            self.shared_trunk = nn.Identity()
            self.heads = nn.ModuleList()
            self.split_heads = nn.ModuleList([
                nn.Sequential(nn.Linear(dim, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1)),
                nn.Sequential(nn.Linear(dim, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1)),
            ])
        edges = [e for e in (shared, iron, time_pair) if e is not None]
        self.pairs = nn.ModuleDict({str(e): PairMLP() for e in edges})
        for module in list(self.heads) + list(self.split_heads):
            last = module if isinstance(module, nn.Linear) else module[-1]
            nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)
        for module in self.pairs.values():
            nn.init.zeros_(module.net[-1].weight); nn.init.zeros_(module.net[-1].bias)

    def forward(self, x, parent):
        mode, shared, iron, time_pair = decode_graph(self.graph)
        if mode == "shared":
            hidden = self.shared_trunk(x)
            q = torch.stack([self.heads[t](hidden).squeeze(-1) for t in range(2)], dim=-1)
        else:
            q = torch.stack([self.split_heads[t](x).squeeze(-1) for t in range(2)], dim=-1)
        if shared is not None:
            i, j = PAIRS[shared]
            q = q + self.pairs[str(shared)](x[:, [i, j]])[:, None]
        for t, e in enumerate((iron, time_pair)):
            i, j = PAIRS[e]
            q[:, t] = q[:, t] + self.pairs[str(e)](x[:, [i, j]])
        amp = torch.clamp(torch.nn.functional.softplus(self.log_amp), 0.002, 0.03)
        return parent * torch.exp(amp[None, :] * torch.tanh(q))


def prepare(x_fit: np.ndarray, x_query: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    # Match the existing pair-graph source: first 21 process features, float32
    # model input, fit-only statistics.  Query rows never supply statistics.
    body = np.asarray(x_fit[:, :21], dtype=np.float64)
    qbody = np.asarray(x_query[:, :21], dtype=np.float64)
    mu = body.mean(axis=0, keepdims=True)
    sd = body.std(axis=0, keepdims=True) + 1e-5
    a = ((body - mu) / sd).astype(np.float32)
    b = ((qbody - mu) / sd).astype(np.float32)
    return a, b, {"mean": mu.tolist(), "std_plus_1e-5": sd.tolist(), "dtype": "float32", "columns": 21}


def _loss(model, ta, tp, target):
    pred = model(ta, tp)
    residual = torch.log(pred.clamp_min(1e-5) / tp.clamp_min(1e-5))
    amp = torch.clamp(torch.nn.functional.softplus(model.log_amp), 0.002, 0.03)
    amplitude_reg = 0.02 * (amp - 0.012).square().mean()
    return ((residual - target) ** 2).mean() + 0.04 * ((pred / tp - 1.0) ** 2).mean() + amplitude_reg, pred


def _rng_bundle() -> dict:
    return {"torch": torch.random.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}


def _restore_rng(bundle: dict) -> None:
    torch.random.set_rng_state(bundle["torch"])
    np.random.set_state(bundle["numpy"])
    random.setstate(bundle["python"])


def _resume_probe(model, optimizer, ta, tp, target, final_rng) -> dict:
    probe = GraphResidual(model.graph)
    probe.load_state_dict(copy.deepcopy(model.state_dict()))
    probe_opt = torch.optim.AdamW(probe.parameters(), lr=0.0015, weight_decay=0.002)
    probe_opt.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    _restore_rng(final_rng)
    before = [v.detach().clone() for v in probe.parameters()]
    loss_before, _ = _loss(probe, ta, tp, target)
    probe_opt.zero_grad(set_to_none=True); loss_before.backward(); nn.utils.clip_grad_norm_(probe.parameters(), 2.0); probe_opt.step()
    delta = max(float((a - b).abs().max().detach()) for a, b in zip(before, probe.parameters()))
    return {"ok": bool(torch.isfinite(loss_before).item() and np.isfinite(delta) and delta > 0),
            "loss_before": float(loss_before.detach()), "max_param_delta": delta}


def worker(args: tuple) -> dict:
    (graph, x_fit, y_fit, p_fit, x_query, p_query, fit_idx, query_idx,
     seed, steps, artifact_dir, data_sha, source_sha, fold, segment, graph_slot) = args
    worker_init()
    np.random.seed(int(seed)); random.seed(int(seed)); torch.manual_seed(int(seed))
    artifact = Path(artifact_dir)
    artifact.mkdir(parents=True, exist_ok=True)
    a, b, prep = prepare(x_fit, x_query)
    model = GraphResidual(graph)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.002)
    ta, ty, tp, tb, tq = (torch.tensor(a), torch.tensor(y_fit, dtype=torch.float32),
                          torch.tensor(p_fit, dtype=torch.float32), torch.tensor(b),
                          torch.tensor(p_query, dtype=torch.float32))
    target = torch.log(ty.clamp_min(1e-5) / tp.clamp_min(1e-5))
    curve = []
    for step in range(int(steps)):
        optimizer.zero_grad(set_to_none=True)
        loss, pred_fit = _loss(model, ta, tp, target)
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); optimizer.step()
        with torch.inference_mode():
            fit_w = wmape(pred_fit.detach().numpy(), y_fit)
        curve.append({"step": step + 1, "loss": float(loss.detach()), "wmape_iron": float(fit_w[0]), "wmape_time": float(fit_w[1])})
    final_rng = _rng_bundle()
    # Required call shape: query model(tb, tq), where tq is the parent query tensor.
    with torch.inference_mode():
        pred_query = model(tb, tq).detach().numpy().astype(np.float64)
    resume = _resume_probe(model, optimizer, ta, tp, target, final_rng)
    check = GraphResidual(graph)
    check.load_state_dict(copy.deepcopy(model.state_dict()))
    with torch.inference_mode():
        check_pred = check(tb, tq).detach().numpy().astype(np.float64)
    infer_diff = float(np.max(np.abs(check_pred - pred_query)))
    process_meta = worker_process_meta()
    checkpoint = {
        "schema": "pair_graph_worker_checkpoint_causal_v1", "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(), "rng": final_rng, "graph": graph,
        "preprocessing": prep, "fit_row_indices": np.asarray(fit_idx, dtype=np.int64),
        "query_row_indices": np.asarray(query_idx, dtype=np.int64), "prediction": pred_query,
        "fit_curve": curve, "resume_check": resume, "checkpoint_inference_maxdiff": infer_diff,
        "data_sha256": data_sha, "source_sha256": source_sha, "process": process_meta,
        "fold": int(fold), "segment": int(segment), "graph_slot": int(graph_slot),
        "seed": int(seed), "steps": int(steps),
    }
    torch.save(checkpoint, artifact / "model_optimizer_rng_checkpoint.pt")
    np.savez_compressed(artifact / "prediction.npz", pred=pred_query,
                        fit_row_indices=np.asarray(fit_idx, dtype=np.int64),
                        query_row_indices=np.asarray(query_idx, dtype=np.int64))
    (artifact / "fit_curve.json").write_text(json.dumps(curve, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {"schema": "pair_graph_worker_manifest_v2", "checkpoint": "model_optimizer_rng_checkpoint.pt",
                "prediction": "prediction.npz", "fit_curve": "fit_curve.json", "graph": graph,
                "preprocessing": prep, "fit_row_indices": list(map(int, fit_idx)),
                "query_row_indices": list(map(int, query_idx)), "data_sha256": data_sha,
                "source_sha256": source_sha, "process": process_meta, "resume_check": resume,
                "checkpoint_inference_maxdiff": infer_diff, "optimizer_update_verified": resume["ok"],
                "independent_checkpoint_inference_verified": bool(infer_diff == 0.0)}
    (artifact / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if not resume["ok"] or infer_diff != 0.0:
        raise RuntimeError(f"worker admission failed: resume={resume}, inference_diff={infer_diff}")
    return {"graph": graph, "pred": pred_query, "fit_final": curve[-1], "artifact": str(artifact),
            "process": process_meta, "resume_check": resume, "checkpoint_inference_maxdiff": infer_diff}


def _sample_graphs(logits: torch.Tensor, fold: int, segment: int, forbidden_keys: set[tuple] | None = None) -> tuple[list[dict], list[torch.Tensor], list[tuple]]:
    if logits.numel() != LOGIT_DIM:
        raise ValueError(f"logit shape {tuple(logits.shape)} != ({LOGIT_DIM},)")
    mode_l = logits[:2]; shared_l = logits[2:212]; iron_l = logits[212:422]; time_l = logits[422:632]
    graphs, logps, keys = [], [], set()
    blocked = set() if forbidden_keys is None else set(forbidden_keys)
    for slot in range(GROUP):
        base_seed = SEED + fold * 100000 + segment * 1000 + slot * 17
        gen = torch.Generator().manual_seed(base_seed)
        for attempt in range(100):
            ggen = torch.Generator().manual_seed(base_seed + attempt * 7919)
            mode_i = int(torch.multinomial(torch.softmax(mode_l, 0), 1, generator=ggen))
            mode = "shared" if mode_i == 0 else "split"
            used: set[int] = set(); shared = None
            if mode == "shared":
                shared = int(torch.multinomial(torch.softmax(shared_l, 0), 1, generator=ggen)); used.add(shared)
            def draw(vec: torch.Tensor) -> int:
                masked = vec.clone()
                if used:
                    masked[list(used)] = -torch.inf
                return int(torch.multinomial(torch.softmax(masked, 0), 1, generator=ggen))
            iron = draw(iron_l); used.add(iron); time_pair = draw(time_l)
            graph = graph_dict(mode, shared, iron, time_pair); key = graph_key(graph)
            if key in keys or key in blocked:
                continue
            keys.add(key); graphs.append(graph)
            lp = torch.log_softmax(mode_l, 0)[mode_i]
            if shared is not None:
                lp = lp + torch.log_softmax(shared_l, 0)[shared]
            im = iron_l.clone();
            if shared is not None: im[shared] = -torch.inf
            lp = lp + torch.log_softmax(im, 0)[iron]
            tm = time_l.clone(); tm[list(used)] = -torch.inf
            lp = lp + torch.log_softmax(tm, 0)[time_pair]
            logps.append(lp)
            break
        else:
            raise RuntimeError("could not sample ten distinct structural graphs")
    return graphs, logps, list(keys)


def _policy_snapshot(path: Path, fold: int, segment: int, logits: torch.Tensor, optimizer, rng: dict, decision: str, data_sha: str, source_sha: str) -> None:
    torch.save({"schema": "group_relative_categorical_policy_v2", "fold": fold, "segment": segment,
                "logits": logits.detach().clone(), "optimizer": optimizer.state_dict(), "rng": rng,
                "decision": decision, "data_sha256": data_sha, "source_sha256": source_sha}, path / "policy_checkpoint.pt")


def load_parent_module():
    spec = importlib.util.spec_from_file_location("e235_parent_capsule_builder_v2", PARENT_SOURCE)
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
    return mod


def build_capsules_sequential(X, Y, names, out: Path) -> dict:
    """Rebuild and save exact E235 capsules without changing old outputs."""
    parent = load_parent_module()
    caps = parent.build_parent_capsules(X, Y, names)
    torch.set_num_threads(MAIN_THREADS)
    try:
        torch.set_num_interop_threads(MAIN_THREADS)
    except RuntimeError:
        pass
    saved = {}
    (out / "parent_capsules").mkdir(parents=True, exist_ok=True)
    for fold, cap in caps.items():
        np.savez_compressed(out / "parent_capsules" / f"dev{fold}.npz",
                            a=cap["a"], b=cap["b"], ti=cap["ti"], vi=cap["vi"],
                            pa=cap["pa"], pb=cap["pb"], pt=cap["pt"], pv=cap["pv"])
        saved[str(fold)] = {"maxdiff": float(cap["maxdiff"]), "retrain_maxdiff": float(cap["retrain_maxdiff"]),
                            "selected": cap.get("selected", {})}
    return saved, caps


def policy_fold(fold: int, X: np.ndarray, Y: np.ndarray, cap: dict, out: Path, data_sha: str, source_sha: str) -> dict:
    # The worker receives only fit labels; query/outer labels stay in this main process.
    xfit, yfit, pfit = X[cap["a"]], Y[cap["a"]], cap["pa"]
    xquery, pquery = X[cap["b"]], cap["pb"]
    yquery = Y[cap["b"]]  # main-only inner scorer
    inner_parent = wmape(pquery, yquery)
    logits = torch.zeros(LOGIT_DIM, dtype=torch.float32, requires_grad=True)
    policy_opt = torch.optim.Adam([logits], lr=0.08)
    failures = 0; best = None; timeline = []; forbidden_graphs: set[tuple] = set()
    fold_out = out / f"dev{fold}"; fold_out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("spawn"), initializer=worker_init) as pool:
        for segment in range(MAX_SEGMENTS):
            try:
                graphs, logps, keys = _sample_graphs(logits.detach(), fold, segment, forbidden_graphs)
            except RuntimeError as exc:
                timeline.append({"segment": segment, "decision": "stop_graph_space_exhausted", "error": repr(exc)})
                failures = 4
                break
            forbidden_graphs.update(keys)
            tasks = []
            for slot, graph in enumerate(graphs):
                task_dir = fold_out / f"segment_{segment:02d}" / f"graph_{slot:02d}"
                tasks.append((graph, xfit, yfit, pfit, xquery, pquery,
                              cap["a"], cap["b"], SEED, TRAIN_STEPS, str(task_dir),
                              data_sha, source_sha, fold, segment, slot))
            outputs = list(pool.map(worker, tasks))
            scored, rewards = [], []
            for graph, result in zip(graphs, outputs):
                gain = inner_parent - wmape(result["pred"], yquery)
                reward = float(np.min(gain) + 0.25 * np.mean(gain))
                row = {"graph": graph, "gain_vs_e235_inner": gain.tolist(), "reward": reward,
                       "artifact": result["artifact"], "worker": result["process"]}
                scored.append(row); rewards.append(reward)
                if best is None or reward > best["reward"]:
                    best = row
            rr = torch.tensor(rewards, dtype=torch.float32)
            adv = (rr - rr.mean()) / (rr.std(unbiased=False) + 1e-8)
            new_lp = torch.stack([_graph_logprob(logits, g) for g in graphs])
            entropy = torch.distributions.Categorical(logits=logits[:2]).entropy()
            loss = -(new_lp * adv.detach()).mean() - 0.003 * entropy
            policy_opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([logits], 1.0); policy_opt.step()
            dual = any(np.all(np.asarray(row["gain_vs_e235_inner"]) > 1e-6) for row in scored)
            if dual:
                failures = 0; decision = "deepen"
            else:
                failures += 1; decision = "branch" if failures < 4 else "stop"
            rec = {"segment": segment, "graphs": scored, "sample_keys": [list(k) for k in keys],
                   "decision": decision, "failed_segments": failures,
                   "policy_loss": float(loss.detach()), "policy_logits_sha256": hashlib.sha256(logits.detach().numpy().tobytes()).hexdigest()}
            timeline.append(rec)
            (fold_out / f"segment_{segment:02d}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            _policy_snapshot(fold_out / f"segment_{segment:02d}", fold, segment, logits, policy_opt, _rng_bundle(), decision, data_sha, source_sha)
            if decision == "stop":
                break
    if best is None:
        raise RuntimeError(f"fold {fold}: no structural trial")
    # Recipe is frozen before outer scoring.  One fresh fixed-seed training task
    # is used; no seed/epoch/parameter duplicate sweep is performed.
    frozen = copy.deepcopy(best["graph"])
    freeze = {"schema": "frozen_pair_graph_recipe_v2", "fold": fold, "graph": frozen,
              "source_sha256": source_sha, "data_sha256": data_sha, "train_steps": TRAIN_STEPS,
              "seed": SEED, "workers": WORKERS, "threads_per_worker": THREADS}
    (fold_out / "FROZEN_RECIPE.json").write_text(json.dumps(freeze, ensure_ascii=False, indent=2), encoding="utf-8")
    outer_dir = fold_out / "outer_frozen_graph"
    outer_task = [(frozen, X[cap["ti"]], Y[cap["ti"]], cap["pt"], X[cap["vi"]], cap["pv"],
                   cap["ti"], cap["vi"], SEED, TRAIN_STEPS, str(outer_dir), data_sha, source_sha, fold, 999, 0)]
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("spawn"), initializer=worker_init) as pool:
        outer = list(pool.map(worker, outer_task))[0]
    cand = outer["pred"]; youter = Y[cap["vi"]]  # outer labels are scored here only
    parent_w = wmape(cap["pv"], youter)
    cand_w = wmape(cand, youter); gain = parent_w - cand_w
    return {"dev": fold, "selected_graph": frozen, "inner_parent_wmape": inner_parent.tolist(),
            "inner_best_gain": best["gain_vs_e235_inner"], "outer_parent_wmape": parent_w.tolist(),
            "outer_candidate_wmape": cand_w.tolist(), "outer_gain": gain.tolist(),
            "both_positive": bool(np.all(gain > 1e-6)), "segments": len(timeline),
            "failed_segments": failures, "e235_parent_maxdiff": float(cap["maxdiff"]),
            "outer_labels_scored_in_main_only": True, "outer_artifact": outer["artifact"]}


def _graph_logprob(logits: torch.Tensor, graph: dict) -> torch.Tensor:
    mode, shared, iron, time_pair = decode_graph(graph)
    mode_l, shared_l, iron_l, time_l = logits[:2], logits[2:212], logits[212:422], logits[422:632]
    lp = torch.log_softmax(mode_l, 0)[0 if mode == "shared" else 1]
    used = set()
    if shared is not None:
        lp = lp + torch.log_softmax(shared_l, 0)[shared]; used.add(shared)
    im = iron_l.clone();
    if used: im[list(used)] = -torch.inf
    lp = lp + torch.log_softmax(im, 0)[iron]; used.add(iron)
    tm = time_l.clone(); tm[list(used)] = -torch.inf
    return lp + torch.log_softmax(tm, 0)[time_pair]


def write_freeze(out: Path, source_sha: str, data_sha: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    freeze = {"schema": "pair_graph_20_causal_v1_freeze", "status": "RUN_EXPLICIT_ONLY",
              "dataset_sha256": data_sha, "source_sha256": source_sha,
              "workers": WORKERS, "threads_per_worker": THREADS,
              "effective_worker_threads": WORKERS * THREADS, "main_threads": MAIN_THREADS,
              "group": GROUP, "train_steps": TRAIN_STEPS, "grammar_pairs": len(PAIRS),
              "logit_dim": LOGIT_DIM, "max_failed_segments_per_fold": 4,
              "official_feedback_used": False, "test_labels_used": False,
              "external_pretrained_used": False, "candidate_zip_created": False,
              "worker_query_labels": False}
    (out / "FREEZE.json").write_text(json.dumps(freeze, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copy2(Path(__file__), out / "SOURCE_SNAPSHOT.py")
    if PARENT_SOURCE.exists():
        shutil.copy2(PARENT_SOURCE, out / "PARENT_BUILDER_SNAPSHOT.py")
    (out / "DATA_CONTRACT.json").write_text(json.dumps({"path": str(DATA), "sha256": data_sha}, indent=2), encoding="utf-8")


def run_science() -> None:
    if not DATA.exists():
        raise FileNotFoundError(DATA)
    source_sha, data_sha = file_sha(Path(__file__)), file_sha(DATA)
    out = ROOT / f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    write_freeze(out, source_sha, data_sha)
    z = np.load(DATA, allow_pickle=False)
    X = z["X"].astype(np.float64); Y = z["y"].astype(np.float64); names = z["names"].tolist()
    parent_summary, caps = build_capsules_sequential(X, Y, names, out)
    (out / "PARENT_CAPSULE.json").write_text(json.dumps(parent_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    results = [policy_fold(d, X, Y, caps[d], out, data_sha, source_sha) for d in range(3)]
    passed = all(r["both_positive"] for r in results)
    result = {"schema": "pair_graph_20_causal_v1_result", "status": "COMPLETED_DUAL_GATE" if passed else "COMPLETED_RESEARCH_ONLY_NO_GATE",
              "results": results, "all_three_dual_positive": passed, "candidate_zip_created": False,
              "source_sha256": source_sha, "dataset_sha256": data_sha,
              "reflection": "Causal-depth variant: fit-only learned positive per-target amplitude with bounded softplus; group-relative categorical on-policy structural search; query/outer labels scored only in main after recipe freeze.",
              "workers": WORKERS, "threads_per_worker": THREADS, "effective_worker_threads": WORKERS * THREADS}
    (out / "RESULT.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "REFLECTION.json").write_text(json.dumps({"schema": "pair_graph_20_causal_v1_reflection", "status": result["status"],
        "decision": "candidate_not_admitted_without_three_fold_dual_gain", "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "out": str(out), "outer_gain": [r["outer_gain"] for r in results]}, ensure_ascii=False))


def checks() -> None:
    assert len(PAIRS) == 210 and LOGIT_DIM == 632
    toy = np.random.default_rng(7)
    x = toy.normal(size=(8, 22)).astype(np.float64)
    y = np.exp(toy.normal(size=(8, 2))).astype(np.float64)
    p = y * 1.01
    g = graph_dict("shared", 0, 1, 2)
    m = GraphResidual(g); a, b, _ = prepare(x[:5], x[5:])
    pred = m(torch.tensor(a), torch.tensor(p[:5], dtype=torch.float32))
    assert tuple(pred.shape) == (5, 2)
    with __import__("tempfile").TemporaryDirectory() as td:
        args = (g, x[:5], y[:5], p[:5], x[5:], p[5:], np.arange(5), np.arange(5, 8),
                7, 3, str(Path(td) / "toy"), "toy-data", "toy-source", 0, 0, 0)
        result = worker(args)
        assert result["resume_check"]["ok"] and result["checkpoint_inference_maxdiff"] == 0.0
    logits = torch.zeros(LOGIT_DIM)
    graphs, _, keys = _sample_graphs(logits, 0, 0)
    next_graphs, _, next_keys = _sample_graphs(logits, 0, 1, set(keys))
    assert len(graphs) == GROUP and len(set(keys)) == GROUP
    assert not set(keys).intersection(next_keys) and len(next_graphs) == GROUP
    print(json.dumps({"checks": "PASS", "pairs": len(PAIRS), "logit_dim": LOGIT_DIM,
                      "group": GROUP, "effective_worker_threads": WORKERS * THREADS}))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks", action="store_true", help="synthetic toy checks only")
    parser.add_argument("--run", action="store_true", help="explicitly launch the scientific run")
    args = parser.parse_args()
    if args.checks and args.run:
        parser.error("choose --checks or --run")
    if args.checks:
        checks(); return
    if args.run:
        try:
            run_science()
        except Exception as exc:
            ROOT.mkdir(parents=True, exist_ok=True)
            (ROOT / "FAILED.json").write_text(json.dumps({"schema": "pair_graph_20_causal_v1_failed", "error": repr(exc)}, ensure_ascii=False, indent=2), encoding="utf-8")
            raise
        return
    print("INERT: use --checks for synthetic toy checks or --run to explicitly launch the frozen scientific run")


if __name__ == "__main__":
    mp.freeze_support()
    main()
