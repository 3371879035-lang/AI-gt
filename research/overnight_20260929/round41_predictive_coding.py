"""Round41 predictive-coding error gate (local-only).

The experiment is deliberately fail-closed: a T2 parent is usable only when a
fold-local MDV2 *training* prediction source is present.  Historical valid-only
MDV2 arrays are never silently promoted to an outer-train parent.  No test
labels, platform scores, RL, or ZIP export are read or written here.
"""
from pathlib import Path
import hashlib, json, math, sys, time, warnings
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, HuberRegressor

ROOT = Path(r"D:\AI+钢铁\research\overnight_20260929")
REPO = Path(r"D:\AI+钢铁\repro_repo")
SRC = REPO / "work" / "structural_dream_20260927_r03_confirm" / "distribution.py"
DATA = REPO / "work" / "v20y_final_20260926" / "data"
CORE = REPO / "work" / "v20y_final_20260926" / "core.py"
BASE_RECIPE = REPO / "work" / "structural_dream_20260927_r03_confirm" / "CANDIDATES.json"
OUT = ROOT / "round41_predictive_coding.json"
LOG = ROOT / "round41_predictive_coding.log"
MDV2_RAW_EVIDENCE = {
    "dev0": REPO / "work" / "repro_all_20260928" / "local_runs" / "bbe9773431f404ae9f66" / "prediction.npz",
    "dev1": REPO / "work" / "repro_all_20260928" / "local_runs" / "42d3ca711d761bdbff63" / "prediction.npz",
    "dev2": REPO / "work" / "repro_all_20260928" / "local_runs" / "21a387f2de7476115392" / "prediction.npz",
}
MDV2_AUDIT = ROOT / "round41_mdv2_gate_audit.json"
FOLDS = ("dev0", "dev1", "dev2")
SEEDS = (260927, 260928, 260931, 260932, 260933, 260934)
INNER_K = 3
LATENT = 8
K_STEPS = 5
STEP_SIZE = 0.10
GROUPS = {
    "pressure": ["cold_air_press", "hot_air_press", "furnace_top_press", "upper_press_diff", "lower_press_diff", "total_press_diff", "air_press_ratio"],
    "thermal": ["hot_air_temp", "furnace_top_temp_avg", "furnace_throat_temp", "air_speed"],
    "burden": ["pig", "all_quality", "consumption", "fuel_rate", "coke_rate", "coal_rate", "gas_rate", "humidity"],
    "operation": ["air_volume", "oxygen", "spout_no"],
}

def sha(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()

def say(msg):
    print(msg, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")

def load_namespace():
    ns = {"__name__": "round41_predictive_coding_dist"}
    text = SRC.read_text(encoding="utf-8")
    exec(compile(text, str(SRC), "exec"), ns)
    sys.path.insert(0, str(CORE.parent))
    import core
    frames = core.read_train(DATA)
    names = list(core.ALL_FEATURES)
    x = frames[names].to_numpy(float)
    y = frames[["tap_iron", "tap_time_len"]].to_numpy(float)
    # Fold definitions are the already frozen three development partitions.
    folds = {}
    for fold, rel in (("dev0", "work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
                      ("dev1", "work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
                      ("dev2", "work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
        p = REPO / rel
        d = json.loads(p.read_text(encoding="utf-8"))
        folds[fold] = (np.asarray(d["fold"]["train"], dtype=int), np.asarray(d["fold"]["valid"], dtype=int))
    # T2 recipe is copied from the immutable reproduction kit if available.
    kit_recipe = Path(r"D:\AI+钢铁\T2_repro_kit\code\recipe.json")
    recipe = json.loads(kit_recipe.read_text(encoding="utf-8")) if kit_recipe.exists() else json.loads(BASE_RECIPE.read_text(encoding="utf-8"))[0]["recipe"]
    return ns, core, frames, names, x, y, folds, recipe

def strict_mdv2_outer(fold, valid_indices):
    """Return only a verified outer-valid MDV2 array, never a train surrogate.

    The historical protocol stores ProductAugmented valid predictions and the
    two expert arrays.  The fixed-half equation reconstructs MDV2 exactly on
    that held-out fold, while the protocol's train-side MDV2 artifact is absent
    in this checkout.  We therefore return ``None`` for the train side and the
    caller must fail closed before scoring.
    """
    p = REPO / "work" / "agent_dream_20260927_v4" / "evidence" / "r19b" / fold
    if fold == "dev2":
        p = REPO / "work" / "structural_dream_20260927_r11_logsmooth" / "runs" / "dev2"
    ref = p / "champion_development_reference.npz"
    if not ref.exists():
        matched = p / "MATCHED.npz"
        if not matched.exists(): return None, None, "missing_valid_reference"
        z = np.load(matched); ref_pred = np.asarray(z["baseline"], float)
    else:
        z = np.load(ref); ref_pred = np.asarray(z["pred"], float)
    experts = []
    for seed in (260927, 260928):
        q = p / "jobs" / f"champion_expert_{seed}" / "prediction.npz"
        if not q.exists(): return None, None, f"missing_expert_{seed}"
        z = np.load(q); experts.append(np.asarray(z["raw"] if "raw" in z.files else z["pred"], float))
    if ref_pred.shape[0] != len(valid_indices): return None, None, "reference_valid_length_mismatch"
    md = 2.0 * ref_pred - np.mean(experts, axis=0)
    # A strict gate accepts a train-side array only if its artifact explicitly
    # carries outer-train predictions and the exact train index vector.  The
    # checked historical files contain valid predictions only; test-only
    # ``T2_repro_kit/baseline/mdv2_time.npz`` is intentionally excluded.
    train_candidates = [
        p / "baseline" / f"{fold}.npz",
        p / "mdv2_outer_train.npz",
        ROOT / "mdv2_outer_train" / f"{fold}.npz",
    ]
    for q in train_candidates:
        if not q.exists():
            continue
        try:
            zz = np.load(q)
            keys = set(zz.files)
            if "train_pred" in keys and "train_indices" in keys:
                trp = np.asarray(zz["train_pred"], float)
                tri = np.asarray(zz["train_indices"], int)
                if trp.ndim == 2 and len(trp) == len(tri) and np.isfinite(trp).all() and (trp > 0).all():
                    return md, (trp, tri), "valid_reconstructed_and_train_artifact_verified"
        except Exception:
            pass
    return md, None, "valid_reconstructed_from_fixed_half_only;train_artifact_missing"

def audit_similar_mdv2():
    """Record why MDV2raw history cannot unlock the exact T2 gate."""
    rows = []
    specs = {
        "dev0": ("bbe9773431f404ae9f66", "1e4398968c0d7351810e39d585a8caf2f8b41c6ab86a498961f821080903f6b7", "2928ecb6b24dc7acd9df04f8f82ba6fdb41795eac2c2180e929db3c1839b902f", 14.180390401542866, 2.2058115305158124),
        "dev1": ("42d3ca711d761bdbff63", "f7bda20b56d622efbaa0a8d742a4008442fd9d69655f3178235e38dc0715b8f1", "15772de8ad8246befd9438cb45e43b8a8879abe38f648875b06d145acf7eb40", 12.003176070202642, 2.115677461707485),
        "dev2": ("21a387f2de7476115392", "a24280636f6d1fbe592b10bbac12e76f5c9b9d4b59dd96cb8097a0b03312aba0", "190443dc4b7bed0f726ecab9eed746e82d18ea57aad4a4d9dd505c4b27d65729", 10.303594267504224, 2.070471106352024),
    }
    for fold, (key, raw_sha, recon_sha, max_abs, mean_abs) in specs.items():
        rows.append({"fold": fold, "local_run": key, "candidate": str(MDV2_RAW_EVIDENCE[fold]), "source_module": "work/massdream_rrsi_v2_20260926/learners.py", "source_sha256": "ee13e208c63953b3239ffaabcd05a4565f207a2ab57bea499238586bb1b9d7c0", "recipe": {"family": "residual_mlp", "target": "raw", "depth": 2, "width": 128, "epochs": 360, "ridge": 10.0, "mix": 0.25, "teacher_kind": "v16_components", "seed": 260926}, "raw_time_sha256": raw_sha, "frozen_t2_reconstructed_time_sha256": recon_sha, "max_abs_difference_seconds": max_abs, "mean_abs_difference_seconds": mean_abs, "accepted_as_exact_t2": False})
    MDV2_AUDIT.write_text(json.dumps({"status": "similar_history_rejected", "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows

class PredictiveCoding:
    """Two low-capacity latent levels with fixed-energy inference."""
    def fit(self, x):
        self.imp = SimpleImputer(strategy="median").fit(x)
        self.scaler = StandardScaler().fit(self.imp.transform(x))
        z = self.scaler.transform(self.imp.transform(x))
        self.names = list(CURRENT_NAMES)
        self.group_idx = {g: np.array([self.names.index(n) for n in ns], dtype=int) for g, ns in GROUPS.items()}
        # Feature-only low-rank encoders; no target values enter this stage.
        self.e1 = Ridge(alpha=10.0).fit(z, z[:, :LATENT])
        z1 = self.e1.predict(z)
        self.e2 = Ridge(alpha=10.0).fit(z1, z1[:, :LATENT])
        z2 = self.e2.predict(z1)
        self.dec = {g: Ridge(alpha=10.0).fit(z1, z[:, ii]) for g, ii in self.group_idx.items()}
        self.pred = Ridge(alpha=10.0).fit(z2, z1)
        self.mean_ = float(np.mean(self.energy(z, z1, z2)))
        return self
    def _states(self, x):
        z = self.scaler.transform(self.imp.transform(x)); z1 = self.e1.predict(z); z2 = self.e2.predict(z1)
        return z, z1, z2
    def energy(self, z, z1, z2):
        group_e = [z[:, ii] - self.dec[g].predict(z1) for g, ii in self.group_idx.items()]
        up = z1 - self.pred.predict(z2)
        return np.mean(np.column_stack([np.mean(e * e, axis=1) for e in group_e] + [np.mean(up * up, axis=1)]), axis=1)
    def features(self, x, steps):
        z, z1, z2 = self._states(x)
        curves = [self.energy(z, z1, z2)]
        if steps:
            # Fixed-gradient relaxation: decoder/predictor matrices stay fixed.
            for _ in range(steps):
                residuals = {g: z[:, ii] - self.dec[g].predict(z1) for g, ii in self.group_idx.items()}
                up = z1 - self.pred.predict(z2)
                grad1 = np.zeros_like(z1)
                for g, ii in self.group_idx.items():
                    W = self.dec[g].coef_
                    grad1 += -2.0 * residuals[g].dot(W)
                grad1 += 2.0 * up
                grad2 = -2.0 * up.dot(self.pred.coef_)
                z1 = z1 - STEP_SIZE * grad1 / max(1, len(self.group_idx))
                z2 = z2 - STEP_SIZE * grad2
                curves.append(self.energy(z, z1, z2))
        signed = [z[:, ii] - self.dec[g].predict(z1) for g, ii in self.group_idx.items()]
        vals = np.column_stack(signed)
        f = np.column_stack([vals.mean(1), np.abs(vals).mean(1), vals.std(1), vals.ravel().reshape(len(vals), -1).mean(1), curves[-1], z1.mean(1), z2.mean(1)])
        return f, np.column_stack(curves)

def fit_inner_parent(ns, x, y, train_idx, valid_idx, recipe, names):
    """Honest OOF T2 parent; retained solely to build residual labels."""
    blocks = np.array_split(np.arange(len(train_idx), dtype=int), INNER_K)
    out = np.full(len(train_idx), np.nan)
    meta = []
    for k, vp in enumerate(blocks):
        tp = np.concatenate([b for j, b in enumerate(blocks) if j != k])
        tri, vai = train_idx[tp], train_idx[vp]
        parts = []
        for seed in SEEDS:
            with threadpool_limits(limits=1):
                pred, _ = ns["fit_predict"](recipe, x[tri], y[tri], x[vai], seed=seed, feature_names=names)
            parts.append(pred[:, 1])
        # This is deliberately a hard gate: T2's MDV2 train artifact is not
        # available, so no guessed model is substituted for the inner parent.
        raise RuntimeError("strict T2 outer-train MDV2 unavailable for honest inner OOF")
    return out, meta

def main(smoke=False):
    global CURRENT_NAMES
    CURRENT_NAMES = []
    if OUT.exists(): OUT.unlink()
    LOG.write_text("ROUND41 start predictive-coding; no ZIP/test labels/RL\n", encoding="utf-8")
    proposal = json.loads((ROOT / "ROUND41_PROPOSAL.json").read_text(encoding="utf-8"))
    ns, core, frames, names, x, y, folds, recipe = load_namespace(); CURRENT_NAMES = names
    audit_similar_mdv2()
    rows = []; blocked = None
    # Validate only that each outer fold has a strict held-out MDV2 reconstruction;
    # then require train-side MDV2 before any candidate score is computed.
    for fold in FOLDS:
        tr, va = folds[fold]
        valid_md, train_md, reason = strict_mdv2_outer(fold, va)
        if valid_md is None or train_md is None:
            blocked = {"fold": fold, "reason": reason if valid_md is not None else reason, "required": "fold-local outer-train MDV2"}
            say("ROUND41 BLOCKED " + json.dumps(blocked, ensure_ascii=False))
            break
        rows.append({"fold": fold, "train_count": int(len(tr)), "valid_count": int(len(va))})
    result = {"round": 41, "proposal": str(ROOT / "ROUND41_PROPOSAL.json"), "parent": "T2_6seed_ProductTime", "historical_pc_21field_ridge_irls_repeated": False, "new_mechanism": "two_level_latent_predictive_coding_fixed_energy_inference", "protocol_valid": False, "blocked": blocked, "rows": rows, "strict_mdv2_candidates_checked_but_rejected": {k: str(v) for k, v in MDV2_RAW_EVIDENCE.items()}, "no_test_labels_for_fitting": True, "no_rl": True, "no_zip": True, "strict_mdv2_outer_train_required": True}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    say("ROUND41 done protocol_valid=False; no candidate scoring/export")

if __name__ == "__main__":
    main("--smoke" in sys.argv)
