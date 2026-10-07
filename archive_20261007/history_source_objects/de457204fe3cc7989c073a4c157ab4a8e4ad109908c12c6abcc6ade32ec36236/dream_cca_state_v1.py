from __future__ import annotations

"""One fixed two-view CCA test. Workers never open dataset or scorer labels.

The orchestrator makes train-only capsules, workers fit closed-form states,
then distinct scorer processes open held labels only after seals exist.
Frozen inherited W07 train_oof is 3-fold, whereas decoder cross-fit is 5-fold;
this is disclosed and is not called a fully refitted nested W07 experiment.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "dream_cca_state_v1"
DATA = Path(r"D:\AI+钢铁4\research\dual_oof5_v1\remote_package")
SEED, RANK, EPS, RIDGE, SHRINK, CLIP, C, GATE = 260927, 2, 1e-6, 1.0, .25, .025, .35, 1e-5
A_NAMES = ["air_volume", "oxygen", "coal_rate", "coke_rate", "fuel_rate", "gas_rate", "consumption", "all_quality", "pig"]
B_NAMES = ["cold_air_press", "hot_air_press", "furnace_top_press", "upper_press_diff", "lower_press_diff", "total_press_diff", "air_press_ratio", "furnace_top_temp_avg", "hot_air_temp", "air_speed", "furnace_throat_temp"]

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def wmape(p, y):
    return np.abs(p-y).sum(0) / np.abs(y).sum(0)

def invsqrt(cov):
    e, v = np.linalg.eigh(cov)
    return (v * (1 / np.sqrt(np.maximum(e, 0) + EPS))) @ v.T

def cca_fit(x, ia, ib):
    a, b = x[:, ia], x[:, ib]
    ma, mb, sa, sb = a.mean(0), b.mean(0), a.std(0), b.std(0)
    sa = np.where(sa > 1e-12, sa, 1.0); sb = np.where(sb > 1e-12, sb, 1.0)
    a, b = (a-ma)/sa, (b-mb)/sb
    wa, wb = invsqrt(a.T@a/len(a)), invsqrt(b.T@b/len(b))
    u, s, vt = np.linalg.svd(wa@(a.T@b/len(a))@wb, full_matrices=False)
    la, lb = wa@u[:, :RANK], wb@vt.T[:, :RANK]
    # Paired singular vectors share a sign. Largest absolute coefficient in
    # their concatenated physical loadings is positive; correlation preserved.
    signs = []
    for k in range(RANK):
        joint = np.r_[la[:, k], lb[:, k]]
        sign = 1. if joint[np.argmax(np.abs(joint))] >= 0 else -1.
        la[:, k] *= sign; lb[:, k] *= sign; signs.append(sign)
    return dict(ia=ia, ib=ib, mean_a=ma, mean_b=mb, scale_a=sa, scale_b=sb,
                load_a=la, load_b=lb, cca_singular=s[:RANK], sign=np.asarray(signs))

def design(x, state, spout):
    za = ((x[:, state["ia"]]-state["mean_a"])/state["scale_a"])@state["load_a"]
    zb = ((x[:, state["ib"]]-state["mean_b"])/state["scale_b"])@state["load_b"]
    cat = x[:, spout]
    if not np.all(np.isin(cat, [1., 2.])):
        raise ValueError("Canonical spout category must be 1 or 2")
    return np.column_stack([za, zb, za-zb, za*zb, cat == 1., cat == 2.])

def fit(x, y, p, ia, ib, spout):
    if not np.all(y > 0) or not np.all(p > 0):
        raise ValueError("Positive training truth and frozen parent required")
    state = cca_fit(x, ia, ib)
    phi = design(x, state, spout); mu = phi.mean(0); q = phi-mu
    du = np.log(y[:, 1])-np.log(p[:, 1])
    dv = np.log(y[:, 0])-C*np.log(y[:, 1])-np.log(p[:, 0])+C*np.log(p[:, 1])
    coef = np.linalg.solve(q.T@q + RIDGE*np.eye(q.shape[1]), q.T@np.column_stack([du, dv]))
    mean_corr = (SHRINK*q@coef).mean(0)
    state.update(phi_mean=mu, coef=coef, correction_mean=mean_corr, spout=np.array(spout))
    return state

def predict(x, p, state):
    corr = SHRINK*(design(x, state, int(state["spout"]))-state["phi_mean"])@state["coef"]-state["correction_mean"]
    clipped = np.abs(corr) > CLIP
    corr_c = np.clip(corr, -CLIP, CLIP)
    pred = np.column_stack([p[:, 0]*np.exp(corr_c[:, 1]+C*corr_c[:, 0]), p[:, 1]*np.exp(corr_c[:, 0])])
    if not np.all(np.isfinite(pred)) or not np.all(pred > 0):
        raise ArithmeticError("Nonfinite/nonpositive predictions")
    return pred, corr, clipped

def worker(capsule, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    z = np.load(capsule, allow_pickle=False)
    assert set(z.files) == {"xfit", "yfit", "pfit", "xquery", "pquery", "fit_idx", "query_idx", "ia", "ib", "spout"}
    with threadpool_limits(limits=1):
        state = fit(z["xfit"], z["yfit"], z["pfit"], z["ia"], z["ib"], int(z["spout"]))
        pred, corr, clip = predict(z["xquery"], z["pquery"], state)
        _, train_corr, train_clip = predict(z["xfit"], z["pfit"], state)
        np.savez_compressed(out/"state.npz", **state)
        restored = dict(np.load(out/"state.npz", allow_pickle=False))
        pred2, corr2, clip2 = predict(z["xquery"], z["pquery"], restored)
        exact = bool(np.array_equal(pred, pred2) and np.array_equal(corr, corr2) and np.array_equal(clip, clip2))
        if not exact: raise ArithmeticError("State restoration is not exact")
        np.savez_compressed(out/"prediction.npz", query_idx=z["query_idx"], parent=z["pquery"], candidate=pred, correction=corr, clip=clip)
    seal = dict(schema="dream_cca_worker_seal_v1", source_sha256=sha(__file__), capsule_sha256=sha(capsule),
                state_sha256=sha(out/"state.npz"), prediction_sha256=sha(out/"prediction.npz"),
                query_truth_present=False, state_restore_exact=exact,
                fit_rows=len(z["xfit"]), query_rows=len(z["xquery"]),
                query_clip_any_rate=float(clip.any(1).mean()), fit_clip_any_rate=float(train_clip.any(1).mean()),
                query_clip_coordinate_rates=clip.mean(0).tolist(),
                zero_mean_fit_correction=train_corr.mean(0).tolist(),
                product_coefficients=state["coef"][6:8].tolist(),
                product_coefficient_signs=np.sign(state["coef"][6:8]).astype(int).tolist(),
                cca_correlations=state["cca_singular"].tolist(),
                optimizer_state="not_applicable_closed_form_ridge", rng_state="no_random_draws_in_worker",
                sampler_state="all_fit_rows_once_in_closed_form", sign_rule="joint_A_B_max_abs_loading_positive")
    write(out/"SEAL.json", seal)

def scorer(labels, out):
    out = Path(out)
    seal = json.loads((out/"SEAL.json").read_text(encoding="utf-8"))
    assert seal["prediction_sha256"] == sha(out/"prediction.npz")
    z = np.load(out/"prediction.npz", allow_pickle=False)
    q = np.load(labels, allow_pickle=False)
    assert set(q.files) == {"query_idx", "yquery"}
    assert np.array_equal(z["query_idx"], q["query_idx"])
    y = q["yquery"]
    base, child = wmape(z["parent"], y), wmape(z["candidate"], y)
    gains = base-child
    result = dict(wmape_parent=base.tolist(), wmape_candidate=child.tolist(), gain_vs_parent=gains.tolist(),
                  both_gain_gate=bool(np.all(gains >= GATE)), prediction_sha256=seal["prediction_sha256"],
                  labels_sha256=sha(labels), labels_opened_after_seal=True,
                  clipping_gate=bool(seal["fit_clip_any_rate"] <= .01 and seal["query_clip_any_rate"] <= .01))
    write(out/"SCORE.json", result)

def child(mode, *args):
    env = os.environ.copy(); env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONHASHSEED=str(SEED))
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), mode, *map(str,args)], env=env, check=True)

def capsule(folder, xfit, yfit, pfit, xquery, pquery, fit_idx, query_idx, yquery, ia, ib, spout):
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder/"worker_input.npz", xfit=xfit, yfit=yfit, pfit=pfit, xquery=xquery, pquery=pquery,
                        fit_idx=fit_idx, query_idx=query_idx, ia=ia, ib=ib, spout=spout)
    np.savez_compressed(folder/"scorer_labels.npz", query_idx=query_idx, yquery=yquery)

def run_outer(dev, ds, protocol):
    start = time.time(); folder = RUN/f"dev{dev}"
    parent_file = DATA/"parents_w07"/f"dev{dev}"/"predictions.npz"
    par = np.load(parent_file, allow_pickle=False)
    tr, va = par["train_idx"], par["valid_idx"]
    assert np.array_equal(tr, protocol["splits"][f"dev{dev}"]["train"])
    assert np.array_equal(va, protocol["splits"][f"dev{dev}"]["valid"])
    x, y = ds["X"].astype(float), ds["y"].astype(float)
    names = [str(n) for n in ds["names"]]
    ia, ib = np.array([names.index(n) for n in A_NAMES]), np.array([names.index(n) for n in B_NAMES])
    spout = names.index("spout_no")
    results, signs = [], []
    p = par["train_oof"].astype(float)
    splits = list(KFold(5, shuffle=True, random_state=SEED).split(tr))
    write(folder/"INNER_SPLITS.json", dict(seed=SEED, folds=[dict(fit_idx=tr[a].tolist(), held_idx=tr[b].tolist()) for a,b in splits]))
    for k, (a,b) in enumerate(splits):
        inner = folder/f"inner{k}"
        capsule(inner, x[tr[a]], y[tr[a]], p[a], x[tr[b]], p[b], tr[a], tr[b], y[tr[b]], ia, ib, spout)
        child("worker", inner/"worker_input.npz", inner)
        child("score", inner/"scorer_labels.npz", inner)
        r = json.loads((inner/"SCORE.json").read_text(encoding="utf-8")); r["inner"] = k
        results.append(r)
        seal = json.loads((inner/"SEAL.json").read_text(encoding="utf-8")); signs.append(seal["product_coefficient_signs"])
    gains = np.array([r["gain_vs_parent"] for r in results])
    # The proposal does not supply matched repeated parent controls. Do not
    # silently fabricate their variability or lower that admission threshold.
    hard = bool(all(r["both_gain_gate"] and r["clipping_gate"] for r in results))
    stable = bool(np.all(np.array(signs) == np.array(signs)[0]))
    rep = dict(dev=dev, inner_folds=results, inner_mean_gain=gains.mean(0).tolist(),
               inner_all_folds_dual_gate=hard, inner_product_sign_stable=stable,
               matched_parent_control_std=None, matched_parent_variability_gate="UNAVAILABLE_FAIL_CLOSED",
               inner_gate=False, outer_evaluated=False, outer_gain=None,
               decision="STOP_INNER_DUAL_GATE" if not hard else "STOP_INNER_PRODUCT_SIGN" if not stable else "STOP_CONTROL_VARIABILITY_UNSPECIFIED",
               parent_sha256=sha(parent_file), parent_train_oof_seed=protocol["parent_oof_seed"],
               parent_train_oof_splits=protocol["parent_oof_splits"], decoder_inner_splits=5,
               parent_reference_scope="frozen row-excluded 3-fold OOF; not re-fit inside each five-fold decoder split",
               elapsed_seconds=time.time()-start)
    write(folder/"RESULT.json", rep)
    return rep

def main():
    RUN.mkdir(parents=True, exist_ok=True)
    dataset, protocol_file = DATA/"dataset.npz", DATA/"protocol.json"
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    assert sha(dataset) == protocol["dataset_sha256"]
    ds = np.load(dataset, allow_pickle=True)
    assert set(ds.files) == {"X", "y", "ids", "names", "target_names"}
    assert ds["X"].shape[0] == 2754 and ds["y"].shape == (2754, 2)
    recipe = dict(rank=RANK, whitening_epsilon=EPS, ridge_lambda=RIDGE, shrink=SHRINK, clip=CLIP,
                  target_contrast=C, inner_seed=SEED, inner_splits=5, per_target_gain_minimum=GATE,
                  view_a=A_NAMES, view_b=B_NAMES, humidity_excluded_by_proposal=True,
                  matched_parent_variability_policy="Required control standard deviation absent; fail closed if hard gain gate passes",
                  sign_rule="paired signs from largest absolute concatenated A/B loading",
                  product_sign_policy="all four product coefficient signs identical over five inner folds")
    write(RUN/"FROZEN_RECIPE.json", recipe)
    folds=[]
    for dev in (0,1,2):
        r = run_outer(dev, ds, protocol); folds.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
        if not r["inner_gate"]: break
    report = dict(schema="dream_two_view_cca_state_v1", status="STOPPED_AFTER_DEV0_INNER_GATE", folds=folds,
                  source_sha256=sha(__file__), proposal_sha256=sha(ROOT/"DREAM_PROPOSAL.md"),
                  dataset_sha256=sha(dataset), protocol_sha256=sha(protocol_file), recipe=recipe,
                  candidate_zip_created=False, full_fit_run=False, test_features_opened=False,
                  test_labels_used=False, external_data_used=False, official_feedback_used=False,
                  outer_labels_opened_by_worker=False, outer_labels_scored=False,
                  local_only=True, official_score=None)
    write(ROOT/"DREAM_CCA_STATE_RESULT.json", report)

if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("mode", nargs="?", default="run", choices=["run","worker","score"])
    ap.add_argument("input", nargs="?"); ap.add_argument("out", nargs="?"); args=ap.parse_args()
    if args.mode=="worker": worker(args.input, args.out)
    elif args.mode=="score": scorer(args.input, args.out)
    else: main()
