"""Frozen direct-model experiment worker; same local evidence schema as worker.py."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import joblib
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def metric(y, pred):
    w = np.abs(y-pred).sum(0)/np.abs(y).sum(0)
    return {"wmape_iron": float(w[0]), "wmape_time": float(w[1]), "score": float(100-50*w.sum())}


def inherit_iron(parent, time_prediction):
    out = np.asarray(parent, float).copy()
    out[:, 1] = time_prediction
    if not np.isfinite(out).all() or (out <= 0).any():
        raise FloatingPointError("Nonpositive/nonfinite direct prediction")
    return out


def check_time(root):
    settings = json.loads((root/"SETTINGS.json").read_text("utf-8"))
    if (root/"STOP").exists() or datetime.now(timezone.utc) >= datetime.fromisoformat(settings["stop_at"]):
        raise InterruptedError("Authorized research time ended")


def augment_bank(raw, bank, parent):
    """Query features from independent fitted experts; no target argument."""
    raw,bank,parent=[np.asarray(z,float) for z in (raw,bank,parent)]
    if bank.ndim!=2 or len(raw)!=len(bank) or parent.shape!=(len(raw),2):
        raise ValueError('Expert-bank row/shape mismatch')
    if not np.isfinite(bank).all() or (parent[:,1]<=0).any():
        raise ValueError('Invalid expert bank or parent')
    return np.column_stack([raw,(bank-parent[:,1,None])/parent[:,1,None]])


def run(job_path):
    job = json.loads(Path(job_path).read_text("utf-8"))
    root, source = Path(job["root"]), Path(job["source_dir"])
    started, cpu_started = time.monotonic(), time.process_time()
    dataset = root/"data/dataset.npz"
    if sha(dataset) != job["dataset_hash"]:
        raise ValueError("Dataset hash mismatch")
    for name, digest in job["source_files"].items():
        if sha(source/name) != digest:
            raise ValueError("Frozen source mismatch: "+name)
    spec = importlib.util.spec_from_file_location("alternative", source/"alternative.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["alternative"] = module
    spec.loader.exec_module(module)
    structural=job['config']['family'] in ('local_residual','honest_forest','sparse_symbolic','projection_residual','paired_component','conditional_component','ordinal_residual','conditional_denoising')
    if structural:
        extra_name=({'ordinal_residual':'ordinal_models','conditional_denoising':'denoising_models'}.get(job['config']['family'])
                    or ('control_variate_models' if job['config']['family'] in ('paired_component','conditional_component') else 'structural_alternatives'))
        extra_spec=importlib.util.spec_from_file_location(extra_name,source/(extra_name+'.py'))
        extra_module=importlib.util.module_from_spec(extra_spec)
        sys.modules[extra_name]=extra_module;extra_spec.loader.exec_module(extra_module)
    with np.load(dataset, allow_pickle=False) as z:
        x, y, names = z["X"].copy(), z["y"].copy(), z["names"].tolist()
    config, seed = job["config"], int(job["seed"])
    artifact = root/"artifacts"/job["job_id"]
    artifact.mkdir(parents=True, exist_ok=True)
    rows = []
    for fold in job["folds"]:
        check_time(root)
        begun = time.monotonic()
        if sha(fold["parent_path"]) != fold["parent_hash"] or sha(fold["parent_metadata"]) != fold["parent_metadata_hash"]:
            raise ValueError("Parent bundle hash mismatch")
        pm = json.loads(Path(fold["parent_metadata"]).read_text("utf-8"))
        if pm['prediction_sha256']!=fold['parent_hash']:raise ValueError('Parent metadata prediction hash mismatch')
        if pm["parent_recipe_hash"] != job["parent_recipe_hash"] or pm["contract"]["protocol_sha256"] != job["protocol_hash"] or pm["contract"]["dataset_sha256"] != job["dataset_hash"]:
            raise ValueError("Parent comparison context mismatch")
        with np.load(fold["parent_path"], allow_pickle=False) as z:
            a, b, tr, va = [z[k].astype(int) for k in ("selection_train_idx", "selection_valid_idx", "train_idx", "valid_idx")]
            pa, pb, ptr, pv = [z[k].copy() for k in ("selection_train_oof", "selection_valid_pred", "train_oof", "valid_pred")]
        if np.intersect1d(a, b).size or np.intersect1d(tr, va).size or not np.array_equal(np.sort(np.r_[a,b]), np.sort(tr)):
            raise ValueError("Invalid nested split")
        xa,xb,xtr,xva=x[a],x[b],x[tr],x[va]
        fold_names=list(names)
        if config.get('input_view')=='canonical_expert_bank':
            if sha(fold['bank_path'])!=fold['bank_hash'] or sha(fold['bank_metadata'])!=fold['bank_metadata_hash']:
                raise ValueError('Canonical expert-bank hash mismatch')
            bm=json.loads(Path(fold['bank_metadata']).read_text('utf-8'))
            if bm['parent_prediction_sha256']!=fold['parent_hash'] or bm['dataset_sha256']!=job['dataset_hash']:
                raise ValueError('Expert-bank parent/dataset context mismatch')
            with np.load(fold['bank_path'],allow_pickle=False) as z:
                for key,ix in [('selection_train_idx',a),('selection_valid_idx',b),('train_idx',tr),('valid_idx',va)]:
                    if not np.array_equal(z[key],ix):raise ValueError('Expert-bank order mismatch')
                xa=augment_bank(xa,z['selection_train_bank'],pa)
                xb=augment_bank(xb,z['selection_valid_bank'],pb)
                xtr=augment_bank(xtr,z['train_oof_bank'],ptr)
                xva=augment_bank(xva,z['valid_bank'],pv)
            fold_names+=['expert_delta_'+name for name in bm['bank_names']]
        if structural:
            selected=extra_module.fit_predict(config,xa,y[a],pa,xb,pb,fold_names,seed,
                selection_y=y[b],callback=lambda:check_time(root))
            final=extra_module.fit_predict(config,xtr,y[tr],ptr,xva,pv,fold_names,seed,
                selected_settings=selected['selected_settings'],callback=lambda:check_time(root))
            pred,train_pred,selection_pred=final['prediction'],final['train_prediction'],selected['prediction']
        else:
            selected = module.fit_predict(config, x[a], y[a, 1], x[b], names, selection_x=x[b], selection_y=y[b, 1], callback=lambda: check_time(root))
            final = module.fit_predict(config, x[tr], y[tr, 1], x[va], names, iterations=selected["selected_iterations"], callback=lambda: check_time(root))
            pred = inherit_iron(pv, final["prediction"])
            train_pred = inherit_iron(ptr, final["train_prediction"])
            selection_pred = inherit_iron(pb, selected["selection_prediction"])
        fm, baseline, tm, sm = metric(y[va], pred), metric(y[va], pv), metric(y[tr], train_pred), metric(y[b], selection_pred)
        curves_path = artifact/f"{fold['id']}_curves.json"
        save(curves_path, {"selection": selected["curves"], "refit": final["curves"], "selected_iteration": selected["selected_iterations"], "outer_labels_used_for_selection": False})
        pred_path = artifact/f"{fold['id']}_predictions.npz"
        np.savez_compressed(pred_path, valid_idx=va, train_idx=tr, selection_train_idx=a, selection_valid_idx=b,
                            pred=pred, truth=y[va], parent=pv, train_pred=train_pred, train_parent=ptr,
                            selection_pred=selection_pred, selection_truth=y[b], selection_parent=pb)
        model_path = artifact/f"{fold['id']}_model.joblib"
        joblib.dump(final["model"], model_path, compress=3)
        transform_path = artifact/f"{fold['id']}_transform.json"
        save(transform_path, final["model"].transform_manifest())
        # Verify the saved deployable model, not just an in-memory prediction.
        reload_pred = joblib.load(model_path).predict(xva,pv) if structural else joblib.load(model_path).predict(x[va])
        if not np.array_equal(reload_pred, final["prediction"]):
            raise ValueError("Saved direct model prediction drift")
        target_index=int(config.get('target_index',1));metric_name='wmape_iron' if target_index==0 else 'wmape_time'
        row = {k: job[k] for k in ("experiment_id", "parent_id", "family", "proposal", "hypothesis", "structural_edit", "source_hash", "protocol_hash", "parent_recipe_hash", "seed", "claims_scope", "observed_history_ids", "experiment_order")}
        row.update({"job_id": job["job_id"], "split": fold["id"], "status": "completed", "protocol_valid": True,
                    "expected_splits": [f["id"] for f in job["folds"]],
                    "metrics": {"metric_name": metric_name, "direction": "lower", "unit": "fraction", "train": tm[metric_name], "select": sm[metric_name], "test": fm[metric_name], "parent_test": baseline[metric_name], "train_full": tm, "select_full": sm, "test_full": fm, "parent_full": baseline, "score_delta_vs_same_local_parent": fm["score"]-baseline["score"]},
                    "selected_epochs": selected["selected_iterations"], "selected_iterations": selected["selected_iterations"],
                    "curves_path": str(curves_path), "predictions_path": str(pred_path), "prediction_hash": sha(pred_path),
                    "model_path": str(model_path), "model_hash": sha(model_path), "transform_path": str(transform_path),
                    "same_weights_step_ablation": {}, "compute_cost": {"wall_seconds": time.monotonic()-begun},
                    "fit_target":("Original log target with OOF other-target prediction as a fitted covariate" if config['family']=='conditional_component' else ("Training-only cross-target denoised label; fixed historical function class" if config['family']=='paired_component' else ("raw target sparse formula" if config['family']=='sparse_symbolic' else 'Honest OOF parent residual'))) if structural else ("log Time with fixed historical spline basis; no parent predictions" if config['family']=='robust_log_spline' else "raw Time; no parent predictions or residual targets"),
                    "deterministic_model":config['family'] not in ('honest_forest','ordinal_residual','conditional_denoising') or (config['family']=='ordinal_residual' and config.get('body_family')=='histogram'),
                    "selected_settings":selected.get('selected_settings'),
                    "train_metric_context": "direct model fitted on outer train; training fit is not unseen performance",
                    "created_at": job["created_at"], "finished_at": datetime.now(timezone.utc).isoformat()})
        if config['family']=='ordinal_residual':
            row['fit_target']='Fit-only ordinal distribution of log target / independently OOF predicted parent'
            if config.get('body_family') not in ('mlp','histogram'):
                row['same_weights_step_ablation']={str(steps):metric(y[va],final['model'].predict_with_steps(xva,pv,steps)) for steps in (0,3)}
        if config['family']=='conditional_denoising':
            row['fit_target']='Known Gaussian perturbation of independently OOF log target error; query error inferred without labels'
            model=final['model']
            row['same_weights_step_ablation']={'target_'+str(s):metric(y[va],model.predict_with_steps(xva,pv,s)) for s in (0,1,4)}
            if config.get('body_family')!='mlp':
                row['same_weights_step_ablation'].update({'pc_'+str(s)+'_target_'+str(config.get('target_steps',4)):metric(y[va],model.predict_with_steps(xva,pv,latent_steps=s)) for s in (0,3)})
        save(root/"results"/f"{job['experiment_id']}__{seed}__{fold['id']}.json", row)
        rows.append(row)
        print(json.dumps({"job": job["job_id"], "fold": fold["id"], "iterations": selected["selected_iterations"], "metrics": row["metrics"]}, ensure_ascii=False), flush=True)
    save(artifact/"DONE.json", {"job_id": job["job_id"], "status": "completed", "folds": [r["split"] for r in rows], "wall_seconds": time.monotonic()-started, "cpu_seconds": time.process_time()-cpu_started})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--job", required=True)
    run(p.parse_args().job)
