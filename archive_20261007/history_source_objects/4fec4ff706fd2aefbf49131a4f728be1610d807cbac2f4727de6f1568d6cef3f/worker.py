"""Isolated, source-frozen CPU training. Outer labels never select epochs."""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("PYTHONHASHSEED", "0")
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import time
from datetime import datetime, timezone, timedelta
import numpy as np
import torch
import joblib
from sklearn.preprocessing import StandardScaler


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, p)


def metric(y, p):
    w = np.abs(y-p).sum(0) / np.abs(y).sum(0)
    return {"wmape_iron": float(w[0]), "wmape_time": float(w[1]), "score": float(100-50*w.sum())}


def learning_anchor(parent, config):
    role=config.get("learning_role", "residual")
    if role not in ("residual", "direct_time", "log_time_ratio"):
        raise ValueError("Unknown learning role")
    anchor=np.asarray(parent).copy()
    if role=="direct_time":
        anchor[:,1]=0.
        if config.get('auxiliary_rate_weight',0)>0:anchor[:,0]=0.
    return anchor


def transform_inputs(scaler,x,parent,config):
    return scaler.transform(x,parent) if config.get('input_view')=='parent_context' else scaler.transform(x)


def decode_output(out,parent,scale,offset,config):
    if config.get('learning_role')=='log_time_ratio':
        pred=np.asarray(parent).copy()
        pred[:,1]=parent[:,1]*np.exp(out[:,1]*scale[1]+offset[1])
        return pred
    return learning_anchor(parent,config)+out*scale+offset


def check_time(root):
    config = json.loads((root / "SETTINGS.json").read_text(encoding="utf-8"))
    if (root / "STOP").exists() or datetime.now(timezone.utc) >= datetime.fromisoformat(config["stop_at"]):
        raise InterruptedError("Authorized session end reached")


def fit(model_module, config, seed, x, y, parent, stop_x, stop_y, stop_parent, root, epochs=None, distill_epochs=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    runtime_config=dict(config)
    if config.get('input_view') in ('task_spline_blocks','task_spectral_blocks'):
        from input_views import TaskSplineView,TaskSpectralView
        scaler=(TaskSpectralView if config.get('input_view')=='task_spectral_blocks' else TaskSplineView)(config).fit(x)
        runtime_config['feature_groups']=scaler.groups
    elif config.get('input_view')=='residual_projection':
        from projection import ResidualProjectionView
        scaler=ResidualProjectionView(config).fit(x,np.log(y[:,1]/parent[:,1]))
        runtime_config['feature_groups']=scaler.groups
    elif config.get('input_view')=='parent_context':
        from input_views import ParentContextView
        scaler=ParentContextView(config).fit(x,parent)
        runtime_config['feature_groups']=scaler.groups
    else:scaler = StandardScaler().fit(x)
    tx = torch.tensor(transform_inputs(scaler,x,parent,config), dtype=torch.float32)
    sx = torch.tensor(transform_inputs(scaler,stop_x,stop_parent,config), dtype=torch.float32)
    effective_y=np.asarray(y).copy();noise_manifest=None
    if config.get('paired_denoise',False):
        if config.get('learning_role')!='direct_time' or config.get('auxiliary_rate_weight',0)>0:
            raise ValueError('Paired denoising is defined for complete Time with no rate auxiliary')
        from paired_noise import denoise_targets
        effective_y,noise_manifest=denoise_targets(y,parent,1,True)
    aux_rate=float(config.get('auxiliary_rate_weight',0.))
    if aux_rate>0:
        if config.get('learning_role')!='direct_time':raise ValueError('Rate supervision requires complete Time')
        effective_y[:,0]=y[:,0]/y[:,1]
    residual = effective_y-learning_anchor(parent,config)
    if config.get('learning_role')=='log_time_ratio':
        residual=np.zeros_like(effective_y);residual[:,1]=np.log(y[:,1]/parent[:,1])
    offset = np.zeros(2) if config.get("residual_offset") == "zero" else residual.mean(0)
    scale = np.maximum(residual.std(0), np.abs(effective_y).mean(0)*1e-4)
    if config.get('learning_role')=='log_time_ratio':scale=np.maximum(residual.std(0),1e-4)
    ty = torch.tensor((residual-offset)/scale, dtype=torch.float32)
    weights = np.array(config.get("task_weights", [0.0, 1.0]), float)
    training_weights=weights.copy()
    if aux_rate>0:training_weights[0]=aux_rate
    loss_weights = torch.tensor(training_weights * scale / np.abs(effective_y).mean(0), dtype=torch.float32)
    model = model_module.make_model(runtime_config, tx.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.get("lr", .001)),
                                  weight_decay=float(config.get("weight_decay", .01)))
    rng = np.random.default_rng(seed + 19)
    limit = int(config.get("max_epochs", 240) if epochs is None else epochs)
    patience = int(config.get("patience", 35))
    eval_every = int(config.get("eval_every", 5))
    best, best_epoch, last_improve = float("inf"), 0, 0
    best_state, curves = None, []
    batch = int(config.get("batch_size", 128))
    def predict(tensor, base, steps=None):
        model.eval()
        with torch.no_grad():
            if steps is None:
                out = model(tensor)
            else:
                out = model.forward_with_steps(tensor, steps)
            pred = decode_output(out.cpu().numpy(),base,scale,offset,config)
        pred[:, weights == 0] = base[:, weights == 0]
        return pred
    started = time.monotonic()
    distill_curve=[]; chosen_distill=0
    if config.get('teacher_pretrain',False):
        if config.get('learning_role')!='direct_time':
            raise ValueError('Teacher pretraining is only defined for complete-target learners')
        teacher_y=np.asarray(parent).copy();stop_teacher_y=np.asarray(stop_parent).copy()
        if aux_rate>0:
            teacher_y[:,0]=parent[:,0]/parent[:,1];stop_teacher_y[:,0]=stop_parent[:,0]/stop_parent[:,1]
        teacher=torch.tensor((teacher_y-offset)/scale,dtype=torch.float32)
        stop_teacher=torch.tensor((stop_teacher_y-offset)/scale,dtype=torch.float32)
        mask=torch.tensor(training_weights/training_weights.sum(),dtype=torch.float32)
        distill_limit=int(config.get('max_distill_epochs',600) if distill_epochs is None else distill_epochs)
        distill_best=float('inf'); distill_state=None; last_distill_improve=0
        for epoch in range(1,distill_limit+1):
            if epoch==1 or epoch%eval_every==0:check_time(root)
            model.train()
            order=rng.permutation(len(tx))
            for start in range(0,len(tx),batch):
                idx=order[start:start+batch]
                out=model(tx[idx]);loss=((out-teacher[idx]).square()*mask).sum(1).mean()
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite teacher pretraining loss')
                optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),3.);optimizer.step()
            if epoch%eval_every==0 or epoch==distill_limit:
                model.eval()
                with torch.no_grad():
                    train_teacher_error=float(((model(tx)-teacher).square()*mask).sum(1).mean())
                    select_teacher_error=float(((model(sx)-stop_teacher).square()*mask).sum(1).mean())
                row={'epoch':epoch,'teacher_train_normalized_mse':train_teacher_error,'elapsed_seconds':time.monotonic()-started}
                if distill_epochs is None:row['teacher_selection_normalized_mse']=select_teacher_error
                else:row['stage']='distill_refit_fixed_epochs_no_validation'
                distill_curve.append(row)
                if select_teacher_error<distill_best-1e-8:
                    distill_best=select_teacher_error;chosen_distill=epoch;last_distill_improve=epoch
                    distill_state={k:v.detach().clone() for k,v in model.state_dict().items()}
                if distill_epochs is None and epoch-last_distill_improve>=70:break
        if distill_epochs is None and distill_state is not None:model.load_state_dict(distill_state)
        if distill_epochs is not None:chosen_distill=distill_limit
        # Start the label phase with fresh optimizer moments; teacher epochs are
        # frozen separately by inner selection and repeated on outer fit rows.
        optimizer=torch.optim.AdamW(model.parameters(),lr=float(config.get('lr',.001)),weight_decay=float(config.get('weight_decay',.01)))
    if epochs is None and config.get("evaluate_epoch_zero", False):
        trp, spp = predict(tx,parent),predict(sx,stop_parent)
        tm,sm=metric(y,trp),metric(stop_y,spp)
        best=float((sm["wmape_iron"]*weights[0]+sm["wmape_time"]*weights[1])/weights.sum())
        best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        curves.append({"epoch":0,"train":tm,"select":sm,"selection_objective":best,
                       "initial_parent_equal":bool(np.array_equal(spp,stop_parent)),"elapsed_seconds":0.})
    for epoch in range(1, limit+1):
        if epoch == 1 or epoch % eval_every == 0:
            check_time(root)
        model.train()
        order = rng.permutation(len(tx))
        for start in range(0, len(tx), batch):
            idx = order[start:start+batch]
            pred = model(tx[idx])
            if config.get('learning_role')=='log_time_ratio':
                base_time=torch.tensor(parent[idx,1],dtype=torch.float32)
                true_time=torch.tensor(y[idx,1],dtype=torch.float32)
                raw_time=base_time*torch.exp(pred[:,1]*float(scale[1])+float(offset[1]))
                task_loss=(raw_time-true_time).abs().mean()/float(np.abs(y[:,1]).mean())
            else:task_loss = ((pred-ty[idx]).abs()*loss_weights).sum(1).mean()
            aux = model.auxiliary_loss()
            teacher_penalty=pred.new_zeros(())
            if config.get('teacher_pretrain',False):
                teacher_penalty=((pred-teacher[idx]).square()*mask).sum(1).mean()
            loss = task_loss+float(config.get("aux_weight", 0))*aux+float(config.get('teacher_anchor_weight',0.))*teacher_penalty
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite train loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
            optimizer.step()
        if epoch % eval_every == 0 or epoch == limit:
            trp = predict(tx, parent)
            train_aux=float(model.auxiliary_loss().detach())
            spp = predict(sx, stop_parent)
            select_aux=float(model.auxiliary_loss().detach())
            trm, sm = metric(y, trp), metric(stop_y, spp)
            objective = (sm["wmape_iron"]*weights[0]+sm["wmape_time"]*weights[1])/weights.sum()
            curve_row = {"epoch": epoch, "train": trm, "train_reconstruction":train_aux,"elapsed_seconds": time.monotonic()-started}
            if epochs is None:
                curve_row.update(select=sm, selection_objective=float(objective),select_reconstruction=select_aux)
            else:
                curve_row["stage"] = "refit_fixed_epochs_no_validation"
            curves.append(curve_row)
            if objective < best-1e-9:
                best, best_epoch, last_improve = objective, epoch, epoch
                best_state = {k: v.detach().clone() for k,v in model.state_dict().items()}
            if epochs is None and epoch >= int(config.get("min_epochs", 20)) and epoch-last_improve >= patience:
                break
    if epochs is None:
        model.load_state_dict(best_state)
    else:
        best_epoch = limit
    return {"model": model, "scaler": scaler, "offset": offset, "scale": scale,
            "epochs": best_epoch, "curves": curves, "weights": weights,
            "distill_epochs":chosen_distill,"distill_curves":distill_curve,
            "training_label_noise_transform":noise_manifest,
            "train_pred": predict(tx, parent), "select_pred": predict(sx, stop_parent)}


def predict_fit(fitted, x, parent, steps=None):
    model = fitted["model"]
    model.eval()
    tensor = torch.tensor(transform_inputs(fitted['scaler'],x,parent,model.config), dtype=torch.float32)
    with torch.no_grad():
        out = model(tensor) if steps is None else model.forward_with_steps(tensor, steps)
        pred = decode_output(out.numpy(),parent,fitted['scale'],fitted['offset'],model.config)
    pred[:, fitted["weights"] == 0] = parent[:, fitted["weights"] == 0]
    return pred


def run(job_path):
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    root = Path(job["root"])
    started, cpu_started = time.monotonic(), time.process_time()
    dataset = root / "data/dataset.npz"
    assert sha(dataset) == job["dataset_hash"], "dataset changed"
    source = Path(job["source_dir"])
    for name, digest in job["source_files"].items():
        assert sha(source/name) == digest, f"source changed: {name}"
    spec = importlib.util.spec_from_file_location("frozen_models", source/"models.py")
    model_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model_module)
    with np.load(dataset, allow_pickle=False) as z:
        x, y = z["X"].astype(float), z["y"].astype(float)
    config, seed = job["config"], int(job["seed"])
    artifact = root / "artifacts" / job["job_id"]
    artifact.mkdir(parents=True, exist_ok=True)
    rows = []
    for fold in job["folds"]:
        check_time(root)
        fold_start = time.monotonic()
        parent_path = Path(fold["parent_path"])
        assert sha(parent_path) == fold["parent_hash"], "parent bundle changed"
        assert sha(fold["parent_metadata"])==fold["parent_metadata_hash"],"parent metadata changed"
        parent_meta=json.loads(Path(fold["parent_metadata"]).read_text(encoding="utf-8"))
        assert parent_meta["parent_recipe_hash"]==job["parent_recipe_hash"]
        assert parent_meta["contract"]["protocol_sha256"]==job["protocol_hash"]
        assert parent_meta["contract"]["dataset_sha256"]==job["dataset_hash"]
        assert parent_meta["prediction_sha256"]==fold["parent_hash"]
        with np.load(parent_path, allow_pickle=False) as z:
            a, b = z["selection_train_idx"].astype(int), z["selection_valid_idx"].astype(int)
            tr, va = z["train_idx"].astype(int), z["valid_idx"].astype(int)
            pa, pb = z["selection_train_oof"], z["selection_valid_pred"]
            ptr, pv = z["train_oof"], z["valid_pred"]
        assert not np.intersect1d(a,b).size and not np.intersect1d(tr,va).size
        assert np.array_equal(np.sort(np.r_[a,b]), np.sort(tr))
        assert np.isfinite(pa).all() and np.isfinite(pb).all() and np.isfinite(ptr).all() and np.isfinite(pv).all()
        selected = fit(model_module,config,seed,x[a],y[a],pa,x[b],y[b],pb,root)
        # Refit the selected epoch count. No outer labels enter fit/early stopping.
        final = fit(model_module,config,seed,x[tr],y[tr],ptr,x[tr[:1]],y[tr[:1]],ptr[:1],root,epochs=selected["epochs"],distill_epochs=selected['distill_epochs'])
        pred = predict_fit(final, x[va], pv)
        if not np.isfinite(pred).all() or (pred <= 0).any():
            raise FloatingPointError("candidate contains nonfinite/nonpositive predictions")
        fm, pm = metric(y[va],pred), metric(y[va],pv)
        tm, sm = metric(y[tr],final["train_pred"]), metric(y[b],selected["select_pred"])
        curves_path = artifact/f"{fold['id']}_curves.json"
        save(curves_path, {"selection":selected["curves"],"refit":final["curves"],
                           "distill_selection":selected['distill_curves'],"distill_refit":final['distill_curves'],"selected_distill_epoch":selected['distill_epochs'],
                           "selected_epoch":selected["epochs"], "outer_labels_used_for_selection":False})
        pred_path = artifact/f"{fold['id']}_predictions.npz"
        np.savez_compressed(pred_path, valid_idx=va,train_idx=tr, selection_train_idx=a,selection_valid_idx=b,
                            pred=pred,truth=y[va],parent=pv,train_pred=final["train_pred"],train_parent=ptr,
                            selection_pred=selected["select_pred"],selection_truth=y[b],selection_parent=pb)
        torch.save(final["model"].state_dict(),artifact/f"{fold['id']}_model.pt")
        view_path=None
        if config.get('input_view') in ('task_spline_blocks','task_spectral_blocks','residual_projection','parent_context'):
            view_path=artifact/f"{fold['id']}_input_view.joblib"
            joblib.dump(final['scaler'],view_path,compress=3)
            restored_view=joblib.load(view_path)
            assert np.array_equal(transform_inputs(restored_view,x[va],pv,config),transform_inputs(final['scaler'],x[va],pv,config))
        save(artifact/f"{fold['id']}_transform.json", {"feature_mean":final["scaler"].mean_.tolist(),
             "feature_scale":final["scaler"].scale_.tolist(),"target_offset":final["offset"].tolist(),
             "target_scale":final["scale"].tolist(),"epochs":final["epochs"],"distill_epochs":final['distill_epochs'],"config":final['model'].config,
             "model_n_features":len(final['scaler'].mean_),"training_label_noise_transform":final['training_label_noise_transform'],
             "input_view_path":str(view_path) if view_path else None,"input_view_manifest":final['scaler'].manifest() if view_path else None})
        ablation = {}
        if hasattr(final["model"],"forward_with_steps"):
            for steps in sorted({0,int(config.get("pc_steps",0))}):
                ap = predict_fit(final,x[va],pv,steps=steps)
                ablation[str(steps)] = metric(y[va],ap)
        row = {k:job[k] for k in ("experiment_id","parent_id","family","proposal","hypothesis","structural_edit",
               "source_hash","protocol_hash","parent_recipe_hash","seed","claims_scope","observed_history_ids","experiment_order")}
        row.update({"job_id":job["job_id"],"split":fold["id"],"status":"completed","protocol_valid":True,
              "expected_splits":[f["id"] for f in job["folds"]],"metrics":{"metric_name":"wmape_time","direction":"lower","unit":"fraction",
              "train":tm["wmape_time"],"select":sm["wmape_time"],"test":fm["wmape_time"],"parent_test":pm["wmape_time"],
              "train_full":tm,"select_full":sm,"test_full":fm,"parent_full":pm,
              "score_delta_vs_same_local_parent":fm["score"]-pm["score"]},
              "selected_epochs":selected["epochs"],"curves_path":str(curves_path),"predictions_path":str(pred_path),
              "selected_distill_epochs":selected['distill_epochs'],
              "input_view_path":str(view_path) if view_path else None,"input_view_hash":sha(view_path) if view_path else None,
              "auxiliary_rate_weight":float(config.get('auxiliary_rate_weight',0.)),
              "paired_denoise":bool(config.get('paired_denoise',False)),
              "training_label_noise_transform":final['training_label_noise_transform'],
              "prediction_hash":sha(pred_path),"same_weights_step_ablation":ablation,
              "compute_cost":{"wall_seconds":time.monotonic()-fold_start},
              "train_metric_context":"candidate fit on own outer-train; not unseen performance",
              "learning_role":config.get("learning_role","residual"),
              "fit_target":("log true/predicted Time ratio; physical Time absolute-error training; deployed Iron inherited" if config.get('learning_role')=='log_time_ratio' else ("full Time plus training-only Iron/Time auxiliary supervision; deployed Iron inherited" if config.get('auxiliary_rate_weight',0)>0 else ("full Time with honest train-OOF teacher pretraining and supervised refinement" if config.get('teacher_pretrain',False) else ("full raw Time; parent Time excluded from fitting" if config.get("learning_role")=="direct_time" else "raw residual against honest inner-OOF parent")))),
              "created_at":job["created_at"],"finished_at":datetime.now(timezone.utc).isoformat()})
        save(root/"results"/f"{job['experiment_id']}__{seed}__{fold['id']}.json",row)
        rows.append(row)
        print(json.dumps({"fold":fold["id"],"job":job["job_id"],"epochs":selected["epochs"],"metrics":row["metrics"]},ensure_ascii=False),flush=True)
    save(artifact/"DONE.json",{"job_id":job["job_id"],"status":"completed","folds":[r["split"] for r in rows],
                             "wall_seconds":time.monotonic()-started,"cpu_seconds":time.process_time()-cpu_started})


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--job",required=True)
    args=parser.parse_args()
    run(args.job)
