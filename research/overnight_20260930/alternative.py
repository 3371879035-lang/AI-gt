"""Direct raw-Time tensor splines with frozen main/interaction decomposition.

Two declared coordinate systems, one smoothing recipe. No residual targets, no
parent predictions, no validation in the basis construction. IRLS iterates solve
a convex smooth absolute-error objective; selection labels only choose an iterate.
"""
from __future__ import annotations

import copy
import time
import numpy as np
from scipy.linalg import block_diag, solve
from sklearn.preprocessing import StandardScaler, SplineTransformer
from threadpoolctl import threadpool_limits

TAIL = ["furnace_throat_temp", "hot_air_temp", "coal_rate", "all_quality", "air_press_ratio", "spout_no", "coke_rate"]
FROZEN = {"knots": 17, "degree": 3, "main_roughness": 10., "pair_roughness": 1., "jitter": 1e-6, "smooth_epsilon": .01, "max_iterations": 16}


def validate_config(config):
    if config.get("family") != "orthogonal_tensor" or config.get("coordinates") not in ("original", "load_share"):
        raise ValueError("Expected orthogonal_tensor with original/load_share coordinates")
    for key, value in FROZEN.items():
        if key in config and config[key] != value:
            raise ValueError(f"{key} is fixed for the first structural experiment")
    return {"family": "orthogonal_tensor", "coordinates": config["coordinates"], **FROZEN}


def roughness(n):
    d = np.diff(np.eye(n), n=2, axis=0)
    return d.T @ d if n >= 3 else np.zeros((n, n))


class OrthogonalTensor:
    def __init__(self, config, feature_names):
        self.config = validate_config(config)
        self.feature_names = list(feature_names)
        self.lookup = {n: i for i, n in enumerate(self.feature_names)}
        required = set(TAIL + ["upper_press_diff", "lower_press_diff", "total_press_diff"])
        if not required <= set(self.lookup) or len(self.lookup) != len(self.feature_names):
            raise ValueError("Missing/duplicate named inputs")

    def coordinates(self, x):
        x = np.asarray(x, float)
        if x.ndim != 2 or x.shape[1] != len(self.feature_names) or not np.isfinite(x).all():
            raise ValueError("Invalid raw feature array")
        col = lambda n: x[:, self.lookup[n]]
        if self.config["coordinates"] == "original":
            names = ["total_press_diff", "upper_press_diff", "lower_press_diff"] + TAIL
            return np.column_stack([col(n) for n in names]), names
        total = col("total_press_diff")
        if (np.abs(total) < 1e-8).any():
            raise ValueError("Pressure total is too close to zero for a share coordinate")
        names = ["total_press_diff", "upper_press_share"] + TAIL
        return np.column_stack([total, col("upper_press_diff") / total] + [col(n) for n in TAIL]), names

    def _design(self, x, fit=False):
        z, names = self.coordinates(x)
        if fit:
            self.coordinate_names = names
            self.scaler = StandardScaler().fit(z)
            self.transforms, self.main_means = [], []
        z = self.scaler.transform(z)
        blocks, penalties = [], []
        for j in range(z.shape[1]):
            if fit:
                transform = None if len(np.unique(z[:, j])) <= 2 else SplineTransformer(n_knots=17, degree=3, include_bias=True, knots="quantile").fit(z[:, j:j+1])
                self.transforms.append(transform)
            transform = self.transforms[j]
            block = z[:, j:j+1] if transform is None else transform.transform(z[:, j:j+1])
            if fit:
                self.main_means.append(block.mean(0))
            blocks.append(block - self.main_means[j])
            penalties.append(10. * roughness(block.shape[1]))
        if fit:
            pressure_pairs = [("upper_press_diff", "coke_rate"), ("lower_press_diff", "coke_rate")] if self.config["coordinates"] == "original" else [("total_press_diff", "coke_rate"), ("upper_press_share", "coke_rate")]
            self.pair_names = [("coal_rate", "all_quality")] + pressure_pairs
            self.projections, self.pair_means = [], []
        pairs = []
        for k, (left, right) in enumerate(self.pair_names):
            a, b = blocks[names.index(left)], blocks[names.index(right)]
            tensor = (a[:, :, None] * b[:, None, :]).reshape(len(z), -1)
            marginal = np.column_stack([np.ones(len(z)), a, b])
            if fit:
                # Ridge solely stabilizes the rank-deficient spline partition.
                projection = solve(marginal.T @ marginal + 1e-6*np.eye(marginal.shape[1]), marginal.T @ tensor, assume_a="pos", check_finite=False)
                self.projections.append(projection)
            tensor = tensor - marginal @ self.projections[k]
            if fit:
                self.pair_means.append(tensor.mean(0))
            tensor -= self.pair_means[k]
            pairs.append(tensor)
            na, nb = a.shape[1], b.shape[1]
            penalties.append(np.kron(roughness(na), np.eye(nb)) + np.kron(np.eye(na), roughness(nb)))
        design = np.column_stack([np.ones(len(z))] + blocks + pairs)
        if fit:
            self.penalty = block_diag(np.zeros((1, 1)), *penalties) + 1e-6*np.eye(design.shape[1])
            self.penalty[0, 0] = 0.
            self.dimensions = {"main": int(sum(a.shape[1] for a in blocks)), "interaction": int(sum(a.shape[1] for a in pairs)), "total": design.shape[1]}
            main = np.column_stack([np.ones(len(z))] + blocks)
            # A diagnostic only: pairs are orthogonalized against own marginals,
            # not unrelated main effects which may carry real correlation.
            self.own_marginal_projection_max_abs = float(max(np.abs(np.column_stack([np.ones(len(z)), blocks[names.index(l)], blocks[names.index(r)]]).T @ p).max() / len(z) for (l, r), p in zip(self.pair_names, pairs)))
        return design

    def fit_path(self, x, y, iterations=16, callback=None):
        """Yield iteration, train prediction, objective. Final weights stay fitted."""
        if isinstance(iterations, bool) or not 0 <= int(iterations) <= 16:
            raise ValueError("IRLS iterations must be 0..16")
        y = np.asarray(y, float).reshape(-1)
        if len(y) != len(x) or not np.isfinite(y).all() or (y <= 0).any():
            raise ValueError("Positive raw Time labels required")
        with threadpool_limits(limits=1):
            design = self._design(x, fit=True)
            self.y_center, self.y_scale = float(y.mean()), max(float(y.std()), 1e-6)
            target = (y-self.y_center)/self.y_scale
            self.coef = solve(design.T @ design+self.penalty, design.T @ target, assume_a="pos", check_finite=False)
            for iteration in range(int(iterations)+1):
                if callback is not None:
                    callback()
                residual = target-design @ self.coef
                objective = float(np.sqrt(residual**2+.01**2).sum()+.5*self.coef @ self.penalty @ self.coef)
                yield iteration, self.y_center+self.y_scale*(design @ self.coef), objective
                if iteration < iterations:
                    weights = 1./np.sqrt(residual**2+.01**2)
                    self.coef = solve(design.T @ (weights[:, None]*design)+self.penalty, design.T @ (weights*target), assume_a="pos", check_finite=False)

    def predict(self, x):
        with threadpool_limits(limits=1):
            pred = self.y_center+self.y_scale*(self._design(x) @ self.coef)
        if not np.isfinite(pred).all() or (pred <= 0).any():
            raise FloatingPointError("Direct raw-Time model produced nonpositive/nonfinite predictions")
        return pred

    def transform_manifest(self):
        return {"config": self.config, "input_features": self.feature_names, "coordinate_names": self.coordinate_names,
                "pair_names": self.pair_names, "raw_coordinate_mean": self.scaler.mean_.tolist(), "raw_coordinate_scale": self.scaler.scale_.tolist(),
                "target_center": self.y_center, "target_scale": self.y_scale, "target": "raw_tap_time_len", "dimensions": self.dimensions,
                "own_marginal_projection_max_abs": self.own_marginal_projection_max_abs,
                "basis_and_projection_source": "fit rows only; frozen sklearn transforms and projections serialized in model.joblib",
                "parent_predictions_used_for_fit": False, "seed_role": "deterministic solver; seed recorded only for provenance, do not count duplicate seeds as independent evidence"}


class RobustLogSpline:
    """Historical Time basis with train-only Huber weighting in log space.

    The squared control has the same original spline design and roughness
    constants. Robust weighting reduces influence of large training residuals;
    it never substitutes evaluation labels or rescales deployed predictions.
    """
    def __init__(self,config,feature_names):
        if config.get('family')!='robust_log_spline' or config.get('loss') not in ('squared','huber','physical_lad'):
            raise ValueError('Expected squared/huber robust_log_spline')
        self.config=dict(config);self.feature_names=list(feature_names)
        if config.get('interaction_basis','full_tensor') not in ('full_tensor','low_frequency'):
            raise ValueError('Unknown interaction basis')
        self.columns=['total_press_diff','upper_press_diff','lower_press_diff']+TAIL
        self.indices=[self.feature_names.index(n) for n in self.columns]
        self.pair_names=[('coal_rate','all_quality'),('lower_press_diff','coke_rate'),('upper_press_diff','coke_rate')]

    def _design(self,x,fit=False):
        x=np.asarray(x,float)[:,self.indices]
        if fit:self.scaler=StandardScaler().fit(x);self.transforms=[]
        z=self.scaler.transform(x);blocks=[];penalties=[]
        for j in range(z.shape[1]):
            if fit:
                self.transforms.append(None if len(np.unique(z[:,j]))<=2 else SplineTransformer(n_knots=17,degree=3,include_bias=True,knots='quantile').fit(z[:,j:j+1]))
            t=self.transforms[j];b=z[:,j:j+1] if t is None else t.transform(z[:,j:j+1])
            blocks.append(b);penalties.append(10.*roughness(b.shape[1]))
        pairs=[]
        if fit:self.pair_maps=[]
        for k,(l,r) in enumerate(self.pair_names):
            a,b=blocks[self.columns.index(l)],blocks[self.columns.index(r)]
            if fit:
                maps=[]
                for block in (a,b):
                    maps.append(np.linalg.eigh(roughness(block.shape[1]))[1][:,:min(6,block.shape[1])] if self.config.get('interaction_basis')=='low_frequency' else np.eye(block.shape[1]))
                self.pair_maps.append(maps)
            qa,qb=self.pair_maps[k]
            ra=qa.T@roughness(a.shape[1])@qa;rb=qb.T@roughness(b.shape[1])@qb
            a,b=a@qa,b@qb
            pairs.append((a[:,:,None]*b[:,None,:]).reshape(len(z),-1))
            penalties.append(np.kron(ra,np.eye(b.shape[1]))+np.kron(np.eye(a.shape[1]),rb))
        design=np.column_stack(blocks+pairs)
        if fit:self.mean=design.mean(0);self.penalty=block_diag(*penalties)+1e-6*np.eye(design.shape[1])
        return design-self.mean

    def fit_path(self,x,y,iterations=16,callback=None):
        y=np.asarray(y,float)
        if not np.isfinite(y).all() or (y<=0).any():raise ValueError('Positive labels required')
        with threadpool_limits(limits=1):
            d=self._design(x,True);target=np.log(y);self.y_center=float(target.mean());target=target-self.y_center
            self.coef=solve(d.T@d+self.penalty,d.T@target,assume_a='pos',check_finite=False)
            residual=target-d@self.coef
            self.delta=max(.005,1.345*1.4826*float(np.median(np.abs(residual-np.median(residual)))))
            limit=int(iterations) if self.config['loss']!='squared' else 0
            physical=self.config['loss']=='physical_lad'
            if physical:self.delta=.005
            sample_weights=y/y.mean()
            for step in range(limit+1):
                if callback is not None:callback()
                r=target-d@self.coef;absolute=np.abs(r)
                loss=(sample_weights*np.sqrt(r*r+self.delta*self.delta) if physical else (.5*r*r if self.config['loss']=='squared' else np.where(absolute<=self.delta,.5*r*r,self.delta*(absolute-.5*self.delta))))
                yield step,np.exp(self.y_center+d@self.coef),float(loss.sum()+.5*self.coef@self.penalty@self.coef)
                if step<limit:
                    w=(sample_weights/np.sqrt(r*r+self.delta*self.delta) if physical else np.minimum(1.,self.delta/np.maximum(absolute,1e-12)))
                    self.coef=solve(d.T@(w[:,None]*d)+self.penalty,d.T@(w*target),assume_a='pos',check_finite=False)

    def predict(self,x):
        with threadpool_limits(limits=1):pred=np.exp(self.y_center+self._design(x)@self.coef)
        if not np.isfinite(pred).all() or (pred<=0).any():raise FloatingPointError('Invalid robust Time prediction')
        return pred

    def transform_manifest(self):
        return {'config':self.config,'input_features':self.feature_names,'coordinate_names':self.columns,'pair_names':self.pair_names,
                'target':'log Time; deploy exponential unchanged','huber_delta':self.delta,'main_penalty':10.,'pair_penalty':1.,
                'fit_objective':'Training Time weighted smooth log-LAD approximates physical MAE' if self.config['loss']=='physical_lad' else self.config['loss'],
                'basis_source':'fit rows only','interaction_basis':self.config.get('interaction_basis','full_tensor'),
                'pair_dimensions':[int(a.shape[1]*b.shape[1]) for a,b in self.pair_maps],
                'parent_predictions_used_for_fit':False,'deterministic_model':True}


def fit_predict(config, x, y, x_eval, feature_names, *, selection_x=None, selection_y=None, iterations=None, callback=None):
    """Fit direct Time model, optional inner iterate selection, no outer labels."""
    model = RobustLogSpline(config,feature_names) if config.get('family')=='robust_log_spline' else OrthogonalTensor(config, feature_names)
    if (selection_x is None) != (selection_y is None):
        raise ValueError("Selection features and labels must be supplied together")
    if iterations is None and selection_x is None:
        raise ValueError("Choose either inner selection or a frozen refit iterate")
    limit = 16 if iterations is None else int(iterations)
    best, chosen, best_coef, curves = float("inf"), None, None, []
    started = time.monotonic()
    y = np.asarray(y, float).reshape(-1)
    for step, train_pred, objective in model.fit_path(x, y, limit, callback=callback):
        objective_key='penalized_log_training_objective' if config.get('family')=='robust_log_spline' else 'smooth_mae_penalized_objective'
        row = {"iteration": step, "epoch": step, "train_wmape": float(np.abs(y-train_pred).sum()/np.abs(y).sum()),
               objective_key: objective, "elapsed_seconds": time.monotonic()-started}
        if selection_x is not None:
            ps = model.predict(selection_x)
            select = float(np.abs(np.asarray(selection_y)-ps).sum()/np.abs(selection_y).sum())
            row["selection_wmape"] = select
            if select < best-1e-12:
                best, chosen, best_coef = select, step, model.coef.copy()
        curves.append(row)
    if iterations is None:
        model.coef = best_coef
    else:
        chosen = limit
    result = {"model": model, "prediction": model.predict(x_eval), "train_prediction": model.predict(x), "selected_iterations": chosen, "curves": curves}
    if selection_x is not None:
        result["selection_prediction"] = model.predict(selection_x)
    return result
