"""FIT-only Recursive Feature Machine with an analytic AGOP update.

Independent implementation inspired by Radhakrishnan et al., arXiv:2212.13881.
No pretrained model, imported teacher, query label, or network access is used.
"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits


def score(y, p):
    """Official equally weighted two-target WMAPE score on a local split."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    wmape = np.sum(np.abs(y - p), axis=0) / np.maximum(np.sum(y, axis=0), 1e-12)
    return float(100.0 * (1.0 - wmape.mean()))


class RFM:
    def __init__(self, cfg=None):
        self.cfg = dict(cfg or {})
        self.mode = str(self.cfg.get("mode", "full"))
        if self.mode not in {"fixed", "diagonal", "full", "coupled"}:
            raise ValueError("mode must be fixed, diagonal, full, or coupled")
        self.kernel = str(self.cfg.get("kernel", "laplace"))
        if self.kernel not in {"laplace", "rbf"}:
            raise ValueError("kernel must be laplace or rbf")
        self.ridge = float(self.cfg.get("ridge", 0.01))
        if not np.isfinite(self.ridge) or self.ridge <= 0:
            raise ValueError("ridge must be positive")
        self.metric_floor = float(self.cfg.get("metric_floor", 0.03))
        if not 0.0 <= self.metric_floor < 1.0:
            raise ValueError("metric_floor must be in [0, 1)")
        self.linear_mean = bool(self.cfg.get("linear_mean", True))
        self.block = int(self.cfg.get("block", 256))

    def _standardize(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self.x_mean):
            raise ValueError("incompatible feature shape")
        x = np.where(np.isfinite(x), x, self.x_mean)
        return (x - self.x_mean) / self.x_scale

    def _dist2(self, q, m=None):
        m = self.metric if m is None else m
        qm = q @ m
        return np.maximum(np.sum(qm * q, axis=1)[:, None]
                          + np.sum((self.x_fit @ m) * self.x_fit, axis=1)[None, :]
                          - 2.0 * qm @ self.x_fit.T, 0.0)

    def _kernel_block(self, q, m=None):
        r2 = self._dist2(q, m)
        if self.kernel == "rbf":
            return np.exp(-r2 / (2.0 * self.bandwidth ** 2))
        return np.exp(-np.sqrt(r2) / self.bandwidth)

    def _latent(self, z):
        out = z @ self.beta + self.target_center
        for start in range(0, len(z), self.block):
            end = min(start + self.block, len(z))
            out[start:end] += self._kernel_block(z[start:end]) @ self.alpha
        return out

    def _decode(self, f):
        if self.mode == "coupled":
            time_log = f[:, 1]
            iron_log = f[:, 0] + self.coupling * time_log
            return self.y_scale * np.exp(np.clip(np.stack([iron_log, time_log], axis=1), -8.0, 8.0))
        return np.maximum(f * self.y_scale, 1e-8)

    def predict(self, x):
        with threadpool_limits(limits=1):
            return self._decode(self._latent(self._standardize(x)))

    def gradient_standardized(self, z):
        """Analytic derivative of latent predictions with respect to FIT z.

        Return shape (n, outputs, features). At a zero Laplace distance use
        the zero self derivative, as specified in the author implementation.
        """
        z = np.asarray(z, dtype=np.float64)
        is_fit_self = z is self.x_fit
        g = np.empty((len(z), 2, z.shape[1]), dtype=np.float64)
        for start in range(0, len(z), self.block):
            end = min(start + self.block, len(z))
            q = z[start:end]
            r2 = self._dist2(q)
            if self.kernel == "rbf":
                derivative_weight = -np.exp(-r2 / (2.0 * self.bandwidth ** 2)) / self.bandwidth ** 2
            else:
                distance = np.sqrt(r2)
                derivative_weight = np.zeros_like(distance)
                good = distance > 1e-7
                derivative_weight[good] = -np.exp(-distance[good] / self.bandwidth) / (self.bandwidth * distance[good])
            if is_fit_self:
                # A numerical roundoff in a distance expansion must not
                # create a singular Laplace self derivative.
                derivative_weight[np.arange(end-start), np.arange(start,end)] = 0.0
            for output in range(2):
                weight = derivative_weight * self.alpha[:, output][None, :]
                grad = (weight.sum(axis=1)[:, None] * q - weight @ self.x_fit) @ self.metric
                g[start:end, output, :] = grad + self.beta[:, output]
        return g

    def _agop(self):
        # Never called on selection/test features. All gradients are the
        # actual fitted function at all FIT points, not a label proxy.
        g = self.gradient_standardized(self.x_fit)
        agop = np.einsum("ncd,nce->de", g, g, optimize=True) / (2.0 * len(g))
        agop = (agop + agop.T) * 0.5
        if self.mode == "diagonal":
            agop = np.diag(np.diag(agop))
        trace = np.trace(agop)
        if not np.isfinite(trace) or trace < 1e-15:
            return np.eye(self.x_fit.shape[1])
        agop *= self.x_fit.shape[1] / trace
        # A fixed identity shrinkage floor makes the recursion numerically
        # stable and preserves directions absent in a finite-sample AGOP.
        return (1.0 - self.metric_floor) * agop + self.metric_floor * np.eye(len(agop))

    def _fit_kernel(self, yc):
        n = len(self.x_fit)
        k = np.empty((n, n), dtype=np.float64)
        for start in range(0, n, self.block):
            end = min(start + self.block, n)
            k[start:end] = self._kernel_block(self.x_fit[start:end])
        k = (k + k.T) * 0.5
        k.flat[::n + 1] = 1.0 + self.ridge
        self.alpha = cho_solve(cho_factor(k, lower=True, check_finite=False), yc, check_finite=False)

    @staticmethod
    def _fixed_steps(fixed):
        if isinstance(fixed, dict):
            return int(fixed.get("steps", fixed.get("iterations", fixed.get("step", 1))))
        return int(fixed)

    def fit(self, x, y, selection=None, fixed=None, seed=0):
        # fixed refit must ignore selection entirely, including its features.
        with threadpool_limits(limits=1):
            return self._fit_impl(x, y, selection, fixed, seed)

    def _fit_impl(self, x, y, selection, fixed, seed):
        started = time.perf_counter()
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if x.ndim != 2 or y.shape != (len(x), 2) or len(x) < 3:
            raise ValueError("FIT must have x=(n,d), y=(n,2), n>=3")
        if not np.isfinite(y).all() or np.any(y <= 0):
            raise ValueError("FIT targets must be finite and positive")
        finite_x = np.where(np.isfinite(x), x, np.nan)
        self.x_mean = np.nanmean(finite_x, axis=0)
        self.x_mean = np.where(np.isfinite(self.x_mean), self.x_mean, 0.0)
        self.x_scale = np.nanstd(finite_x, axis=0)
        self.x_scale = np.where(np.isfinite(self.x_scale) & (self.x_scale > 1e-8), self.x_scale, 1.0)
        self.x_fit = self._standardize(x)
        self.y_scale = y.mean(axis=0)
        self.coupling = 0.0
        if self.mode == "coupled":
            logy = np.log(y / self.y_scale)
            # FIT-only OLS coordinate coefficient; fixed before the recursive
            # fit. The same coefficient decodes predicted Time at inference.
            t = logy[:, 1] - logy[:, 1].mean()
            i = logy[:, 0] - logy[:, 0].mean()
            self.coupling = float(np.clip((t @ i) / max(t @ t, 1e-12), -2.0, 2.0))
            target = np.column_stack([logy[:, 0] - self.coupling * logy[:, 1], logy[:, 1]])
        else:
            target = y / self.y_scale
        self.target_center = target.mean(axis=0)
        yc = target - self.target_center
        d = x.shape[1]
        self.beta = np.zeros((d, 2), dtype=np.float64)
        if self.linear_mean:
            a = self.x_fit.T @ self.x_fit + float(self.cfg.get("linear_ridge", 0.1)) * np.eye(d)
            self.beta = np.linalg.solve(a, self.x_fit.T @ yc)
        residual = yc - self.x_fit @ self.beta
        self.metric = np.eye(d)
        # Bandwidth depends only on a deterministic subset of FIT features;
        # it is frozen throughout recursion and never selected from queries.
        rng = np.random.default_rng(seed)
        subset = np.sort(rng.choice(len(x), size=min(512, len(x)), replace=False))
        zsub = self.x_fit[subset]
        distances = np.sqrt(np.maximum(np.sum(zsub*zsub, axis=1)[:, None]
                                      + np.sum(zsub*zsub, axis=1)[None, :]
                                      - 2.0*zsub@zsub.T, 0.0))
        upper = distances[np.triu_indices(len(zsub), 1)]
        self.bandwidth = max(float(np.median(upper)), 1e-4) * float(self.cfg.get("bandwidth_factor", 1.0))
        nsteps = max(1, self._fixed_steps(fixed)) if fixed is not None else max(1, int(self.cfg.get("iterations", self.cfg.get("steps", 5))))
        if self.mode == "fixed":
            nsteps = 1
        sx = sy = None
        if fixed is None and selection is not None:
            if isinstance(selection, dict):
                sx, sy = selection["x"], selection["y"]
            else:
                sx, sy = selection
            sx = self._standardize(sx)
            sy = np.asarray(sy, dtype=np.float64)
        self.curves = []
        selected = None
        best_selection = -np.inf
        for iteration in range(nsteps):
            previous = self.metric.copy()
            if iteration:
                self.metric = self._agop()
            self._fit_kernel(residual)
            train_score = score(y, self._decode(self._latent(self.x_fit)))
            selection_score = None if sx is None else score(sy, self._decode(self._latent(sx)))
            eig = np.linalg.eigvalsh(self.metric)
            row = {"step": iteration+1, "train_score": train_score,
                   "selection_score": selection_score, "metric_change": float(np.linalg.norm(self.metric-previous)),
                   "eigenvalues": eig.tolist(), "offdiag_fraction": float(np.linalg.norm(self.metric-np.diag(np.diag(self.metric))) / max(np.linalg.norm(self.metric), 1e-15)),
                   "train_selection_gap": None if selection_score is None else float(train_score-selection_score)}
            self.curves.append(row)
            if sx is None or selection_score > best_selection:
                selected = (iteration+1, self.metric.copy(), self.alpha.copy())
                if selection_score is not None:
                    best_selection = selection_score
        self.steps, self.metric, self.alpha = selected
        self.parameters = {"mode": self.mode, "kernel": self.kernel,
                           "ridge": self.ridge, "bandwidth": self.bandwidth,
                           "coupling": self.coupling, "metric_floor": self.metric_floor,
                           "fit_rows": len(x), "features": d, "linear_mean": self.linear_mean,
                           "solver": "exact_cholesky", "seed": int(seed),
                           "fit_seconds": float(time.perf_counter()-started),
                           "selected_step": self.steps,
                           "selection_used_for": "iteration_only" if sx is not None else "none"}
        return {"steps": self.steps, "curves": self.curves, "parameters": self.parameters}


def _target_matrix(model, y):
    if model.mode == "coupled":
        logy = np.log(y / model.y_scale)
        return np.column_stack([logy[:, 0] - model.coupling*logy[:, 1], logy[:, 1]])
    return y / model.y_scale


class _OwnHeadRFM(RFM):
    """One independent geometry trajectory; second coefficients are harmless.

    A teacher owns its support preprocessing and geometry, never the held
    labels. Only the selected head's gradient drives a task-specific metric.
    """
    def __init__(self, cfg, active_head=None, fields=None):
        super().__init__(cfg)
        self.active_head = active_head
        self.fields_config = fields

    def _mask_matrix(self, d):
        if self.fields_config is None:
            return np.eye(d)
        fields = np.asarray(self.fields_config, dtype=int)
        if fields.ndim != 1 or len(fields) == 0 or len(set(fields.tolist())) != len(fields) or fields.min() < 0 or fields.max() >= d:
            raise ValueError("field masks must contain unique legal FIT feature indices")
        mask = np.zeros(d)
        mask[fields] = 1.0
        return np.diag(mask)

    def start(self, x, y, seed):
        # Uses copied historical source exactly for the unmasked first fit.
        super().fit(x, y, fixed=1, seed=seed)
        self.field_mask = self._mask_matrix(x.shape[1])
        self.residual_target = _target_matrix(self, np.asarray(y, dtype=float))-self.target_center
        if self.fields_config is not None:
            fields = np.flatnonzero(np.diag(self.field_mask))
            self.beta = np.zeros_like(self.beta)
            if self.linear_mean:
                z = self.x_fit[:, fields]
                a = z.T@z + float(self.cfg.get("linear_ridge",0.1))*np.eye(len(fields))
                self.beta[fields] = np.linalg.solve(a,z.T@self.residual_target)
            self.metric = self.field_mask.copy()
        self.residual_target = self.residual_target-self.x_fit@self.beta
        if self.fields_config is not None:
            self._fit_kernel(self.residual_target)
        return self

    def _normalized_gradient_metric(self, g):
        if self.active_head is not None:
            g = g[:, self.active_head:self.active_head+1]
        agop = np.einsum("ncd,nce->de",g,g,optimize=True)/(len(g)*g.shape[1])
        agop = self.field_mask@((agop+agop.T)*0.5)@self.field_mask
        if self.mode == "diagonal":
            agop = np.diag(np.diag(agop))
        active = np.trace(self.field_mask)
        trace = np.trace(agop)
        if not np.isfinite(trace) or trace<1e-15:
            return self.field_mask.copy()
        return (1.0-self.metric_floor)*(agop*active/trace)+self.metric_floor*self.field_mask

    def _agop(self):
        return self._normalized_gradient_metric(self.gradient_standardized(self.x_fit))

    def advance(self):
        self.metric = self._agop()
        self._fit_kernel(self.residual_target)


class CrossfitRFM(_OwnHeadRFM):
    def _held_gradient(self, teacher, x):
        # Chain rule maps each independently preprocessed teacher derivative
        # to this full-FIT standardized feature and output coordinate system.
        g = teacher.gradient_standardized(teacher._standardize(x))
        g *= (self.x_scale/teacher.x_scale)[None,None,:]
        if self.mode == "coupled":
            g[:,0] += (teacher.coupling-self.coupling)*g[:,1]
        else:
            g *= (teacher.y_scale/self.y_scale)[None,:,None]
        return g

    def fit(self, x, y, selection=None, fixed=None, seed=0):
        with threadpool_limits(limits=1):
            return self._fit_crossfit(x,y,selection,fixed,seed)

    def _fit_crossfit(self,x,y,selection,fixed,seed):
        started=time.perf_counter()
        x,y=np.asarray(x,dtype=float),np.asarray(y,dtype=float)
        if len(x)<6:
            raise ValueError("3-fold crossfit requires at least six FIT rows")
        self.start(x,y,seed)
        nsteps=max(1,self._fixed_steps(fixed)) if fixed is not None else max(1,int(self.cfg.get("iterations",self.cfg.get("steps",5))))
        if nsteps>5:
            raise ValueError("crossfit metric stage is limited to five kernel fits")
        if self.mode=="fixed":
            nsteps=1
        rng=np.random.default_rng(seed+7907)
        held_parts=np.array_split(rng.permutation(len(x)),3)
        self.teacher_partitions=[]
        teachers=[]
        for fold,held in enumerate(held_parts):
            support=np.setdiff1d(np.arange(len(x)),held)
            teacher=_OwnHeadRFM(self.cfg,self.active_head,self.fields_config)
            teacher.start(x[support],y[support],seed+fold+101)
            teachers.append((teacher,held))
            self.teacher_partitions.append({"fold":fold,"support":support.tolist(),"held":held.tolist()})
        self._teachers=teachers
        sx=sy=None
        if fixed is None and selection is not None:
            sx,sy=(selection["x"],selection["y"]) if isinstance(selection,dict) else selection
            sx,sy=np.asarray(sx,dtype=float),np.asarray(sy,dtype=float)
        self.curves=[]
        self._states=[]
        best=-np.inf
        selected=0
        for iteration in range(nsteps):
            previous=self.metric.copy()
            held_magnitude=None
            if iteration:
                gradient=np.empty((len(x),2,x.shape[1]),dtype=float)
                for teacher,held in teachers:
                    # At outer step 2, teacher step 1's held derivative is
                    # used. Later each teacher advances its own support-only
                    # trajectory; held labels cannot enter that trajectory.
                    if iteration>1:
                        teacher.advance()
                    gradient[held]=self._held_gradient(teacher,x[held])
                held_magnitude=float(np.linalg.norm(gradient)/np.sqrt(len(x)))
                self.metric=self._normalized_gradient_metric(gradient)
                self._fit_kernel(self.residual_target)
            train=score(y,self.predict(x))
            sel=None if sx is None else score(sy,self.predict(sx))
            row={"step":iteration+1,"train_score":train,"selection_score":sel,
                 "train_selection_gap":None if sel is None else train-sel,
                 "metric_change":float(np.linalg.norm(self.metric-previous)),
                 "eigenvalues":np.linalg.eigvalsh(self.metric).tolist(),
                 "offdiag_fraction":float(np.linalg.norm(self.metric-np.diag(np.diag(self.metric)))/max(np.linalg.norm(self.metric),1e-15)),
                 "held_gradient_magnitude":held_magnitude,"teacher_support_only":True}
            self.curves.append(row)
            self._states.append((self.metric.copy(),self.alpha.copy()))
            if sx is None or sel>best:
                selected=iteration
                if sel is not None:
                    best=sel
        self.steps=selected+1
        self.metric,self.alpha=[v.copy() for v in self._states[selected]]
        self.parameters.update({"crossfit":True,"gradient_folds":3,"active_head":self.active_head,
                                "field_mask":None if self.fields_config is None else list(self.fields_config),
                                "selected_step":self.steps,"fit_seconds":time.perf_counter()-started,
                                "selection_used_for":"iteration_only" if sx is not None else "none",
                                "geometry_source":"independent_support_teacher_held_FIT_gradients"})
        return {"steps":self.steps,"curves":self.curves,"parameters":self.parameters}

    def predict_step(self,step,x):
        previous=self.metric,self.alpha
        self.metric,self.alpha=self._states[step-1]
        try:
            return self.predict(x)
        finally:
            self.metric,self.alpha=previous


class TaskSpecificRFM:
    """Separate Iron and Time geometry, one shared externally chosen step."""
    def __init__(self,cfg):
        self.cfg=dict(cfg)

    def fit(self,x,y,selection=None,fixed=None,seed=0):
        with threadpool_limits(limits=1):
            return self._fit(x,y,selection,fixed,seed)

    def _fit(self,x,y,selection,fixed,seed):
        nsteps=max(1,RFM._fixed_steps(fixed)) if fixed is not None else max(1,int(self.cfg.get("iterations",self.cfg.get("steps",5))))
        if self.cfg.get("mode")=="fixed":
            nsteps=1
        masks=self.cfg.get("field_masks",[None,None])
        if len(masks)!=2:
            raise ValueError("field_masks needs Iron and Time lists")
        self.models=[CrossfitRFM(self.cfg,active_head=h,fields=masks[h]) for h in range(2)]
        for model in self.models:
            model.fit(x,y,fixed=nsteps,seed=seed)
        sx=sy=None
        if fixed is None and selection is not None:
            sx,sy=(selection["x"],selection["y"]) if isinstance(selection,dict) else selection
        self.curves=[]
        best=-np.inf
        selected=1
        for step in range(1,nsteps+1):
            pred=np.column_stack([m.predict_step(step,x)[:,h] for h,m in enumerate(self.models)])
            train=score(y,pred)
            sel=None
            if sx is not None:
                pred=np.column_stack([m.predict_step(step,sx)[:,h] for h,m in enumerate(self.models)])
                sel=score(sy,pred)
            self.curves.append({"step":step,"train_score":train,"selection_score":sel,
                                "train_selection_gap":None if sel is None else train-sel,
                                "heads":[m.curves[step-1] for m in self.models]})
            if sx is None or sel>best:
                selected=step
                if sel is not None:
                    best=sel
        self.steps=selected
        for model in self.models:
            model.metric,model.alpha=[v.copy() for v in model._states[selected-1]]
            model.steps=selected
            model.parameters["selected_step"]=selected
        self.parameters={"crossfit":True,"metric_scope":"per_target","selected_step":selected,
                         "heads":[m.parameters for m in self.models],"selection_used_for":"iteration_only" if sx is not None else "none"}
        return {"steps":self.steps,"curves":self.curves,"parameters":self.parameters}

    def predict(self,x):
        return np.column_stack([m.predict(x)[:,h] for h,m in enumerate(self.models)])


def create(cfg):
    cfg=dict(cfg or {})
    if not cfg.get("crossfit",False):
        # Unmodified historical model above: exact old controls stay valid.
        return RFM(cfg)
    if cfg.get("metric_scope","shared")=="per_target":
        return TaskSpecificRFM(cfg)
    fields=cfg.get("fields",None)
    return CrossfitRFM(cfg,fields=fields)
