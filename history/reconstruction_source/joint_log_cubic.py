"""Fit three directions jointly to original training-log scalars.

All initial directions and final coefficients are trained on the original labels.
This is a reconstruction algorithm, not a claim to have recovered original code.
"""
from copy import deepcopy
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from rebuilt_modules import CubicPursuit
from whitened_cubic import WhitenedCubicPursuit


class JointLogCubic(WhitenedCubicPursuit):
    def __init__(self, recorded_objectives, constraint_scale=1e-8, distance='direction', initial_config=None, initializer_selection='minimum'):
        super().__init__(layout='native_response_time_iron', projection_alpha=.01, penalize_intercept=True)
        self.recorded_objectives = recorded_objectives
        self.constraint_scale, self.distance, self.initial_config = constraint_scale, distance, initial_config
        self.initializer_selection = initializer_selection

    def fit(self, x, residual, time, iron):
        self.time, self.iron = deepcopy(time), deepcopy(iron)
        self.scaler = StandardScaler().fit(self.raw(x))
        unrotated = np.clip(self.scaler.transform(self.raw(x)), -3, 3)
        cov = unrotated.T@unrotated/len(x); values, vectors = np.linalg.eigh(cov)
        self.rotation = (vectors/np.sqrt(.2+.8*np.maximum(values, 0)))@vectors.T
        z = self.coordinates(x); lower = np.c_[np.ones(len(x)), z]
        inverse = np.linalg.solve(lower.T@lower+.01*np.eye(lower.shape[1]), lower.T)
        target = np.asarray(residual)-np.mean(residual)
        if self.initial_config is None or not self.initial_config['layout'].startswith('native_'):
            config = self.initial_config if self.initial_config is not None else dict(
                seed=5521, layout='iron_first', direction_alpha=1000., ftol=[1e-9]*3,
                gtol=[1e-6, 1e-6, 3e-7], maxiter=[25, 25, 20])
            warm = CubicPursuit(**config).fit(x, residual, time, iron)
            directions = []
            for component in warm.components:
                old = component[0]
                raw_direction = np.r_[old[0]/2, old[6:11], old[0]/2, old[1:6]]
                directions.append(np.linalg.solve(self.rotation, raw_direction))
            initial = np.column_stack(directions)
        else:
            if 'normal_offset' in self.initial_config:
                from replay_rng_state import RNGOffsetCubic
                warm = RNGOffsetCubic(**self.initial_config)
            elif self.initializer_selection == 'recorded_loss':
                from recorded_start_cubic import RecordedStartCubic
                warm = RecordedStartCubic(recorded_objectives=self.recorded_objectives, **self.initial_config)
            else:
                warm = WhitenedCubicPursuit(**self.initial_config)
            warm.fit(x, residual, time, iron)
            warm_directions = np.column_stack([component[0] for component in warm.components])
            # Map signs, duplicate coordinates and whitening together using training inputs.
            initial = np.linalg.lstsq(z, warm.coordinates(x)@warm_directions, rcond=None)[0]
        initial /= np.linalg.norm(initial, axis=0)
        tangent = [null_space(initial[:, j:j+1].T) for j in range(3)]
        width = tangent[0].shape[1]

        def evaluate(parameters, keep=False):
            v = initial+np.column_stack([tangent[j]@parameters[j*width:(j+1)*width] for j in range(3)])
            norms = np.linalg.norm(v, axis=0)
            u = v/norms
            raw = (z@u)**3
            projection = inverse@raw
            a = raw-lower@projection
            scale = a.std(0); a /= scale
            da = np.zeros((len(x), 3, 3*width))
            for j in range(3):
                du = (tangent[j]-u[:, j:j+1]@(u[:, j]@tangent[j])[None, :])/norms[j]
                derivative = 3*(z@u[:, j])[:, None]**2*(z@du)
                derivative -= lower@(inverse@derivative)
                ds = (a[:, j]-a[:, j].mean())@derivative/len(x)
                da[:, j, j*width:(j+1)*width] = (derivative-a[:, j:j+1]*ds)/scale[j]
            r = target.copy(); dr = np.zeros((len(x), 3*width)); losses=[]; gradients=[]
            for j in range(3):
                col = a[:, j]
                numerator, denominator, energy = r@col, col@col, r@r
                loss = -numerator**2/(denominator*energy)
                dnum = dr.T@col+da[:, j].T@r
                dden = 2*(da[:, j].T@col); denergy = 2*(dr.T@r)
                losses.append(loss)
                gradients.append(loss*(2*dnum/numerator-dden/denominator-denergy/energy))
                design = a[:, :j+1]
                gram = design.T@design+1000*np.eye(j+1)
                co = np.linalg.solve(gram, design.T@target)
                r = target-design@co
                d_design_co = np.einsum('njp,j->np', da[:, :j+1], co)
                dco = np.linalg.solve(gram,
                    np.einsum('njp,n->jp', da[:, :j+1], r)-design.T@d_design_co)
                dr = -d_design_co-design@dco
            values = np.asarray(losses), np.asarray(gradients), a, da
            return (*values, u, projection, scale) if keep else values

        zero = np.zeros(3*width)
        initial_losses, _, initial_a, *_ = evaluate(zero, True)
        initial_co = np.linalg.solve(initial_a.T@initial_a+3000*np.eye(3), initial_a.T@target)
        initial_prediction = initial_a@initial_co
        prediction_variance = np.mean(initial_prediction**2)
        def objective(parameters):
            if self.distance == 'direction':
                return .5*(parameters@parameters), parameters
            _, _, a, da = evaluate(parameters)
            if self.distance == 'training_prediction':
                gram = a.T@a+3000*np.eye(3)
                co = np.linalg.solve(gram, a.T@target)
                pred = a@co
                da_co = np.einsum('njp,j->np', da, co)
                dco = np.linalg.solve(gram,
                    np.einsum('njp,n->jp', da, target-pred)-a.T@da_co)
                error = pred-initial_prediction
                return .5*np.mean(error**2)/prediction_variance, (da_co+a@dco).T@error/(len(x)*prediction_variance)
            error = a-initial_a
            return .5*np.mean(error**2), np.einsum('nj,njp->p', error, da)/error.size
        constraint = dict(type='eq', fun=lambda v:(evaluate(v)[0]-self.recorded_objectives)/self.constraint_scale,
                          jac=lambda v:evaluate(v)[1]/self.constraint_scale)
        fit = minimize(objective, zero, jac=True,
            method='SLSQP', constraints=[constraint], options=dict(maxiter=250, ftol=1e-10))
        losses, _, a, _, u, projection, scale = evaluate(fit.x, True)
        self.components = [(u[:, j], projection[:, j], scale[j]) for j in range(3)]
        self.coef = np.linalg.solve(a.T@a+3000*np.eye(3), a.T@target)
        self.diagnostics = dict(success=bool(fit.success), iterations=int(fit.nit), message=str(fit.message),
            loss_values=losses.tolist(), loss_errors=(losses-self.recorded_objectives).tolist(),
            initial_losses=initial_losses.tolist(), direction_displacement=float(np.linalg.norm(fit.x)),
            training_basis_rms_change=float(np.sqrt(np.mean((a-initial_a)**2))))
        return self
