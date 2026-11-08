"""Train cubic directions using labels, logged losses and convergence states."""
from copy import deepcopy
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize
from joint_log_cubic import JointLogCubic


class StationaryLogCubic(JointLogCubic):
    def __init__(self, stationarity_weights=(1., 0., 1.), anchor=0.01, norm_power=2., orthogonal_gradient=False, **kwargs):
        super().__init__(**kwargs)
        self.stationarity_weights = np.asarray(stationarity_weights)
        self.anchor = anchor
        self.norm_power = norm_power
        self.orthogonal_gradient = orthogonal_gradient

    def fit(self, x, residual, time, iron):
        super().fit(x, residual, time, iron)
        prior_diagnostics = deepcopy(self.diagnostics)
        z = self.coordinates(x)
        lower = np.c_[np.ones(len(x)), z]
        inverse = np.linalg.solve(lower.T@lower + .01*np.eye(lower.shape[1]), lower.T)
        target = np.asarray(residual)-np.mean(residual)
        initial = np.column_stack([component[0] for component in self.components])
        tangent = [null_space(initial[:, j:j+1].T) for j in range(3)]
        width = tangent[0].shape[1]
        parameter_scale = .001

        def evaluate(parameters, keep=False):
            v = initial + parameter_scale*np.column_stack(
                [tangent[j]@parameters[j*width:(j+1)*width] for j in range(3)])
            norms = np.linalg.norm(v, axis=0)
            u = v/norms
            raw = (z@u)**3
            projection = inverse@raw
            a = raw-lower@projection
            scale = a.std(0)
            a /= scale
            da = np.zeros((len(x), 3, 3*width))
            for j in range(3):
                du = parameter_scale*(tangent[j]-u[:, j:j+1]@(u[:, j]@tangent[j])[None, :])/norms[j]
                derivative = 3*(z@u[:, j])[:, None]**2*(z@du)
                derivative -= lower@(inverse@derivative)
                ds = (a[:, j]-a[:, j].mean())@derivative/len(x)
                da[:, j, j*width:(j+1)*width] = (derivative-a[:, j:j+1]*ds)/scale[j]
            r = target.copy()
            dr = np.zeros((len(x), 3*width))
            losses, gradients = [], []
            for j in range(3):
                column = a[:, j]
                numerator, denominator, energy = r@column, column@column, r@r
                loss = -numerator**2/(denominator*energy)
                dnum = dr.T@column + da[:, j].T@r
                dden = 2*(da[:, j].T@column)
                denergy = 2*(dr.T@r)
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
            values = np.asarray(losses), np.asarray(gradients)
            return (*values, a, u, projection, scale) if keep else values

        def own_gradients(parameters):
            if self.orthogonal_gradient:
                _, _, a, u, projection, scale = evaluate(parameters, True)
                r = target.copy(); gradients = []
                for j in range(3):
                    t = z@u[:, j]
                    g = a[:, j]*scale[j]
                    numerator, denominator = r@g, g@g
                    projected_r = r-lower@(inverse@r)
                    # Historical implementations may treat the weak ridge projection as idempotent.
                    raw_gradient = -2*numerator/denominator/(r@r)*(z.T@(
                        3*t*t*(projected_r-numerator/denominator*g)))
                    v = initial[:, j]+parameter_scale*tangent[j]@parameters[j*width:(j+1)*width]
                    du = (tangent[j]-u[:, j:j+1]@(u[:, j]@tangent[j])[None, :])/np.linalg.norm(v)
                    gradients.append(raw_gradient@du)
                    design = a[:, :j+1]
                    co = np.linalg.solve(design.T@design+1000*np.eye(j+1), design.T@target)
                    r = target-design@co
                return np.asarray(gradients)
            gradient = evaluate(parameters)[1]
            if self.norm_power == 2:
                return np.vstack([gradient[j, j*width:(j+1)*width]/parameter_scale
                                  for j in range(3)])
            full_gradients = []
            for j in range(3):
                v = initial[:, j] + parameter_scale*tangent[j]@parameters[j*width:(j+1)*width]
                norm = np.linalg.norm(v); u = v/norm
                du = parameter_scale*(tangent[j]-u[:, None]@(u@tangent[j])[None, :])/norm
                full_gradients.append(np.linalg.solve(np.vstack([du.T, u]),
                    np.r_[gradient[j, j*width:(j+1)*width], 0.]))
            return np.asarray(full_gradients)

        def objective(parameters):
            gradient = own_gradients(parameters)/1e-6
            norms_squared = np.sum(np.abs(gradient)**self.norm_power, axis=1)**(2/self.norm_power)
            return .5*np.sum(self.stationarity_weights*norms_squared) + .5*self.anchor*(parameters@parameters)

        def jacobian(parameters):
            step = 1e-4
            gradient = np.empty(len(parameters))
            for j in range(len(parameters)):
                delta = np.zeros(len(parameters)); delta[j] = step
                gradient[j] = (objective(parameters+delta)-objective(parameters-delta))/(2*step)
            return gradient

        zero = np.zeros(3*width)
        initial_gradients = own_gradients(zero)
        constraint = dict(type='eq',
            fun=lambda v:(evaluate(v)[0]-self.recorded_objectives)/1e-6,
            jac=lambda v:evaluate(v)[1]/1e-6)
        fit = minimize(objective, zero, jac=jacobian, method='SLSQP', constraints=[constraint],
                       options=dict(maxiter=120, ftol=1e-8))
        losses, _, a, u, projection, scale = evaluate(fit.x, True)
        self.components = [(u[:, j], projection[:, j], scale[j]) for j in range(3)]
        self.coef = np.linalg.solve(a.T@a+3000*np.eye(3), a.T@target)
        self.diagnostics = dict(success=bool(fit.success), iterations=int(fit.nit),
            message=str(fit.message), stationarity_weights=self.stationarity_weights.tolist(), anchor=self.anchor, norm_power=self.norm_power,
            orthogonal_gradient=self.orthogonal_gradient,
            loss_values=losses.tolist(), loss_errors=(losses-self.recorded_objectives).tolist(),
            initial_own_gradient_norms=np.linalg.norm(initial_gradients, axis=1).tolist(),
            final_own_gradient_norms=np.linalg.norm(own_gradients(fit.x), axis=1).tolist(),
            direction_displacement=float(np.linalg.norm(fit.x)*parameter_scale),
            initializer=prior_diagnostics)
        return self
