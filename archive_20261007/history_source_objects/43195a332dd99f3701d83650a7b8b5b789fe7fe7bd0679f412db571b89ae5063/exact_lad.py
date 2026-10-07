"""Fixed convex finite-feature LAD MAP; numerical iterates are not model epochs."""
import numpy as np

LAMBDA = .003
RHO = 1.
MAX_ITERATIONS = 30000
ABS_TOL = 1e-8
REL_TOL = 1e-7

class InvalidConvergence(RuntimeError):
    def __init__(self, certificate):
        self.certificate = certificate
        super().__init__('LAD MAP convergence certificate failed')

def solve_lad(phi, residual, callback=None, lambda_l2=.003):
    """min mean(abs(residual-phi@beta)) + .003/2 * ||beta||^2.

    Constraint phi@beta + z = residual. u is its scaled dual. Certificate
    includes primal/dual residuals and both KKT stationarity blocks.
    """
    if not np.isfinite(lambda_l2) or lambda_l2 <= 0: raise ValueError("positive lambda")
    penalty_lambda = float(lambda_l2)
    a = np.asarray(phi, dtype=np.float64)
    r = np.asarray(residual, dtype=np.float64)
    if a.ndim != 2 or r.shape != (len(a),) or not len(a):
        raise ValueError('finite nonempty matrix/vector required')
    if not np.isfinite(a).all() or not np.isfinite(r).all():
        raise ValueError('nonfinite LAD inputs')
    n, d = a.shape
    chol = np.linalg.cholesky(penalty_lambda*np.eye(d) + RHO*a.T@a)
    beta = np.zeros(d)
    z = r.copy()
    u = np.zeros(n)
    # Triangular solves use the existing SciPy dependency, not matrix inversion.
    from scipy.linalg import cho_solve
    for iteration in range(1, MAX_ITERATIONS+1):
        if callback is not None and iteration % 100 == 0:
            callback()
        beta = cho_solve((chol, True), RHO*a.T@(r-z-u), check_finite=False)
        ab = a@beta
        old_z = z.copy()
        v = r-ab-u
        z = np.sign(v)*np.maximum(np.abs(v)-1/(n*RHO), 0.)
        primal = ab+z-r
        u += primal
        dual = RHO*a.T@(z-old_z)
        dual_var = RHO*u
        stationarity_beta = penalty_lambda*beta+a.T@dual_var
        # z-subgradient stationarity: nonzero z has sign(z)/n; zero z
        # admits the whole interval [-1/n,1/n].
        nz = np.abs(z)>1e-12
        sz = np.maximum(np.abs(dual_var)-1/n, 0.)
        sz[nz] = np.abs(dual_var[nz]+np.sign(z[nz])/n)
        eps_primal = np.sqrt(n)*ABS_TOL+REL_TOL*max(np.linalg.norm(ab),np.linalg.norm(z),np.linalg.norm(r))
        eps_dual = np.sqrt(d)*ABS_TOL+REL_TOL*np.linalg.norm(a.T@dual_var)
        eps_stationarity_beta = np.sqrt(d)*ABS_TOL+REL_TOL*max(np.linalg.norm(penalty_lambda*beta),np.linalg.norm(a.T@dual_var))
        certificate = dict(converged=False,iterations=iteration,objective=float(np.mean(np.abs(r-ab))+.5*penalty_lambda*beta@beta),
            primal_l2=float(np.linalg.norm(primal)),dual_l2=float(np.linalg.norm(dual)),
            stationarity_beta_l2=float(np.linalg.norm(stationarity_beta)),stationarity_z_linf=float(np.max(sz)),
            primal_tolerance=float(eps_primal),dual_tolerance=float(eps_dual),
            stationarity_beta_tolerance=float(eps_stationarity_beta),stationarity_z_tolerance=ABS_TOL,
            lambda_l2=penalty_lambda,rho=RHO,max_iterations=MAX_ITERATIONS,abs_tol=ABS_TOL,rel_tol=REL_TOL)
        if (certificate['primal_l2']<=eps_primal and certificate['dual_l2']<=eps_dual
                and certificate['stationarity_beta_l2']<=eps_stationarity_beta
                and certificate['stationarity_z_linf']<=ABS_TOL):
            certificate['converged'] = True
            return beta, certificate
    raise InvalidConvergence(certificate)
