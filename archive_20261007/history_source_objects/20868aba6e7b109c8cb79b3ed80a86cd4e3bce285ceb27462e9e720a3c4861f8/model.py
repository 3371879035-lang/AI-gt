"""Original feature-token Transformer + strongly convex two-target energy.

The Transformer mixes features within a row, never query rows. The arbitrary
condition map does not depend on convex target variables. Positive convex-path
weights/gates and affine target paths are inherited from the checked prototype.
Not pretrained TabPFN, not a complete ICNN author-code reproduction.
"""
import torch
from torch import nn
from primitive import StrongPICNN, SolverConfig, solve_argmin, energy_gap, implicit_argmin_vjp

ARMS = ('transformer_mae', 'picnn_gap', 'picnn_implicit_mae')


class FeatureCondition(nn.Module):
    def __init__(self):
        super().__init__()
        self.numeric_weight = nn.Parameter(torch.randn(21, 32, dtype=torch.float64) * .02)
        self.numeric_bias = nn.Parameter(torch.zeros(21, 32, dtype=torch.float64))
        self.category = nn.Embedding(2, 32, dtype=torch.float64)
        self.cls = nn.Parameter(torch.zeros(1, 1, 32, dtype=torch.float64))
        self.positions = nn.Parameter(torch.randn(1, 23, 32, dtype=torch.float64) * .02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(32, 4, 64, dropout=0., activation='gelu',
                batch_first=True, norm_first=True, dtype=torch.float64)
            for _ in range(2)
        ])
        self.readout = nn.LayerNorm(32, dtype=torch.float64)

    def forward(self, x):
        assert x.ndim == 2 and x.shape[1] == 22
        cat = x[:, 21].long()
        if not torch.equal(cat.double(), x[:, 21]) or not bool(((cat == 0) | (cat == 1)).all()):
            raise ValueError('Unknown FIT-defined discrete spout category')
        numeric = x[:, :21, None] * self.numeric_weight + self.numeric_bias
        h = torch.cat((self.cls.expand(len(x), -1, -1), numeric,
                       self.category(cat)[:, None]), dim=1) + self.positions
        for block in self.blocks:
            h = block(h)
        return self.readout(h[:, 0])


class Model(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError('Unknown independently frozen arm')
        self.arm = arm
        self.energy = StrongPICNN()
        self.energy.condition1 = FeatureCondition()
        self.solver_config = SolverConfig()

    def _direct(self, x):
        u1 = torch.tanh(self.energy.condition1(x))
        u2 = torch.tanh(self.energy.condition2(u1))
        return -self.energy.linear_head(u2)

    def predict_z(self, x):
        if self.arm == 'transformer_mae':
            return self._direct(x)
        return solve_argmin(self.energy, x, config=self.solver_config).z

    @staticmethod
    def physical_risk(z, y, tm, ts, units):
        prediction = torch.exp(tm + ts * z)
        target = torch.exp(tm + ts * y)
        loss = ((prediction - target).abs() / units).mean()
        if not bool(torch.isfinite(loss)):
            raise ValueError('Nonfinite original-unit loss; no clipping repair')
        return loss

    def train_loss(self, x, y, tm, ts, units):
        if self.arm == 'transformer_mae':
            z = self._direct(x)
            loss = self.physical_risk(z, y, tm, ts, units)
            return loss, dict(physical_mae=float(loss.detach()), energy_branch_active=False)
        if self.arm == 'picnn_gap':
            gaps, root = energy_gap(self.energy, x, y, solver_config=self.solver_config)
            loss = gaps.mean()
            risk = self.physical_risk(root.z, y, tm, ts, units)
            return loss, dict(physical_mae=float(risk.detach()), energy_gap=float(loss.detach()),
                stationarity=float(root.gradient_inf.max()),
                minimum_target_hessian=float(root.minimum_hessian_eigenvalue.min()),
                maximum_solver_iterations=int(root.iterations.max()), energy_branch_active=True)
        root = solve_argmin(self.energy, x, config=self.solver_config)
        z_work = root.z.detach().requires_grad_(True)
        risk = self.physical_risk(z_work, y, tm, ts, units)
        cotangent = torch.autograd.grad(risk, z_work)[0]
        vjp = implicit_argmin_vjp(self.energy, x, root, cotangent)
        # A linear surrogate transmits the exact implicit VJP. Its reported value
        # is the physical MAE, not the parameter dot product. Newton is detached.
        surrogate = sum((p * vjp.parameter_gradients[name]).sum()
                        for name, p in self.energy.named_parameters())
        loss = risk.detach() + surrogate - surrogate.detach()
        return loss, dict(physical_mae=float(risk.detach()),
            stationarity=vjp.root_gradient_inf, adjoint_residual=vjp.adjoint_residual_inf,
            minimum_target_hessian=float(root.minimum_hessian_eigenvalue.min()),
            maximum_solver_iterations=int(root.iterations.max()), energy_branch_active=True)
