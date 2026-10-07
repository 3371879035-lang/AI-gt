"""Cold direct Transformer SAM integration, isolated from immutable GPU phase.

Two fixed methods perform two backward passes on the same sampled FIT minibatch
and one AdamW update. Packet validation, representation, inference, optimizer
recipe and complete-state primitives come from the byte-exact copied engine.
This is an engineering component, not an authorized research launch controller.
"""
from __future__ import annotations

import copy
import hashlib
import math

import numpy as np
import torch
import source_engine as original


METHODS = {'rho0_doublepass': 0.0, 'sam_rho005': .05}
SAM_STATE_SCHEMA = 'cold_sam_complete_training_v1'
PROTOCOL = dict(version='cold_SAM_v1', gradient_passes_per_update=2,
                optimizer_steps_per_update=1, perturbation='global_raw_gradient_L2',
                detached_perturbation=True, two_pass_same_batch=True,
                restore_original_before_AdamW=True, second_gradient_clip=10.,
                active_rule='grad_is_not_None_including_numerical_zero',
                no_L2_penalty_inside_perturbation=True,
                decay='unchanged_decoupled_AdamW_1e-4', row_sampling='same_FIT_128_without_replacement')


def _gradient_collection(named):
    values = [(n, p, p.grad.detach()) for n, p in named if p.grad is not None]
    if not values or any(g.dtype != torch.float64 or not bool(torch.isfinite(g).all()) for _, _, g in values):
        raise RuntimeError('Missing, nonfinite or non-FP64 gradient')
    return values


def _scaled_global_geometry(values):
    # Use scaled coordinates for delta, not the rounded FP64 norm; this covers
    # the smallest subnormal gradients diagnosed by the independent NumPy gate.
    scale = max(float(g.abs().max()) if g.numel() else 0. for _, _, g in values)
    if scale == 0.:
        return scale, 0., 0.
    squared = sum((g/scale).square().sum() for _, _, g in values)
    scaled_norm = float(squared.sqrt())
    norm = scale*scaled_norm
    if not math.isfinite(norm) or not math.isfinite(scaled_norm):
        raise RuntimeError('Nonfinite global gradient geometry')
    return scale, scaled_norm, norm


class FreshSAM(original.FreshTraining):
    def __init__(self, packet, method, *, seed, device='cpu', resume=None, source_hashes=None):
        if method not in METHODS:
            raise ValueError('Only the two fixed preregistered methods are permitted')
        self.method, self.rho = method, METHODS[method]
        self.protocol = dict(PROTOCOL, method=method, rho=self.rho)
        self._in_update, self._poisoned = False, False
        base_resume = None
        if resume is not None:
            if resume.get('schema') != SAM_STATE_SCHEMA or resume.get('sam_protocol') != self.protocol \
                    or resume.get('cumulative_gradient_passes') != 2*resume.get('steps', -1):
                raise ValueError('Resume has a different SAM protocol or accounting')
            base_resume = copy.deepcopy(resume)
            base_resume['schema'] = original.STATE_SCHEMA
            del base_resume['sam_protocol']
            del base_resume['cumulative_gradient_passes']
        super().__init__(packet, 'transformer_mae', seed=seed, device=device,
                         resume=base_resume, source_hashes=source_hashes)
        self._check_optimizer_accounting()

    def _check_optimizer_accounting(self):
        if not self.steps:
            if self.opt.state:
                raise RuntimeError('Cold zero-step optimizer has preexisting state')
            return
        # Presence in the direct graph, rather than a nonzero gradient, defines
        # stateful AdamW variables; the 16 unused PICNN tensors receive no state.
        expected_prefixes = ('energy.condition1.', 'energy.condition2.', 'energy.linear_head.')
        for name, p in self.net.named_parameters():
            state = self.opt.state.get(p)
            active = name.startswith(expected_prefixes)
            if active and (state is None or int(state['step']) != self.steps):
                raise RuntimeError('Actual AdamW step accounting mismatch: '+name)
            if not active and state is not None:
                raise RuntimeError('Unused energy branch received AdamW state: '+name)

    def update(self):
        if self._in_update or self._poisoned:
            raise RuntimeError('An incomplete or failed update may not continue')
        self._in_update = True
        try:
            indices = self.rows.choice(len(self.x), original.CONFIG['batch_size'], replace=False)
            ix = torch.as_tensor(indices, dtype=torch.long, device=self.device)
            self.net.train()
            self.opt.zero_grad(set_to_none=True)
            loss1, diagnostics1 = self.net.train_loss(self.x[ix], self.y[ix], self.tm, self.ts, self.units)
            if loss1.ndim != 0 or loss1.dtype != torch.float64 or not bool(torch.isfinite(loss1)):
                raise RuntimeError('First objective must be a finite FP64 scalar')
            loss1.backward()
            named = list(self.net.named_parameters())
            first = _gradient_collection(named)
            mask = {n: p.grad is not None for n, p in named}
            scale, scaled_norm, norm1 = _scaled_global_geometry(first)
            old = [(n, p, p.detach().clone()) for n, p in named]
            before_hash = original.tensor_hash(self.net.state_dict())
            deltas = [(n, p, torch.zeros_like(g) if not scale or not self.rho
                       else self.rho*((g/scale)/scaled_norm)) for n, p, g in first]
            for _, p, delta in deltas:
                if not bool(torch.isfinite(delta).all()) or not bool(torch.isfinite(p.detach()+delta).all()):
                    raise RuntimeError('Invalid perturbation before any mutation')
            _, _, perturbation_norm = _scaled_global_geometry(deltas)
            if scale and self.rho and not math.isclose(perturbation_norm, self.rho,
                                                       rel_tol=64*torch.finfo(torch.float64).eps,
                                                       abs_tol=float(np.nextafter(0., 1.))):
                raise RuntimeError('Actual perturbation radius does not equal rho')
            try:
                with torch.no_grad():
                    for _, p, delta in deltas:
                        # Preserve signed-zero bytes and exact rho0 baseline.
                        if bool((delta != 0.).any()):
                            p.add_(delta)
                self.opt.zero_grad(set_to_none=True)
                loss2, diagnostics2 = self.net.train_loss(self.x[ix], self.y[ix], self.tm, self.ts, self.units)
                if loss2.ndim != 0 or loss2.dtype != torch.float64 or not bool(torch.isfinite(loss2)):
                    raise RuntimeError('Second objective must be a finite FP64 scalar')
                loss2.backward()
                _gradient_collection(named)
                if mask != {n: p.grad is not None for n, p in named}:
                    raise RuntimeError('First/second graph gradient-presence masks differ')
            finally:
                with torch.no_grad():
                    for _, p, value in old:
                        p.copy_(value)
            restored_hash = original.tensor_hash(self.net.state_dict())
            if restored_hash != before_hash:
                raise RuntimeError('Restore original parameter bytes before AdamW failed')
            if any(p.grad is not None for n, p in named if not mask[n]):
                raise RuntimeError('An unused parameter gradient was fabricated')
            norm2 = torch.nn.utils.clip_grad_norm_(self.net.parameters(), original.CONFIG['gradient_clip'],
                                                  error_if_nonfinite=True, foreach=False)
            self.opt.step()
            self._finite_parameters()
            self.steps += 1
            self._check_optimizer_accounting()
            row = dict(step=self.steps, arm=self.arm, method=self.method,
                       FIT_loss=float(loss1.detach()), FIT_neighbor_loss=float(loss2.detach()),
                       lr=original.CONFIG['learning_rate'], first_raw_gradient_norm=norm1,
                       preclip_gradient_norm=float(norm2), rho=self.rho,
                       perturbation_norm=perturbation_norm, restore_before_optimizer_exact=True,
                       active_parameter_tensors=sum(mask.values()), inactive_parameter_tensors=sum(not v for v in mask.values()),
                       active_parameter_scalars=sum(p.numel() for n,p in named if mask[n]),
                       optimizer_updates_this_step=1, FIT_forward_backward_passes_this_step=2,
                       cumulative_gradient_passes=2*self.steps,
                       sampled_FIT_indices_sha256=hashlib.sha256(indices.astype(np.int64).tobytes()).hexdigest(),
                       batch_rows=original.CONFIG['batch_size'], diagnostics=original.aggregate(diagnostics1),
                       neighbor_diagnostics=original.aggregate(diagnostics2),
                       all_gradients_finite=True, dtype='torch.float64', query_truth_absent=True)
            self.trace.append(row)
            return row
        except BaseException:
            self._poisoned = True
            raise
        finally:
            self._in_update = False

    def state(self):
        if self._in_update or self._poisoned:
            raise RuntimeError('Incomplete/failed updates cannot be checkpointed')
        self._check_optimizer_accounting()
        state = super().state()
        state['schema'] = SAM_STATE_SCHEMA
        state['sam_protocol'] = copy.deepcopy(self.protocol)
        state['cumulative_gradient_passes'] = 2*self.steps
        return state
