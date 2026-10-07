"""Same frozen main subnet family with an unclamped exponential physical link."""
from pathlib import Path
import hashlib
import importlib.util
import torch

ORIGINAL = Path(__file__).resolve().parents[2] / 'source'
MODEL_SHA256 = '5e2c63284cdd6e9aa30f14424bb64dc692472a9f006c7166803e440e68715b7d'
assert hashlib.sha256((ORIGINAL / 'model.py').read_bytes()).hexdigest() == MODEL_SHA256
_spec = importlib.util.spec_from_file_location('_log_origin_physical_model', ORIGINAL / 'model.py')
_original = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_original)


class LogStagedGAM(_original.StagedGAM):
    def __init__(self, fit, config):
        if config.get('phase', 'main') != 'main':
            raise ValueError('Only main phase is admitted for this log-coordinate probe')
        super().__init__(fit, config)
        with torch.no_grad():
            if not bool((self.intercept > 0).all()):
                raise ValueError('Positive physical origin intercept required')
            self.intercept.copy_(self.intercept.log())

    def components(self, raw22):
        raw = self._raw(raw22)
        main, z = self._main_values(raw)
        cat = self.category[raw[:, -1].long()]
        pair = self.pairs(z[:, self.pair_indices])
        all_pair = torch.zeros(len(raw), 2, dtype=raw.dtype, device=raw.device)
        all_pair.scatter_add_(1, self.pair_targets.expand(len(raw), -1), pair)
        log_output = self.intercept + cat + main.sum(-1) + all_pair
        physical = self.fit_units * torch.exp(log_output)
        if not bool(torch.isfinite(physical).all()):
            raise ValueError('Nonfinite exponential physical decode; no silent clamp')
        return {'normalized_main': main, 'centered_main': main - self.main_center,
                'normalized_category': cat, 'normalized_pairs': pair,
                'normalized_intercept': self.intercept, 'log_output': log_output,
                'physical': physical}

    def set_phase(self, phase):
        if phase != 'main':
            raise ValueError('Pair phase is not admitted in this probe')
        return super().set_phase(phase)

    def loss_terms(self, raw22, targets, phase, arm):
        if phase != 'main' or arm not in ('L', 'M'):
            raise ValueError('Only log-main L scientific arm')
        # Reuse exactly the physical MAE/FIT-unit risk, not a log-target risk.
        return super().loss_terms(raw22, targets, phase, 'M')

    @torch.no_grad()
    def diagnostics(self, raw22):
        c = self.components(raw22)
        return {'phase': 'main', 'physical_decode': 'FIT units times exp(log-additive output), no clamp',
                'log_output_min': c['log_output'].amin(0).tolist(),
                'log_output_max': c['log_output'].amax(0).tolist(),
                'nonpositive_predictions': (c['physical'] <= 0).sum(0).tolist(),
                'finite': bool(torch.isfinite(c['physical']).all()),
                'pair_output_rms': float(c['normalized_pairs'].square().mean().sqrt())}


def convert_origin_state(physical_state):
    state = {k: v.detach().clone() for k, v in physical_state.items()}
    if not bool((state['intercept'] > 0).all()):
        raise ValueError('Origin intercept must be positive')
    state['intercept'] = state['intercept'].log()
    return state


def create_model(fit_packet, config):
    return LogStagedGAM(fit_packet, config)
