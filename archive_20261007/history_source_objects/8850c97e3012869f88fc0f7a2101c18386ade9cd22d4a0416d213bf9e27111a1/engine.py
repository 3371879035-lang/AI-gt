"""Fresh FP64 FIT-only training, restricted packets, and complete continuation state.

No legacy model, optimizer, support bank, or sampler is restored. Query labels
cannot be represented by the accepted worker-packet schema. The three objectives
are supplied by model.Model; this module never changes a solver tolerance.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

ARMS = ('transformer_mae', 'picnn_gap', 'picnn_implicit_mae')
PACKET_SCHEMA = 'conditional_energy_FIT_only_packet_v2'
STATE_SCHEMA = 'conditional_energy_complete_training_state_v2'
CONFIG = dict(batch_size=128, learning_rate=1e-3, weight_decay=1e-4,
              gradient_clip=10., dtype='torch.float64', initialization='from_scratch',
              optimizer='AdamW', foreach=False, fused=False, inference_chunk=128)
PACKET_KEYS = {'schema', 'scope', 'fit_x22', 'fit_y_z', 'fit_y_physical',
               'query_x22', 'fit_ids', 'query_ids', 'target_mean', 'target_std',
               'fit_units', 'feature_names', 'target_names', 'transforms',
               'provenance', 'query_truth_physically_absent'}


def configure(threads: int = 2) -> None:
    if not isinstance(threads, int) or not 1 <= threads <= 16:
        raise ValueError('Explicit CPU thread allowance must be within 1..16')
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        if torch.get_num_interop_threads() != 1:
            raise
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.mha.set_fastpath_enabled(False)
    if hasattr(torch.backends.cuda, 'enable_flash_sdp'):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)


def sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def cpu_tree(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return copy.deepcopy(value)


def tensor_hash(values: dict) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(values.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def tree_hash(value: Any) -> str:
    """Stable digest including tensor dtypes/shapes and every optimizer/RNG field."""
    digest = hashlib.sha256()

    def visit(item: Any) -> None:
        if torch.is_tensor(item):
            tensor = item.detach().cpu().contiguous()
            digest.update(b'tensor' + str(tensor.dtype).encode())
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(tensor.numpy().tobytes())
        elif isinstance(item, dict):
            digest.update(b'dict')
            for key in sorted(item, key=lambda key: (type(key).__name__, str(key))):
                visit(key)
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(type(item).__name__.encode() + str(len(item)).encode())
            for entry in item:
                visit(entry)
        elif isinstance(item, np.ndarray):
            digest.update(b'array' + str(item.dtype).encode())
            digest.update(str(item.shape).encode())
            digest.update(np.ascontiguousarray(item).tobytes())
        else:
            digest.update(type(item).__name__.encode())
            digest.update(json.dumps(item, sort_keys=True, allow_nan=False).encode())
    visit(value)
    return digest.hexdigest()


def aggregate(value: Any) -> Any:
    """Retain diagnostic scalars; summarize arrays without row-level target output."""
    if isinstance(value, dict):
        return {str(key): aggregate(item) for key, item in value.items()}
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray) or (isinstance(value, (list, tuple)) and value
                                         and all(isinstance(v, (int, float, bool))
                                                 for v in value)):
        array = np.asarray(value)
        if array.size == 1:
            return aggregate(array.item())
        if not np.isfinite(array).all():
            raise RuntimeError('Nonfinite diagnostic array')
        return dict(shape=list(array.shape), minimum=float(array.min()),
                    maximum=float(array.max()), mean=float(array.mean()), finite=True)
    if isinstance(value, (list, tuple)):
        return [aggregate(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        raise RuntimeError('Nonfinite diagnostic scalar')
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError('Unsupported diagnostic type: ' + type(value).__name__)


def validate_packet(packet: dict) -> None:
    if set(packet) - {'_input_sha256'} != PACKET_KEYS:
        raise ValueError('Worker packet has missing or prohibited legacy/query-label fields')
    if packet['schema'] != PACKET_SCHEMA or packet['scope'] not in {
            'repeat_f0_inner', 'repeat_f1_inner', 'repeat_f2_inner'}:
        raise ValueError('Unsupported packet schema or FIT scope')
    if packet['query_truth_physically_absent'] is not True:
        raise ValueError('Query truth must be physically absent')
    fit_ids, query_ids = packet['fit_ids'], packet['query_ids']
    if len(fit_ids) != len(set(fit_ids)) or len(query_ids) != len(set(query_ids)) \
            or set(fit_ids) & set(query_ids) or len(fit_ids) < CONFIG['batch_size']:
        raise ValueError('Invalid/disjointness-violating FIT/query IDs')
    if len(packet['feature_names']) != 21 or len(set(packet['feature_names'])) != 21 \
            or set(packet['feature_names']) & set(packet['target_names']) \
            or packet['target_names'] != ['tap_iron', 'tap_time_len']:
        raise ValueError('Targets are prohibited from the 21-feature input schema')
    shapes = dict(fit_x22=(len(fit_ids), 22), fit_y_z=(len(fit_ids), 2),
                  fit_y_physical=(len(fit_ids), 2), query_x22=(len(query_ids), 22),
                  target_mean=(2,), target_std=(2,), fit_units=(2,))
    for key, shape in shapes.items():
        value = packet[key]
        if not torch.is_tensor(value) or tuple(value.shape) != shape \
                or value.dtype != torch.float64 or value.device.type != 'cpu' \
                or not bool(torch.isfinite(value).all()):
            raise ValueError('Packet tensor must be finite CPU FP64 with fixed shape: ' + key)
    if not query_ids or bool((packet['target_std'] <= 0).any()) \
            or bool((packet['fit_units'] <= 0).any()) \
            or bool((packet['fit_y_physical'] <= 0).any()):
        raise ValueError('Invalid positive FIT units/labels/target scales')
    for key in ('fit_x22', 'query_x22'):
        cat = packet[key][:, 21]
        if not bool(((cat == 0) | (cat == 1)).all()):
            raise ValueError('spout condition must be FIT-defined category 0/1')
    rebuilt = (packet['fit_y_physical'].log() - packet['target_mean']) / packet['target_std']
    # FP64 log implementations may differ by a few ulps between Windows/Linux.
    # Packet values remain unchanged and hash-bound. This is only a provenance
    # identity check, not a loss/solver tolerance or target recalibration.
    roundoff = 64 * torch.finfo(torch.float64).eps * (
        1 + packet['target_mean'].abs() + packet['fit_y_physical'].log().abs()
    ) / packet['target_std']
    if not bool(((rebuilt - packet['fit_y_z']).abs() <= roundoff).all()):
        raise ValueError('FIT standardized log supervision is inconsistent')
    if set(packet['transforms']) != {'feature_mean', 'feature_std', 'skipped_indices',
                                    'numeric_clip', 'spout_encoding', 'FIT_only'} \
            or packet['transforms']['FIT_only'] is not True:
        raise ValueError('Only explicit FIT transforms may enter worker metadata')
    transform = packet['transforms']
    if transform['numeric_clip'] != 8 or transform['spout_encoding'] != 'spout_no minus 1':
        raise ValueError('Unknown frozen feature transform or spout mapping')
    for key in ('feature_mean', 'feature_std'):
        values = np.asarray(transform[key], dtype=np.float64)
        if values.shape != (21,) or not np.isfinite(values).all() \
                or (key == 'feature_std' and (values <= 0).any()):
            raise ValueError('Frozen FIT feature statistics must be finite length-21 vectors')
    if not isinstance(transform['skipped_indices'], list) \
            or len(transform['skipped_indices']) != len(set(transform['skipped_indices'])) \
            or any(type(index) is not int or not 0 <= index < 21
                   for index in transform['skipped_indices']):
        raise ValueError('Invalid frozen nearconstant feature indices')
    provenance = packet['provenance']
    hash_keys = {'source_packet_sha256', 'official_provenance_review_sha256',
                 'source_FIT_ids_sha256', 'source_FIT_feature_array_sha256'}
    if set(provenance) != hash_keys | {'legacy_model_optimizer_sampler_banks_discarded'} \
            or provenance['legacy_model_optimizer_sampler_banks_discarded'] is not True:
        raise ValueError('Worker provenance cannot carry legacy models or label-bearing metadata')
    for key in hash_keys:
        value = provenance[key]
        if not isinstance(value, str) or len(value) != 64 \
                or any(character not in '0123456789abcdef' for character in value):
            raise ValueError('Missing concrete SHA256 provenance binding: ' + key)
    actual_ids_hash = hashlib.sha256('\n'.join(fit_ids).encode()).hexdigest()
    if actual_ids_hash != provenance['source_FIT_ids_sha256']:
        raise ValueError('FIT ID order differs from its verified source scope')
    # The legacy normalized feature matrix was FP32. Its exact data digest must
    # survive selection/casting; the FP64 learning phase does not re-normalize it.
    feature_bytes = np.ascontiguousarray(packet['fit_x22'][:, :21].numpy(), dtype=np.float32).tobytes()
    if hashlib.sha256(feature_bytes).hexdigest() != provenance['source_FIT_feature_array_sha256']:
        raise ValueError('Selected normalized FIT features differ from the audited legacy data')


def prepare_packet_from_legacy(source: str | Path, destination: str | Path, *,
                               official_provenance_sha256: str) -> dict:
    """Select data fields from a verified legacy packet; never retain old state."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError('Do not replace an existing research packet')
    old = torch.load(source, map_location='cpu', weights_only=True)
    if old.get('query_truth_physically_absent') is not True:
        raise ValueError('Unverified legacy query isolation')
    meta = old['meta']
    convert = lambda value: value.detach().cpu().to(torch.float64).clone()
    fy, tm, ts, units = (convert(old[key]) for key in
                        ('physical_y', 'target_mean', 'target_std', 'fit_mean_y'))
    fit_x22 = torch.cat((convert(old['x']), convert(old['cat'])[:, None]), dim=1)
    query_x22 = torch.cat((convert(old['query_x']), convert(old['query_cat'])[:, None]), dim=1)
    packet = dict(schema=PACKET_SCHEMA, scope=old['scope'], fit_x22=fit_x22,
                  fit_y_z=(fy.log()-tm)/ts, fit_y_physical=fy, query_x22=query_x22,
                  fit_ids=list(old['fit_ids']), query_ids=list(old['query_ids']),
                  target_mean=tm, target_std=ts, fit_units=units,
                  feature_names=list(meta['feature_names']),
                  target_names=list(meta['target_names']),
                  transforms=dict(feature_mean=meta['feature_mean'],
                                  feature_std=meta['feature_std'],
                                  skipped_indices=meta['skipped_auxiliary_nearconstant_indices'],
                                  numeric_clip=meta['numeric_clip'], spout_encoding='spout_no minus 1',
                                  FIT_only=True),
                  provenance=dict(source_packet_sha256=sha(source),
                                  official_provenance_review_sha256=official_provenance_sha256,
                                  source_FIT_ids_sha256=meta['fit_ids_sha256'],
                                  source_FIT_feature_array_sha256=meta['input_feature_array_sha256'],
                                  legacy_model_optimizer_sampler_banks_discarded=True),
                  query_truth_physically_absent=True)
    validate_packet(packet)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + '.partial')
    torch.save(packet, temporary)
    os.replace(temporary, destination)
    return dict(scope=packet['scope'], file=destination.name, sha256=sha(destination),
                FIT_rows=len(packet['fit_ids']), query_rows=len(packet['query_ids']),
                source_packet_sha256=sha(source), dtype='torch.float64',
                initialized_training_state_present=False, query_truth_physically_absent=True)


class FreshTraining:
    def __init__(self, packet: dict, arm: str, *, seed: int, device: str = 'cuda',
                 resume: dict | None = None, source_hashes: dict | None = None):
        validate_packet(packet)
        if arm not in ARMS or not isinstance(seed, int) or '_input_sha256' not in packet:
            raise ValueError('Explicit fixed arm/seed/serialized packet binding required')
        from model import Model
        self.p, self.arm, self.seed = packet, arm, seed
        self.device = torch.device(device)
        if self.device.type == 'cuda':
            if self.device.index is None:
                self.device = torch.device('cuda:0')
            torch.cuda.set_device(self.device)
        self.source_hashes = copy.deepcopy(source_hashes or {})
        torch.random.default_generator.manual_seed(seed)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed(seed)
        self.net = Model(arm).double().to(self.device)
        for module in self.net.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm) \
                    or (isinstance(module, torch.nn.modules.dropout._DropoutNd) and module.p != 0):
                raise ValueError('Nonzero dropout and batch normalization are prohibited')
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=CONFIG['learning_rate'],
                                    weight_decay=CONFIG['weight_decay'], foreach=False, fused=False)
        self.rows = np.random.default_rng(seed + 2000)
        self.steps, self.trace = 0, []
        self.initial_parameter_sha256 = tensor_hash(self.net.state_dict())
        self.x, self.y = (packet[key].to(self.device) for key in ('fit_x22', 'fit_y_z'))
        self.tm, self.ts, self.units = (packet[key].to(self.device) for key in
                                       ('target_mean', 'target_std', 'fit_units'))
        if resume is not None:
            if resume.get('schema') != STATE_SCHEMA or resume.get('arm') != arm \
                    or resume.get('seed') != seed or resume.get('scope') != packet['scope'] \
                    or resume.get('input_packet_sha256') != packet['_input_sha256'] \
                    or resume.get('config') != CONFIG \
                    or resume.get('source_hashes') != self.source_hashes \
                    or resume.get('initial_parameter_sha256') != self.initial_parameter_sha256:
                raise ValueError('Resume belongs to a different phase, arm, data, seed, or source')
            if resume.get('device_type') != self.device.type:
                raise ValueError('Exact research continuation requires the same device backend')
            if tensor_hash(resume['model']) != resume.get('model_sha256') \
                    or not isinstance(resume.get('steps'), int) or resume['steps'] < 0 \
                    or len(resume.get('trace', [])) != resume['steps'] \
                    or (resume['steps'] and resume['trace'][-1]['step'] != resume['steps']):
                raise ValueError('Continuation model digest, completed steps, or trace is invalid')
            self.net.load_state_dict(resume['model'], strict=True)
            modules = dict(self.net.named_modules())
            modes = resume.get('module_training_modes', {})
            if modules.keys() != modes.keys() or any(type(mode) is not bool for mode in modes.values()):
                raise ValueError('A complete continuation must include every module training mode')
            for name, module in modules.items():
                module.training = modes[name]
            self.opt.load_state_dict(copy.deepcopy(resume['optimizer']))
            self.rows.bit_generator.state = copy.deepcopy(resume['rows_rng'])
            self.steps, self.trace = resume['steps'], copy.deepcopy(resume['trace'])
            torch.set_rng_state(resume['torch_cpu_rng'])
            if self.device.type == 'cuda':
                torch.cuda.set_rng_state(resume['torch_cuda_rng'], self.device)
        for state in self.opt.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.cpu() if key == 'step' else value.to(self.device)
        for group in self.opt.param_groups:
            if group['lr'] != CONFIG['learning_rate'] or group['weight_decay'] != CONFIG['weight_decay']:
                raise ValueError('The optimizer recipe is fixed; no continuation schedule repair')
            group['foreach'] = False
            group['fused'] = False
        self._finite_parameters()

    def _finite_parameters(self) -> None:
        if any(v.dtype != torch.float64 or not bool(torch.isfinite(v).all())
               for v in self.net.parameters()):
            raise RuntimeError('All model parameters must remain finite FP64')

    def update(self) -> dict:
        indices = self.rows.choice(len(self.x), CONFIG['batch_size'], replace=False)
        ix = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        self.net.train()
        self.opt.zero_grad(set_to_none=True)
        loss, diagnostics = self.net.train_loss(self.x[ix], self.y[ix], self.tm, self.ts, self.units)
        if loss.ndim != 0 or loss.dtype != torch.float64 or not bool(torch.isfinite(loss)):
            raise RuntimeError('Training objective must be a finite FP64 scalar')
        diagnostic = aggregate(diagnostics)
        loss.backward()
        grads = [v.grad for v in self.net.parameters() if v.grad is not None]
        if not grads or any(g.dtype != torch.float64 or not bool(torch.isfinite(g).all()) for g in grads):
            raise RuntimeError('Nonfinite, missing, or non-FP64 gradients; fail closed')
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), CONFIG['gradient_clip'],
                                             error_if_nonfinite=True, foreach=False)
        self.opt.step()
        self._finite_parameters()
        self.steps += 1
        row = dict(step=self.steps, arm=self.arm, FIT_loss=float(loss.detach()),
                   lr=CONFIG['learning_rate'], preclip_gradient_norm=float(norm),
                   sampled_FIT_indices_sha256=hashlib.sha256(indices.astype(np.int64).tobytes()).hexdigest(),
                   batch_rows=CONFIG['batch_size'], diagnostics=diagnostic,
                   all_gradients_finite=True, dtype='torch.float64', query_truth_absent=True)
        self.trace.append(row)
        return row

    def predict_z(self, x22: torch.Tensor, chunk: int | None = None) -> torch.Tensor:
        modes = {module: module.training for module in self.net.modules()}
        self.net.eval()
        values = []
        try:
            for start in range(0, len(x22), chunk or CONFIG['inference_chunk']):
                # The PICNN stationary solve needs target derivatives at inference.
                with torch.enable_grad():
                    z = self.net.predict_z(x22[start:start+(chunk or CONFIG['inference_chunk'])].to(self.device))
                if z.dtype != torch.float64 or tuple(z.shape) != (min(chunk or CONFIG['inference_chunk'],
                                                                     len(x22)-start), 2) \
                        or not bool(torch.isfinite(z).all()):
                    raise RuntimeError('Nonfinite/invalid stationary prediction; no clipping repair')
                values.append(z.detach().cpu())
        finally:
            for module, mode in modes.items():
                module.training = mode
        return torch.cat(values)

    def predict(self, chunk: int | None = None) -> np.ndarray:
        z = self.predict_z(self.p['query_x22'], chunk)
        physical = torch.exp(z * self.p['target_std'] + self.p['target_mean'])
        if not bool(torch.isfinite(physical).all()) or bool((physical <= 0).any()):
            raise RuntimeError('Invalid physical inference; fail closed without clipping')
        return physical.numpy()

    def evaluate_fit(self) -> dict:
        modes = {module: module.training for module in self.net.modules()}
        self.net.eval()
        total = 0.
        diagnostics = []
        try:
            for start in range(0, len(self.x), CONFIG['inference_chunk']):
                x, y = self.x[start:start+CONFIG['inference_chunk']], self.y[start:start+CONFIG['inference_chunk']]
                with torch.enable_grad():
                    loss, diagnostic = self.net.train_loss(x, y, self.tm, self.ts, self.units)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError('Nonfinite FIT evaluation')
                total += float(loss.detach()) * len(x)
                diagnostics.append(aggregate(diagnostic))
            z = self.predict_z(self.p['fit_x22'])
            physical = torch.exp(z * self.p['target_std'] + self.p['target_mean'])
            truth = self.p['fit_y_physical']
            if not bool(torch.isfinite(physical).all()) or bool((physical <= 0).any()):
                raise RuntimeError('Invalid FIT physical evaluation')
            risk = ((physical-truth).abs()/self.p['fit_units']).mean()
            wmape = (physical-truth).abs().sum(0)/truth.abs().sum(0)
        finally:
            for module, mode in modes.items():
                module.training = mode
        return dict(FIT_rows=len(self.x), objective=self.arm, FIT_loss=total/len(self.x),
                    FIT_original_unit_normalized_MAE=float(risk),
                    FIT_wmape_by_target=wmape.tolist(), FIT_only=True,
                    chunk_diagnostics=diagnostics, finite=True, dtype='torch.float64')

    def state(self) -> dict:
        optimizer = cpu_tree(self.opt.state_dict())
        for entry in optimizer['state'].values():
            for value in entry.values():
                if torch.is_tensor(value) and not bool(torch.isfinite(value).all()):
                    raise RuntimeError('A nonfinite optimizer state cannot be checkpointed')
        return dict(schema=STATE_SCHEMA, scope=self.p['scope'], arm=self.arm, seed=self.seed,
                    input_packet_sha256=self.p['_input_sha256'], source_hashes=self.source_hashes,
                    config=copy.deepcopy(CONFIG), steps=self.steps,
                    module_training_modes={name: module.training for name, module in self.net.named_modules()},
                    model=cpu_tree(self.net.state_dict()), optimizer=optimizer,
                    rows_rng=copy.deepcopy(self.rows.bit_generator.state),
                    torch_cpu_rng=torch.get_rng_state().clone(),
                    torch_cuda_rng=torch.cuda.get_rng_state(self.device).cpu().clone()
                                   if self.device.type == 'cuda' else None,
                    cuda_rng_scope='selected_training_device_only', device_type=self.device.type,
                    initial_parameter_sha256=self.initial_parameter_sha256,
                    trace=copy.deepcopy(self.trace), model_sha256=tensor_hash(self.net.state_dict()),
                    query_truth_physically_absent=True, initialized_from_legacy_model=False)

    def save(self, path: str | Path) -> dict:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + '.partial')
        state = self.state()
        torch.save(state, temporary)
        os.replace(temporary, path)
        return dict(path=str(path), sha256=sha(path), complete_state_sha256=tree_hash(state),
                    model_sha256=state['model_sha256'], optimizer_sha256=tree_hash(state['optimizer']),
                    steps=self.steps)


def main() -> None:
    parser = argparse.ArgumentParser(description='Prepare a restricted data packet; does not train')
    parser.add_argument('--legacy-packet', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--official-provenance-sha256', required=True)
    args = parser.parse_args()
    result = prepare_packet_from_legacy(args.legacy_packet, args.output,
                                       official_provenance_sha256=args.official_provenance_sha256)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
