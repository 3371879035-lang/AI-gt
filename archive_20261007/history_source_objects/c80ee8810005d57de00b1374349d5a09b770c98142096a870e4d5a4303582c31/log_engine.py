"""Log branch from actual audited M0; complete-state resume reuses frozen engine."""
from pathlib import Path
import copy
import hashlib
import importlib.util
import sys
import torch
from log_model import LogStagedGAM, convert_origin_state, ORIGINAL

ENGINE_SHA256 = 'd2c9b95b79e54367894810e536a9f6d4ef6119074addc471251ce3d13c448ef7'
STATE_TOOLS_SHA256 = '69e96a3b7405b10ba35310ca5280c267cec8d4f2697ed17628dad0f6d14d58f3'
ORIGIN_SHA256 = 'c3961e3c9f93b1b01a0e4ee2e6ceeb35ffd9dc1f06fa316bbb64bb38dee079ea'
for _name, _hash in [('engine.py', ENGINE_SHA256), ('state_tools.py', STATE_TOOLS_SHA256)]:
    assert hashlib.sha256((ORIGINAL / _name).read_bytes()).hexdigest() == _hash
sys.path.insert(0, str(ORIGINAL))
_spec = importlib.util.spec_from_file_location('_log_origin_physical_engine', ORIGINAL / 'engine.py')
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
from state_tools import cpu_tree, digest, rng_state, restore_rng, require


class Engine(_base.Engine):
    def __init__(self, fit, config, binding, device='cuda', max_updates=500,
                 parent=None, origin_checkpoint=None):
        require(parent is None, 'Log branch is from audited physical step0, not trained parent')
        require(config.get('phase', 'main') == 'main' and config.get('arm', 'L') == 'L', 'Only admitted L main')
        require(int(config['seed']) == 742, 'Same exact origin seed')
        method = ORIGINAL.parent
        if origin_checkpoint is None:
            local = method / 'remote_results/runs/M/step00000.pt'
            origin_checkpoint = local if local.exists() else method / 'runs/M/step00000.pt'
        origin_checkpoint = Path(origin_checkpoint)
        require(hashlib.sha256(origin_checkpoint.read_bytes()).hexdigest() == ORIGIN_SHA256, 'Exact audited M0 checkpoint file')
        origin = torch.load(origin_checkpoint, map_location='cpu', weights_only=False)
        c = _base.checked_checkpoint(origin)
        require(c['step'] == 0 and not c['optimizer']['state'], 'Actual origin is step0 with empty Adam history')
        require(origin['immutable']['phase'] == 'main' and origin['immutable']['arm'] == 'M', 'Actual M main origin')
        require(origin['immutable']['scope_binding']['freeze_sha256'] ==
                '87081d7c0531ee7cb414e92f2f2637d2157e15db9ffc1716043878d7b1dfe49a', 'Exact original freeze')
        base_config = copy.deepcopy(config); base_config['arm'] = 'M'
        super().__init__(fit, base_config, binding, device=device, max_updates=max_updates)
        require(self.fit_identity == origin['immutable']['fit_identity'], 'All exact source FIT features/targets/ordered IDs')
        require(self.runtime == origin['runtime'], 'Exact original runtime for all-RNG initialization')
        self.model = LogStagedGAM(fit, config).to(device=self.device, dtype=torch.float32)
        self.model.load_state_dict(convert_origin_state(c['model']), strict=True)
        self.model.set_phase('main')
        copied = self.model.state_dict()
        require(all(torch.equal(copied[k].detach().cpu(), v) for k, v in c['model'].items() if k != 'intercept'),
                'Every tensor except admitted intercept is original-bit exact')
        require(torch.equal(copied['intercept'].detach().cpu(), c['model']['intercept'].log()), 'Only log-intercept transform')
        self.config = copy.deepcopy(config); self.arm = 'L'
        self.active = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        self.optimizer = torch.optim.Adam([p for _, p in self.active], lr=self.lr,
                                         weight_decay=self.weight_decay, foreach=False, fused=False)
        self.optimizer.load_state_dict(c['optimizer'])
        require(digest(self.optimizer.state_dict()) == digest(c['optimizer']), 'Original empty Adam state and settings exact')
        self.parent_lineage = {'kind': 'physical_M0_to_log_L0', 'checkpoint_sha256': ORIGIN_SHA256,
                               'complete_state_sha256': origin['complete_state_sha256'], 'step': 0}
        self.immutable = {'config': copy.deepcopy(self.config), 'scope_binding': copy.deepcopy(binding),
            'phase': 'main', 'arm': 'L', 'seed': self.seed, 'fit_identity': self.fit_identity,
            'active_parameter_names': [n for n, _ in self.active], 'parent_lineage': copy.deepcopy(self.parent_lineage)}
        self.statistics_digest = digest(self.buffers())
        self.frozen_parameters_digest = digest(self.frozen_parameters())
        self.row_generator.set_state(c['row_generator'])
        self.step = 0; self.counts = self._counts()
        restore_rng(c['RNG'], self.device)
        require(digest(rng_state()) == digest(c['RNG']) and
                torch.equal(self.row_generator.get_state(), c['row_generator']), 'Actual M0 complete RNG and row stream exact')
        self.validate()

    def update(self):
        event = super().update()
        if self.step in (10, 25, 50, 100, 200, 350, 500):
            # Saved-point diagnostics only; no extra full-FIT forward at every update.
            before = digest(self.computational_state())
            event['link_diagnostics_FIT'] = self.model.diagnostics(self.x)
            require(digest(self.computational_state()) == before, 'Log range diagnostics preserve full state')
        return event
