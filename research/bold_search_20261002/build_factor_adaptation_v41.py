"""Build source-bound frozen-matrix adaptation, never repeat a prepared phase."""
import sys,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from common import read,write
SOURCE=ROOT/'factor_adaptation_v41';DEST=ROOT/'factor_origin_v41'
OLD=ROOT/'function_origin_v12';PREVIOUS=ROOT/'group_risk_origin_v40'
if SOURCE.exists() or DEST.exists():raise FileExistsError('No duplicate build')
SOURCE.mkdir();DEST.mkdir()
for name in ('warm_model.py','honest_model.py'):
    shutil.copy2(OLD/'snapshot'/name,SOURCE/name)
shutil.copy2(ROOT/'factor_adaptation_primitives_v41.py',SOURCE/'primitives.py')
shutil.copy2(ROOT/'group_risk_v40/tiny_fixture.py',SOURCE/'tiny_fixture.py')
old=(OLD/'snapshot/warm_model.py').read_text(encoding='utf8')
left=old.index('    def fit(self,x,y,selection=None,fixed=None,seed=0):');right=old.index('\n    def predict(',left)
fit=old[left:right]
changes={
    'FieldExpert(c,self.kind)':'AdaptedExpert(c,self.mode)',
    'self.time_floor=float(y[:,1].mean()*1e-5);self.chosen_steps=0':'self.time_floor=float(y[:,1].mean()*1e-5);self.chosen_steps=0;self.events=[]',
    'curves.append(row)':"row['adaptation']=self.statistics()\n            curves.append(row)",
    'optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(self.models.parameters(),1.)':
        'optimizer.zero_grad();loss.backward()\n'
        '                event=self.gradients();event.update(epoch=epoch,batch_start=start)\n'
        '                self.events.append(event)\n'
        '                torch.nn.utils.clip_grad_norm_(self.models.parameters(),1.)',
    'return dict(steps=int(chosen),curves=curves,parameters=dict(':'return dict(steps=int(chosen),curves=curves,stages=self.events,parameters=dict(',
    'trainable=sum(p.numel() for p in self.models.parameters())':'trainable=sum(p.numel() for p in self.models.parameters() if p.requires_grad)'
}
for a,b in changes.items():
    if a not in fit:raise ValueError('Actual historical anchor missing: '+a)
    fit=fit.replace(a,b)
header='''"""Factorized updates to immutable own-FIT expert hidden matrices."""
import copy
import numpy as np
import torch
from torch import nn
from warm_model import WarmT2,FieldExpert
from honest_model import metric
from primitives import FieldMatrixUpdate

class AdaptedExpert(FieldExpert):
    def __init__(self,checkpoint,mode):
        super().__init__(checkpoint,'continue')
        for p in self.params.parameters():p.requires_grad_(False)
        self.updates=nn.ModuleDict()
        for layer in range(self.depth-1):
            name=f'backbone.weights.{layer}'
            self.updates[str(layer)]=FieldMatrixUpdate(super().par(name),mode=mode,rank=2)
        if not self.updates:raise ValueError('No existing hidden matrix to adapt')
        self.mode=mode
        if mode!='full_delta':
            for update in self.updates.values():update.register_buffer('initial_A',update.A.detach().clone())

    def par(self,name):
        if hasattr(self,'updates') and name.startswith('backbone.weights.'):
            return self.updates[name.rsplit('.',1)[-1]].weight()
        return super().par(name)

    def new_state_norm(self):
        return float(np.sqrt(sum(float(u.update().detach().square().sum()) for u in self.updates.values())))

class FactorWarmT2(WarmT2):
    def __init__(self,cfg):
        super().__init__(cfg);self.mode=cfg['update_mode']
        if self.kind!='continue' or self.mode not in ('full_delta','fixed_factor','learned_factor'):
            raise ValueError('Existing topology and fixed hidden update grammar')

    def statistics(self):
        updates=[u for m in self.models for u in m.updates.values()]
        return dict(mode=self.mode,matrix_count=len(updates),rank2_fixed=self.mode!='full_delta',
            maximum_actual_delta_rank=max(int(torch.linalg.matrix_rank(u.update().detach()).max()) for u in updates),
            matrix_delta_RMS=float(np.sqrt(np.mean([float(u.update().detach().square().mean()) for u in updates]))),
            A_displacement_RMS=0. if self.mode=='full_delta' else float(np.sqrt(np.mean([float((u.A.detach()-u.initial_A).square().mean()) for u in updates]))),
            trainable_parameters=sum(p.numel() for p in self.models.parameters() if p.requires_grad),
            original_parameters_frozen=all(not p.requires_grad for m in self.models for p in m.params.parameters()),
            topology_unchanged=True,only_existing_hidden_matrices=True)

    def gradients(self):
        updates=[u for m in self.models for u in m.updates.values()]
        energy=lambda p:0. if p.grad is None else float(p.grad.detach().square().sum())
        original_absent=all(p.grad is None for m in self.models for p in m.params.parameters())
        if not original_absent:raise ValueError('Original frozen expert entered gradient')
        return dict(mode=self.mode,original_base_gradients_absent=original_absent,
            A_gradient_norm=0. if self.mode=='full_delta' else float(np.sqrt(sum(energy(u.A) for u in updates))),
            B_gradient_norm=0. if self.mode=='full_delta' else float(np.sqrt(sum(energy(u.B) for u in updates))),
            full_delta_gradient_norm=float(np.sqrt(sum(energy(u.delta) for u in updates))) if self.mode=='full_delta' else 0.)

'''
tail="""
def create(cfg):return FactorWarmT2(cfg)

def recommended_configs():
    return [dict(id='F_'+mode,method='factor_adaptation',kind='continue',update_mode=mode,max_steps=16)
        for mode in ('full_delta','fixed_factor','learned_factor')]
"""
(SOURCE/'model.py').write_text(header+fit+tail,encoding='utf8')
for name in ('warm_model.py','honest_model.py','primitives.py','tiny_fixture.py'):
    shutil.copy2(SOURCE/name,DEST/name)
shutil.copy2(SOURCE/'model.py',DEST/'factor_model.py')
shutil.copy2(ROOT/'common.py',DEST/'common.py')
(DEST/'router.py').write_text((PREVIOUS/'router.py').read_text(encoding='utf8').replace('group_risk','factor_adaptation').replace('group_model','factor_model'),encoding='utf8')
(DEST/'worker.py').write_text((PREVIOUS/'worker.py').read_text(encoding='utf8').replace('group_risk','factor_adaptation'),encoding='utf8')
sys.path.insert(0,str(DEST));from factor_model import recommended_configs
grammar=read(OLD/'GRAMMAR.json')+recommended_configs()
for c in grammar:c['line']='factor_adaptation'
write(DEST/'GRAMMAR.json',grammar)
controller=(PREVIOUS/'controller.py').read_text(encoding='utf8').replace('group_risk','factor_adaptation').replace('group_model.py','factor_model.py')
left=controller.index('INITIAL=');right=controller.index('\n',left)
initial=[c['id'] for c in grammar if c.get('update_mode') in (None,'full_delta')]
controller=controller[:left]+'INITIAL='+repr(initial)+controller[right:]
controller=controller.replace("'continue','expand','hidden_block','forest','both','equal','adaptive'","'continue','expand','hidden_block','forest','both','full_delta','fixed_factor','learned_factor'")
controller=controller.replace('stop_after_feedback_wave=3','stop_after_feedback_wave=2').replace('for wave in (1,2,3):','for wave in (1,2):')
left=controller.index('            for name in (');right=controller.index(':\n',left)
roles=[c['id'] for c in grammar if c['method'] in ('warm_t2','factor_adaptation')]
controller=controller[:left]+'            for name in '+repr(tuple(roles))+controller[right:]
left=controller.index('        for config in configs():',controller.index('def pre_metric_gate():'))
right=controller.index("    for path in sorted((ROOT/'results').glob('*/RESULT.json')):",left)
controller=controller[:left]+'''        for config in configs():
            if config['method']!='factor_adaptation':continue
            now=ROOT/'results'/f"inner_{config['id']}_{fold}"
            curves=read(now/'CURVES.json');events=read(now/'STAGES.json')
            if not events or any(not row['original_base_gradients_absent'] for row in events):raise ValueError('Frozen-gradient protocol invalid')
            if not curves[0]['exact_start_function_preserved'] or curves[0]['mean_expert_delta_RMS']!=0:raise ValueError('Actual initial function differs')
            if any(not row['adaptation']['original_parameters_frozen'] for row in curves):raise ValueError('Original expert not frozen')
            if config['update_mode']!='full_delta' and any(row['adaptation']['maximum_actual_delta_rank']>2 for row in curves):raise ValueError('Declared rank violated')
''' +controller[right:]
controller=controller.replace('real_FIT_group_risk_and_detached_adversary_protocol_valid','frozen_base_and_actual_hidden_factor_protocol_valid').replace('actual_FIT_group_role_adversary_protocol_valid','actual_FIT_frozen_matrix_update_protocol_valid')
(DEST/'controller.py').write_text(controller,encoding='utf8')
for name in ('DATA_MANIFEST.json','CAPSULE_GATE.json'):shutil.copy2(OLD/name,DEST/name)
write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
write(DEST/'AUDIT_PLAN.json',dict(fixed_before_any_new_training=True,
    all_artifacts_sources_data_states_curves_saved_inference_dual_metrics=True,
    complete_inner_trajectory_jobs=[f'inner_F_{mode}_{fold}' for mode in ('full_delta','fixed_factor','learned_factor') for fold in ('dev0','dev1','dev2')],
    full_trajectory_count=9,not_all_NN_trajectories=True))
method='''# Frozen hidden-matrix factor adaptation

Use only lawful own-FIT seven-expert checkpoints. Freeze all existing tensors
and fit hidden-matrix increments: full_delta, fixed-A B-only, or learned A/B.
Factors have rank2/alpha2, Gaussian A, zero B. The original [field,in,out]
matrix receives transpose(B@A). Heads, input/product coordinates, biases and
log_center remain frozen. Existing nonlinear functions and full Product-round10
T2 restoration remain unchanged. This is not an external pretrained model.

Actual ordinary V12 full continuation, expand and hidden-block histories are
immutable controls. All initial complete functions match; active parameter
capacity differs and is reported.16 epochs/actual batch risk is fixed, no rank,
alpha, seed, lr or epoch sweep. Own-inner selects completed checkpoints then
freezes for blind refit. A small rank may underfit; it does not prove a noise
floor or a generalization benefit. Reused dev folds and finite related replay
views are explicit. The warm FIT parent is in-sample, not OOF; forest controls
use lawful row-excluded OOF. Old Iron is retained. No query truth, external
data/weights, test reverse engineering, online inference, RL or official reward.
'''
(SOURCE/'METHOD.md').write_text(method,encoding='utf8');(DEST/'PROPOSAL.md').write_text(method,encoding='utf8')
shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt')
for p in DEST.glob('*.py'):compile(p.read_text(encoding='utf8'),str(p),'exec')
print(dict(phase=str(DEST),configs=len(grammar),inner_budget=3*len(grammar),protected=len(initial),training_started=False))
