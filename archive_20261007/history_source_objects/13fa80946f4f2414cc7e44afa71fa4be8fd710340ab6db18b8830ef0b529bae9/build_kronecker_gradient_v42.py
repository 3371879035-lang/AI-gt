"""Prepare a finite, independently frozen matrix-gradient learning mechanism."""
import sys,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from common import read,write
SOURCE=ROOT/'kronecker_gradient_v42';DEST=ROOT/'kronecker_origin_v42';OLD=ROOT/'factor_origin_v41'
if SOURCE.exists() or DEST.exists():raise FileExistsError('No duplicate preparation')
SOURCE.mkdir();DEST.mkdir()
for name in ('warm_model.py','honest_model.py','factor_model.py','primitives.py','tiny_fixture.py'):
    shutil.copy2(OLD/name,SOURCE/name)
shutil.copy2(ROOT/'kronecker_gradient_primitives_v42.py',SOURCE/'matrix_primitives.py')
original=(OLD/'factor_model.py').read_text(encoding='utf8')
left=original.index('    def fit(self,x,y,selection=None,fixed=None,seed=0):');right=original.index('\ndef create(',left)
fit=original[left:right]
changes={
    'optimizer=torch.optim.AdamW(self.models.parameters(),lr=.0003,weight_decay=.003)':
        "self.matrix_optimizer=MatrixUpdateOptimizer([u.delta for m in self.models for u in m.updates.values()],self.optimizer_mode)\n        optimizer=self.matrix_optimizer",
    'saved=copy.deepcopy(self.models.state_dict())':
        "saved=(copy.deepcopy(self.models.state_dict()),copy.deepcopy(optimizer.state_dict()))",
    '                self.events.append(event)\n                torch.nn.utils.clip_grad_norm_(self.models.parameters(),1.)\n                optimizer.step()':
        "                torch.nn.utils.clip_grad_norm_(self.models.parameters(),1.)\n                event['matrix_update']=optimizer.step()\n                self.events.append(event)",
    '        if saved is not None:self.models.load_state_dict(saved)':
        "        if saved is not None:\n            self.models.load_state_dict(saved[0]);optimizer.load_state_dict(saved[1])",
    '              parent_identity=self.capsule':
        "              optimizer_mode=self.optimizer_mode,optimizer_metrics_saved=True,\n              parent_identity=self.capsule"
}
for a,b in changes.items():
    if a not in fit:raise ValueError('Actual historical anchor missing: '+a)
    fit=fit.replace(a,b)
header='''"""Online correlated matrix-gradient updates for immutable own-FIT expert bases."""
import copy
import numpy as np
import torch
from torch import nn
from factor_model import FactorWarmT2,AdaptedExpert
from warm_model import FieldExpert
from honest_model import metric
from matrix_primitives import MatrixGradientMetric,inverse_fourth_root

class MatrixUpdateOptimizer:
    def __init__(self,parameters,mode):
        self.parameters=list(parameters);self.mode=mode;self.lr=.0003
        self.metrics=[MatrixGradientMetric(tuple(p.shape),mode) for p in self.parameters]
        if not self.parameters or any(not p.requires_grad for p in self.parameters):raise ValueError('Only actual unrestricted hidden deltas')

    def zero_grad(self):
        for p in self.parameters:p.grad=None

    @torch.no_grad()
    def step(self):
        events=[]
        for p,metric_state in zip(self.parameters,self.metrics):
            if p.grad is None:raise ValueError('Unexposed trainable hidden matrix')
            g=p.grad.detach();direction=metric_state.direction(g)
            diagonal=g.double()/(metric_state.diagonal.sqrt()+metric_state.diagonal_eps)
            pre=direction.double();raw=g.double()
            norms=lambda z:z.square().sum((-1,-2)).sqrt()
            dn=norms(diagonal);pn=norms(pre);gn=norms(raw)
            cosine=(raw*pre).sum((-1,-2))/(gn*pn).clamp_min(1e-30)
            positive=gn>0
            if not torch.isfinite(direction).all() or torch.any((raw*pre).sum((-1,-2))<0):raise ValueError('Invalid preconditioned descent direction')
            p.add_(direction,alpha=-self.lr)
            events.append(dict(raw_gradient_norm=float(gn.mean()),direction_norm=float(pn.mean()),
                diagonal_norm=float(dn.mean()),cosine_to_raw=float(cosine[positive].mean()) if bool(positive.any()) else 1.,
                graft_norm_max_relative_error=float(((pn-dn).abs()/dn.clamp_min(1e-30))[positive].max()) if bool(positive.any()) else 0.))
        return dict(optimizer_mode=self.mode,metric_steps=self.metrics[0].steps,
            mean_raw_gradient_norm=float(np.mean([e['raw_gradient_norm'] for e in events])),
            mean_direction_norm=float(np.mean([e['direction_norm'] for e in events])),
            mean_diagonal_control_norm=float(np.mean([e['diagonal_norm'] for e in events])),
            mean_cosine_to_raw=float(np.mean([e['cosine_to_raw'] for e in events])),
            max_graft_norm_relative_error=max(e['graft_norm_max_relative_error'] for e in events),
            no_query_statistics=True,no_momentum_EMA_or_added_decay=True)

    def state_dict(self):return [m.state_dict() for m in self.metrics]

    def load_state_dict(self,state):
        if len(state)!=len(self.metrics):raise ValueError('Optimizer-state count differs')
        for m,s in zip(self.metrics,state):m.load_state_dict(s)

    def statistics(self):
        residuals=[];offdiag=[]
        for m in self.metrics:
            for a in (m.left,m.right):
                b=inverse_fourth_root(a)
                residuals.append(float((b@b@b@b@a-torch.eye(a.shape[-1],dtype=a.dtype)).abs().max()))
                diagonal=torch.diag_embed(a.diagonal(dim1=-2,dim2=-1))
                offdiag.append(float((a-diagonal).square().sum().sqrt()/a.square().sum().sqrt().clamp_min(1e-30)))
        steps=[m.steps for m in self.metrics]
        if len(set(steps))!=1:raise ValueError('Metrics have unequal FIT exposure')
        if not np.isfinite(residuals).all() or max(residuals)>1e-5:raise ValueError('Spectral root residual excessive')
        return dict(mode=self.mode,metric_steps=steps[0],metric_blocks=len(self.metrics),
            spectral_root_max_residual=max(residuals),mean_offdiagonal_second_moment_fraction=float(np.mean(offdiag)),
            eta=self.lr,matrix_epsilon=1e-12,diagonal_epsilon=1e-8,per_field_separate_2D=True,
            metric_uses_FIT_gradients_only=True,not_Hessian_or_Fisher=True)

class KroneckerWarmT2(FactorWarmT2):
    def __init__(self,cfg):
        super().__init__(dict(cfg,kind='continue',update_mode='full_delta'))
        self.optimizer_mode=cfg['optimizer_mode']
        if self.optimizer_mode not in ('diagonal','matrix','grafted'):raise ValueError('Finite fixed optimizer grammar')

    def statistics(self):
        out=super().statistics();out['gradient_metric']=self.matrix_optimizer.statistics();return out

'''
tail="""
def create(cfg):return KroneckerWarmT2(cfg)

def recommended_configs():
    return [dict(id='K_'+mode,method='kronecker_gradient',kind='continue',update_mode='full_delta',optimizer_mode=mode,max_steps=16)
        for mode in ('diagonal','matrix','grafted')]
"""
(SOURCE/'model.py').write_text(header+fit+tail,encoding='utf8')
for name in ('warm_model.py','honest_model.py','factor_model.py','primitives.py','matrix_primitives.py','tiny_fixture.py'):
    shutil.copy2(SOURCE/name,DEST/name)
shutil.copy2(SOURCE/'model.py',DEST/'gradient_model.py');shutil.copy2(ROOT/'common.py',DEST/'common.py')
router=(OLD/'router.py').read_text(encoding='utf8')
router=router.replace("    else:raise ValueError", "    elif config['method']=='kronecker_gradient':\n        from gradient_model import create as factory\n    else:raise ValueError")
(DEST/'router.py').write_text(router,encoding='utf8')
worker=(OLD/'worker.py').read_text(encoding='utf8').replace("('warm_t2','factor_adaptation')","('warm_t2','factor_adaptation','kronecker_gradient')")
(DEST/'worker.py').write_text(worker,encoding='utf8')
sys.path.insert(0,str(DEST));from gradient_model import recommended_configs
grammar=[c for c in read(OLD/'GRAMMAR.json') if c['method']!='factor_adaptation' or c['id']=='F_full_delta']+recommended_configs()
for c in grammar:c['line']='kronecker_gradient'
write(DEST/'GRAMMAR.json',grammar)
controller=(OLD/'controller.py').read_text(encoding='utf8').replace("'factor_adaptation',)","'kronecker_gradient',)").replace("('factor_adaptation','T_actual_T2')","('kronecker_gradient','T_actual_T2')")
controller=controller.replace("('warm_t2','factor_adaptation')","('warm_t2','factor_adaptation','kronecker_gradient')")
controller=controller.replace("'factor_model.py','primitives.py'","'factor_model.py','primitives.py','gradient_model.py','matrix_primitives.py'")
left=controller.index('INITIAL=');right=controller.index('\n',left)
initial=[c['id'] for c in grammar if c.get('optimizer_mode') in (None,'diagonal')]
controller=controller[:left]+'INITIAL='+repr(initial)+controller[right:]
controller=controller.replace("'full_delta','fixed_factor','learned_factor'","'full_delta','diagonal','matrix','grafted'")
left=controller.index('            for name in (');right=controller.index(':\n',left)
roles=[c['id'] for c in grammar if c['method'] in ('warm_t2','factor_adaptation','kronecker_gradient')]
controller=controller[:left]+'            for name in '+repr(tuple(roles))+controller[right:]
left=controller.index('        for config in configs():',controller.index('def pre_metric_gate():'))
right=controller.index("    for path in sorted((ROOT/'results').glob('*/RESULT.json')):",left)
controller=controller[:left]+'''        for stage in ('inner','outer'):
            now=ROOT/'results'/f'{stage}_F_full_delta_{fold}'
            prior=ROOT.parent/'factor_origin_v41/results'/f'{stage}_F_full_delta_{fold}'
            a=dict(np.load(now/'prediction.npz',allow_pickle=False));b=dict(np.load(prior/'prediction.npz',allow_pickle=False))
            if not np.array_equal(a['prediction'],b['prediction']) or not np.array_equal(a['query_ids'],b['query_ids']) or read(now/'RESULT.json')['steps']!=read(prior/'RESULT.json')['steps']:raise ValueError('Actual V41 hidden AdamW prediction/ID/step differs')
            if read(now/'CURVES.json')!=read(prior/'CURVES.json') or read(now/'STAGES.json')!=read(prior/'STAGES.json'):raise ValueError('Actual V41 complete hidden AdamW trajectory differs')
            historical_ordinary.append(dict(job=now.name,source_job=prior.name,pred_ID_step_fullcurves_events_exact=True))
        for config in configs():
            if config['method']!='kronecker_gradient':continue
            now=ROOT/'results'/f"inner_{config['id']}_{fold}"
            curves=read(now/'CURVES.json');events=read(now/'STAGES.json')
            if not events or any(not row['original_base_gradients_absent'] for row in events):raise ValueError('Frozen-gradient protocol invalid')
            if not curves[0]['exact_start_function_preserved'] or curves[0]['mean_expert_delta_RMS']!=0:raise ValueError('Actual initial function differs')
            if any(not row['adaptation']['original_parameters_frozen'] or row['adaptation']['gradient_metric']['spectral_root_max_residual']>1e-5 for row in curves):raise ValueError('Frozen base or spectral metric invalid')
            if config['optimizer_mode']=='grafted' and any(row['matrix_update']['max_graft_norm_relative_error']>1e-5 for row in events):raise ValueError('Actual graft norm differs')
''' +controller[right:]
controller=controller.replace('real_FIT_factor_adaptation_and_detached_adversary_protocol_valid','real_FIT_matrix_gradient_protocol_valid')
controller=controller.replace('actual_FIT_frozen_matrix_update_protocol_valid=True','actual_FIT_frozen_matrix_update_protocol_valid=True,six_actual_V41_hidden_AdamW_full_trajectories_exact=True')
(DEST/'controller.py').write_text(controller,encoding='utf8')
for name in ('DATA_MANIFEST.json','CAPSULE_GATE.json'):shutil.copy2(OLD/name,DEST/name)
write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'));write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
write(DEST/'AUDIT_PLAN.json',dict(fixed_before_any_new_training=True,
    all_artifacts_sources_data_states_curves_saved_inference_dual_metrics=True,
    complete_inner_trajectory_jobs=[f'inner_K_{mode}_{fold}' for mode in ('diagonal','matrix','grafted') for fold in ('dev0','dev1','dev2')],
    full_trajectory_count=9,not_all_NN_trajectories=True))
method='''# Matrix-gradient geometry for locally trained T2

Use the same unrestricted frozen-base hidden matrices as actual V41 full_delta.
Only the training metric changes: diagonal AdaGrad, online left/right Shampoo
inverse fourth roots, or per-field matrix directions grafted to the diagonal
norm. All seven original tensors/references/statistics remain immutable and the
complete T2 restored Product-round10 formula/old Iron are retained. There is no
external pretrained model, query target, online inference or external data.

Matrix epsilon1e-12/diagonal epsilon1e-8/eta0.0003 and sixteen epochs are fixed;
no momentum, EMA or additional decay. Fields are separate2D blocks, accumulated
and eigensolved in float64. Spectral/nonfinite checks fail closed. This is an
adaptation of the Shampoo matrix equation, not its distributed implementation,
an exact Hessian/Fisher or a nonconvex convergence guarantee. Same actual V41
AdamW full trajectories and strong T2/forest controls are required before blind
outer truth. Own-inner selects only completed checkpoints; selected parameter
and optimizer states are restored together. Query inference never updates the
metric. Reused dev folds/related finite replay views/noise-floor limits remain.
The neural FIT parent is in-sample own-FIT, not OOF; forest controls use actual
row-excluded OOF. Finite grammar exhaustion is not learned stopping.
'''
(SOURCE/'METHOD.md').write_text(method,encoding='utf8');(DEST/'PROPOSAL.md').write_text(method,encoding='utf8')
shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt')
for p in DEST.glob('*.py'):compile(p.read_text(encoding='utf8'),str(p),'exec')
print(dict(phase=str(DEST),configs=len(grammar),inner_budget=3*len(grammar),protected=len(initial),training_started=False))
