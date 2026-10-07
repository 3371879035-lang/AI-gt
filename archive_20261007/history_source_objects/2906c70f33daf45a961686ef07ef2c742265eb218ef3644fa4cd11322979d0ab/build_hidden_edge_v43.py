"""Prepare an independently frozen hidden nonlinear edge-function experiment."""
import shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from common import read, write
SOURCE = ROOT / 'hidden_edge_v43'
DEST = ROOT / 'hidden_edge_origin_v43'
OLD = ROOT / 'kronecker_origin_v42'
if SOURCE.exists() or DEST.exists():
    raise FileExistsError('No duplicate preparation')
SOURCE.mkdir(); DEST.mkdir()
for name in ('warm_model.py', 'honest_model.py', 'factor_model.py', 'primitives.py', 'tiny_fixture.py'):
    shutil.copy2(OLD / name, SOURCE / name)
shutil.copy2(ROOT / 'hidden_edge_primitives_v43.py', SOURCE / 'edge_primitives.py')
original = (OLD / 'factor_model.py').read_text(encoding='utf8')
fit = original[original.index('    def fit(self,x,y,selection=None,fixed=None,seed=0):'):original.index('\ndef create(')]
fit = fit.replace('AdaptedExpert(c,self.mode)', 'SplineExpert(c,self.edge_mode,x[:,:22])')
fit = fit.replace("topology_changes_hidden_representation=self.kind!='continue'", 'topology_changes_hidden_representation=True')
fit = fit.replace('              parent_identity=self.capsule', '              edge_mode=self.edge_mode,\n              parent_identity=self.capsule')
header = '''"""Nonlinear hidden-edge residuals of lawful locally trained T2 experts.

Original affine/GELU arithmetic and the complete restored deployment formula are
retained. This is not the complete author KAN implementation or external weights.
"""
import copy
import numpy as np
import torch
from torch import nn
from warm_model import WarmT2,FieldExpert
from honest_model import metric
from edge_primitives import HiddenFITCoordinates

class SplineExpert(FieldExpert):
    def __init__(self,checkpoint,mode,raw_fit):
        super().__init__(checkpoint,'continue')
        if self.depth!=2 or mode not in ('piecewise','cubic','shared'):
            raise ValueError('One existing hidden affine map and finite edge grammar required')
        for p in self.params.parameters():p.requires_grad_(False)
        self.edge_mode=mode
        self.degree,self.intervals=(1,6) if mode=='piecewise' else (3,4)
        with torch.no_grad():hidden=self.hidden_input(self.encode(raw_fit))
        self.coords=HiddenFITCoordinates(hidden,self.degree,self.intervals)
        shape=(self.channels,self.width,7) if mode=='shared' else (self.channels,self.width,self.width,7)
        self.coefficients=nn.Parameter(torch.zeros(shape,dtype=torch.float32))
        # Exact mathematical finite-span diagnostic in float64. Forward uses
        # the old float32 path; it does not claim float64 orthogonality there.
        h=hidden.double();u=(h-self.coords.lo)/self.coords.span
        a=torch.stack((torch.ones_like(u),u),-1)
        b=self.coords.transform(h)
        self.fit_projection_residual=float(torch.einsum('nfia,nfik->fiak',a,b).abs().max()/len(h))
        self.fit_forward_projection_residual=float(torch.einsum('nfia,nfik->fiak',a,self.coords.transform(hidden).double()).abs().max()/len(h))
        self.constant_hidden_coordinates=int(self.coords.constant.sum())
        self.fit_rows=len(h)

    def hidden_input(self,x):
        a=torch.cat([x]+[(x[:,i]*x[:,j])[:,None] for i,j in self.pairs],dim=1)
        h=torch.nn.functional.gelu(a[:,:,None]*self.par('backbone.input_weight')+self.par('backbone.input_bias'))
        pair_x=torch.stack([x[:,[i,j]] for i,j in self.pairs],dim=1)
        products=torch.stack([x[:,i]*x[:,j] for i,j in self.pairs],dim=1)
        ph=torch.nn.functional.gelu(products[:,:,None]*self.par('backbone.input_weight')[len(self.input_names):]+self.par('backbone.input_bias')[len(self.input_names):]+torch.einsum('bpi,piw->bpw',pair_x,self.par('backbone.coordinate_weight')))
        return torch.cat([h[:,:len(self.input_names)],ph],dim=1)

    def edge_correction(self,h):
        b=self.coords.transform(h)
        if self.edge_mode=='shared':
            nonlinear=torch.einsum('nfik,fik->nfi',b,self.coefficients)
            return torch.einsum('nfi,fio->nfo',nonlinear,self.par('backbone.weights.0'))
        return torch.einsum('nfik,fiok->nfo',b,self.coefficients)

    def forward(self,x):
        h=self.hidden_input(x)
        original=torch.einsum('bfh,fhk->bfk',h,self.par('backbone.weights.0'))+self.par('backbone.biases.0')
        h=torch.nn.functional.gelu(original+self.edge_correction(h))
        median=torch.einsum('bfh,fho->bo',h,self.par('median_head.weight'))/np.sqrt(self.channels)+self.par('median_head.bias')
        return torch.exp(torch.clamp(self.log_center+median,-25,25))[:,0]

    def new_state_norm(self):return float(self.coefficients.detach().square().sum().sqrt())

    @torch.no_grad()
    def tail_fraction(self,raw):
        h=self.hidden_input(self.encode(raw)).double()
        u=(h-self.coords.lo)/self.coords.span
        return float(((u<0)|(u>1)).double().mean())

class HiddenEdgeWarmT2(WarmT2):
    def __init__(self,cfg):
        super().__init__(dict(cfg,kind='continue'));self.edge_mode=cfg['edge_mode']
        if self.edge_mode not in ('piecewise','cubic','shared'):raise ValueError('Unknown hidden edge mechanism')

    def statistics(self):
        return dict(mode=self.edge_mode,finite_basis_coordinates=7,
            degree=self.models[0].degree,intervals=self.models[0].intervals,
            shared_input_function=self.edge_mode=='shared',
            trainable_parameters=sum(p.numel() for p in self.models.parameters() if p.requires_grad),
            coefficient_RMS=float(np.sqrt(np.mean([float(m.coefficients.detach().square().mean()) for m in self.models]))),
            FIT_float64_constant_linear_projection_residual=max(m.fit_projection_residual for m in self.models),
            FIT_float32_forward_projection_residual=max(m.fit_forward_projection_residual for m in self.models),
            constant_hidden_coordinate_count=sum(m.constant_hidden_coordinates for m in self.models),
            original_parameters_frozen=all(not p.requires_grad for m in self.models for p in m.params.parameters()),
            original_affine_GELU_retained=True,only_hidden_edge_residuals=True,
            fixed_map_query_never_updates=True,not_complete_KAN=True,
            projected_basis_has_affine_tails=True,finite_FIT_span_not_all_additive_functions=True)

    def gradients(self):
        original_absent=all(p.grad is None for m in self.models for p in m.params.parameters())
        if not original_absent:raise ValueError('Original frozen expert entered gradient')
        gradients=[m.coefficients.grad for m in self.models]
        if any(g is None or not torch.isfinite(g).all() for g in gradients):raise ValueError('Missing/nonfinite nonlinear edge gradient')
        return dict(mode=self.edge_mode,original_base_gradients_absent=True,
            coefficient_gradient_norm=float(np.sqrt(sum(float(g.detach().square().sum()) for g in gradients))),
            fixed_map_uses_FIT_features_only=True)

'''
tail = '''
def create(cfg):return HiddenEdgeWarmT2(cfg)

def recommended_configs():
    return [dict(id='E_'+mode,method='hidden_edge',kind='continue',edge_mode=mode,max_steps=16)
        for mode in ('piecewise','cubic','shared')]
'''
(SOURCE / 'model.py').write_text(header + fit + tail, encoding='utf8')
for name in ('warm_model.py','honest_model.py','factor_model.py','primitives.py','tiny_fixture.py','edge_primitives.py'):
    shutil.copy2(SOURCE / name, DEST / name)
shutil.copy2(SOURCE / 'model.py', DEST / 'edge_model.py')
shutil.copy2(ROOT / 'common.py', DEST / 'common.py')
router = (ROOT / 'factor_origin_v41/router.py').read_text(encoding='utf8')
router = router.replace('    else:raise ValueError', "    elif config['method']=='hidden_edge':\n        from edge_model import create as factory\n    else:raise ValueError")
(DEST / 'router.py').write_text(router, encoding='utf8')
worker = (OLD / 'worker.py').read_text(encoding='utf8').replace("'kronecker_gradient'", "'hidden_edge'")
(DEST / 'worker.py').write_text(worker, encoding='utf8')
sys.path.insert(0, str(SOURCE))
from model import recommended_configs
grammar = [c for c in read(OLD / 'GRAMMAR.json') if c['method'] != 'kronecker_gradient'] + recommended_configs()
for c in grammar:c['line']='hidden_edge'
write(DEST / 'GRAMMAR.json', grammar)
controller = (OLD / 'controller.py').read_text(encoding='utf8')
controller = controller.replace("'gradient_model.py','matrix_primitives.py'", "'edge_model.py','edge_primitives.py'")
controller = controller.replace('kronecker_gradient', 'hidden_edge')
controller = controller.replace("'K_diagonal'", "'E_piecewise'").replace("'K_matrix'", "'E_cubic'").replace("'K_grafted'", "'E_shared'")
controller = controller.replace("'diagonal','matrix','grafted'", "'piecewise','cubic','shared'")
left = controller.index('        for config in configs():', controller.index('def pre_metric_gate():'))
right = controller.index("    for path in sorted((ROOT/'results').glob('*/RESULT.json')):", left)
controller = controller[:left] + '''        for config in configs():
            if config['method']!='hidden_edge':continue
            now=ROOT/'results'/f"inner_{config['id']}_{fold}"
            curves=read(now/'CURVES.json');events=read(now/'STAGES.json')
            if not events or any(not row['original_base_gradients_absent'] for row in events):raise ValueError('Frozen-gradient protocol invalid')
            if not curves[0]['exact_start_function_preserved'] or curves[0]['mean_expert_delta_RMS']!=0:raise ValueError('Actual initial nonlinear-edge function differs')
            if any(not row['adaptation']['original_parameters_frozen'] or row['adaptation']['FIT_float64_constant_linear_projection_residual']>1e-8 or row['adaptation']['FIT_float32_forward_projection_residual']>1e-5 for row in curves):raise ValueError('Frozen base or finite projection invalid')
''' + controller[right:]
controller = controller.replace('real_FIT_matrix_gradient_protocol_valid', 'real_FIT_hidden_nonlinear_edge_protocol_valid')
(DEST / 'controller.py').write_text(controller, encoding='utf8')
for name in ('DATA_MANIFEST.json','CAPSULE_GATE.json'):
    shutil.copy2(OLD / name, DEST / name)
write(DEST / 'SETTINGS.json', read(ROOT / 'SETTINGS.json'))
write(DEST / 'reviewed_jobs.json', dict(reviewed=[], proposal='PROPOSAL.md'))
write(DEST / 'AUDIT_PLAN.json', dict(fixed_before_any_new_training=True,
    all_artifacts_sources_data_states_curves_saved_inference_dual_metrics=True,
    complete_inner_trajectory_jobs=[f'inner_E_{mode}_{fold}' for mode in ('piecewise','cubic','shared') for fold in ('dev0','dev1','dev2')],
    full_trajectory_count=9, not_all_NN_trajectories=True,
    added_shared_control_before_new_training=True))
method = '''# Function-preserving hidden nonlinear edges

At each locally trained own-FIT expert hidden affine map, insert learned spline
edge residuals before the original GELU. All original tensors and seven references
remain frozen. FIT latent ranges and finite [constant,linear] projection are fixed;
zero coefficients start at the actual full restored T2 function. Degree1/six
intervals and degree3/four intervals both have seven coordinates. A shared-input
cubic function transported through the original W0 is a lower-capacity control;
it differs from independent outgoing-edge functions, not just another seed.

Raw clamped spline tails are constant; after FIT projection the residual basis has
affine tails. Orthogonality is only to the declared FIT finite linear span. This
is an adaptation inspired by KAN, retaining GELU and the old affine path, not the
complete author method or a raw-field spline embedding under a new name.

Original-unit FIT MAE, same16 epochs/AdamW .0003/.003/batch256 are fixed. Own-inner
selects only completed checkpoints before blind outer refit. Actual V41 affine
and V12 ordinary full trajectories, forest and T2 controls gate metric truth.
Neural FIT parent is in-sample own-FIT, not OOF; forest controls are actual OOF.
No query truth, external data/weights or official-score reward. Reused development
folds, finite grammar and uncalibrated noise floor remain limitations. More spline
parameters can overfit; this engineering preparation is not a score result.
'''
(SOURCE / 'METHOD.md').write_text(method, encoding='utf8')
(DEST / 'PROPOSAL.md').write_text(method, encoding='utf8')
shutil.copy2(ROOT / 'SUPERVISOR.txt', DEST / 'SUPERVISOR.txt')
for path in DEST.glob('*.py'):compile(path.read_text(encoding='utf8'),str(path),'exec')
print(dict(phase=str(DEST), configurations=len(grammar), inner_budget=3*len(grammar), training_started=False))
