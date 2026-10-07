"""Prepare a different function-risk experiment, without changing old freezes."""
import shutil, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from common import read,write
SOURCE=ROOT/'correction_jacobian_v44';DEST=ROOT/'correction_risk_origin_v44';OLD=ROOT/'hidden_edge_origin_v43'
if SOURCE.exists() or DEST.exists():raise FileExistsError('No duplicate preparation')
SOURCE.mkdir();DEST.mkdir()
for name in ('warm_model.py','honest_model.py','factor_model.py','primitives.py','edge_model.py','edge_primitives.py','tiny_fixture.py'):
    shutil.copy2(OLD/name,SOURCE/name)
shutil.copy2(ROOT/'correction_jacobian_primitives_v44.py',SOURCE/'risk_primitives.py')
old=(OLD/'factor_model.py').read_text(encoding='utf8')
fit=old[old.index('    def fit(self,x,y,selection=None,fixed=None,seed=0):'):old.index('\ndef create(')]
fit=fit.replace('AdaptedExpert(c,self.mode)','self.expert(c,x[:,:22])')
fit=fit.replace("        units=float(y[:,1].mean())", "        units=float(y[:,1].mean());self.unit=units\n        self.FIT_center=torch.tensor(x[:,:21].mean(0),dtype=torch.float64)\n        self.FIT_scale=torch.tensor(np.maximum(x[:,:21].std(0),1e-12),dtype=torch.float64)")
fit=fit.replace("topology_changes_hidden_representation=self.kind!='continue'", "topology_changes_hidden_representation=self.parameter_class!='affine'")
fit=fit.replace("            row['adaptation']=self.statistics()", "            row['adaptation']=self.statistics()\n            row['FIT_correction_Jacobian']=self.jacobian_summary(x[:,:22])")
fit=fit.replace("                optimizer.zero_grad();loss.backward()", "                optimizer.zero_grad()\n                penalty,jacobian=self.penalty(x[ix,:22])\n                bare_loss=loss\n                loss=loss+penalty\n                loss.backward()")
fit=fit.replace("                event=self.gradients();event.update(epoch=epoch,batch_start=start)", "                event=self.gradients();event.update(epoch=epoch,batch_start=start,\n                    bare_original_unit_MAE=float(bare_loss.detach()),correction_Jacobian_energy=float(penalty.detach()),\n                    correction_Jacobian_RMS=float(jacobian.detach().square().mean().sqrt()),\n                    category_derivative_excluded=True,reference_input_derivative_preserved=True,\n                    second_backward_into_learned_updates=True,extra_label_free_FIT_forward=True)")
fit=fit.replace('              parent_identity=self.capsule', '              parameter_class=self.parameter_class,risk_weight=1.,\n              parent_identity=self.capsule')
header='''"""FIT-only input-Jacobian risk of an inherited Time correction.

The penalty differentiates learned-minus-frozen functions with respect to21
continuous coordinates. Frozen reference parameters keep their input graph.
Original Product round10 deployment and oldIron are unchanged. No query truth.
"""
import copy
import numpy as np
import torch
from torch import nn
from warm_model import WarmT2,FieldExpert
from factor_model import AdaptedExpert,FactorWarmT2
from edge_model import SplineExpert,HiddenEdgeWarmT2
from honest_model import metric
from risk_primitives import correction_penalty

class CorrectionRisk(WarmT2):
    def __init__(self,cfg):
        super().__init__(dict(cfg,kind='continue'))
        self.parameter_class=cfg['parameter_class'];self.mode='full_delta';self.edge_mode=self.parameter_class
        if self.parameter_class not in ('affine','cubic','shared') or cfg.get('risk_weight',1.)!=1.:
            raise ValueError('Fixed finite risk grammar and lambda1 required')

    def expert(self,checkpoint,raw):
        return AdaptedExpert(checkpoint,'full_delta') if self.parameter_class=='affine' else SplineExpert(checkpoint,self.parameter_class,raw)

    def statistics(self):
        result=FactorWarmT2.statistics(self) if self.parameter_class=='affine' else HiddenEdgeWarmT2.statistics(self)
        return dict(**result,correction_Jacobian_risk=True,risk_weight=1.,continuous_coordinates=21,
            risk_coordinate_statistics_from_FIT_only=True,reference_input_graph_preserved=True,
            not_full_rounded_predictor_derivative=True,not_global_Lipschitz_guarantee=True)

    def gradients(self):
        return FactorWarmT2.gradients(self) if self.parameter_class=='affine' else HiddenEdgeWarmT2.gradients(self)

    def input_graph(self,raw):
        raw=torch.tensor(np.asarray(raw,float),dtype=torch.float64)
        z=((raw[:,:21]-self.FIT_center)/self.FIT_scale).requires_grad_(True)
        # An exact local affine coordinate chart: value equals the original
        # raw point bit-for-bit; derivative d(raw)/d(z)=the frozen FIT scale.
        # This avoids a raw->standard->raw rounding drift in the inherited path.
        continuous=raw[:,:21]+(z-z.detach())*self.FIT_scale
        differentiable_raw=torch.cat((continuous,raw[:,21:22]),1)
        encoded=[]
        for net in self.models:
            center=torch.tensor(net.center,dtype=torch.float64)
            scale=torch.tensor(net.scale,dtype=torch.float64)
            encoded.append(((differentiable_raw[:,net.columns]-center)/scale).to(torch.float32))
        return z,encoded

    def penalty(self,raw):
        z,encoded=self.input_graph(raw)
        learned=torch.stack([m(v) for m,v in zip(self.models,encoded)],1).double()
        # Parameters are frozen, but no no_grad here: input derivative is vital.
        reference=torch.stack([m(v) for m,v in zip(self.references,encoded)],1).double()
        d=learned-reference
        correction=.25*d[:,6]-.25*d[:,0]+.5*d[:,:6].mean(1)
        return correction_penalty(z,correction,self.unit)

    def jacobian_summary(self,raw):
        energy=0.;squares=0.;maximum=0.
        for start in range(0,len(raw),256):
            part=raw[start:start+256]
            with torch.enable_grad():e,j=self.penalty(part)
            energy+=float(e.detach())*len(part)
            squares+=float(j.detach().square().sum());maximum=max(maximum,float(j.detach().abs().max()))
        return dict(mean_half_squared_norm=energy/len(raw),RMS=float(np.sqrt(squares/(len(raw)*21))),
            max_abs=maximum,FIT_only=True,parameter_gradient_not_accumulated=True)

'''
tail='''
def create(cfg):
    if cfg.get('risk_weight',1.)==0:
        if cfg['parameter_class']=='affine':
            from factor_model import create as factory
            return factory(dict(cfg,kind='continue',update_mode='full_delta'))
        from edge_model import create as factory
        return factory(dict(cfg,kind='continue',edge_mode=cfg['parameter_class']))
    return CorrectionRisk(cfg)

def recommended_configs():
    return [dict(id='J_'+mode,method='correction_risk',kind='continue',parameter_class=mode,risk_weight=1.,max_steps=16)
        for mode in ('affine','cubic','shared')]
'''
(SOURCE/'model.py').write_text(header+fit+tail,encoding='utf8')
for path in SOURCE.glob('*.py'):
    shutil.copy2(path,DEST/('risk_model.py' if path.name=='model.py' else path.name))
shutil.copy2(ROOT/'common.py',DEST/'common.py')
router=(OLD/'router.py').read_text(encoding='utf8')
router=router.replace('    else:raise ValueError', "    elif config['method']=='correction_risk':\n        from risk_model import create as factory\n    else:raise ValueError")
(DEST/'router.py').write_text(router,encoding='utf8')
worker=(OLD/'worker.py').read_text(encoding='utf8').replace("'factor_adaptation','hidden_edge'", "'factor_adaptation','hidden_edge','correction_risk'")
(DEST/'worker.py').write_text(worker,encoding='utf8')
sys.path.insert(0,str(SOURCE))
from model import recommended_configs
grammar=read(OLD/'GRAMMAR.json')+recommended_configs()
for c in grammar:c['line']='correction_risk'
write(DEST/'GRAMMAR.json',grammar)
controller=(OLD/'controller.py').read_text(encoding='utf8')
controller=controller.replace("'edge_model.py','edge_primitives.py'", "'edge_model.py','edge_primitives.py','risk_model.py','risk_primitives.py'")
controller=controller.replace("'factor_adaptation','hidden_edge'", "'factor_adaptation','hidden_edge','correction_risk'")
controller=controller.replace("keys=('hidden_edge',)","keys=('correction_risk',)")
controller=controller.replace("('hidden_edge',):","('correction_risk',):").replace("[('hidden_edge','T_actual_T2')]","[('correction_risk','T_actual_T2')]")
controller=controller.replace("'piecewise','cubic','shared')","'piecewise','cubic','shared','affine','correction_risk')")
controller=controller.replace("'F_full_delta', 'E_piecewise']","'F_full_delta', 'E_piecewise', 'E_cubic', 'E_shared', 'J_affine']")
controller=controller.replace("'E_piecewise', 'E_cubic', 'E_shared'):","'E_piecewise', 'E_cubic', 'E_shared', 'J_affine', 'J_cubic', 'J_shared'):")
controller=controller.replace("in ('t2_control','honest_forest'))", "!= 'correction_risk')")
left=controller.index('        for config in configs():',controller.index('def pre_metric_gate():'))
right=controller.index("    for path in sorted((ROOT/'results').glob('*/RESULT.json')):",left)
controller=controller[:left]+'''        for name in ('E_piecewise','E_cubic','E_shared'):
            for stage in ('inner','outer'):
                now=ROOT/'results'/f'{stage}_{name}_{fold}'
                prior=ROOT.parent/'hidden_edge_origin_v43/results'/f'{stage}_{name}_{fold}'
                a=dict(np.load(now/'prediction.npz',allow_pickle=False));b=dict(np.load(prior/'prediction.npz',allow_pickle=False))
                if not np.array_equal(a['prediction'],b['prediction']) or not np.array_equal(a['query_ids'],b['query_ids']) or read(now/'RESULT.json')['steps']!=read(prior/'RESULT.json')['steps']:raise ValueError('Actual V43 ordinary edge prediction differs')
                if read(now/'CURVES.json')!=read(prior/'CURVES.json') or read(now/'STAGES.json')!=read(prior/'STAGES.json'):raise ValueError('Actual V43 ordinary full trajectory differs')
                historical_ordinary.append(dict(job=now.name,source_job=prior.name,pred_ID_step_fullcurves_events_exact=True))
        for config in configs():
            if config['method']!='correction_risk':continue
            now=ROOT/'results'/f"inner_{config['id']}_{fold}"
            curves=read(now/'CURVES.json');events=read(now/'STAGES.json')
            if not events or any(not e['original_base_gradients_absent'] or not e['reference_input_derivative_preserved'] for e in events):raise ValueError('Frozen-gradient/reference input protocol invalid')
            if curves[0]['mean_expert_delta_RMS']!=0 or curves[0]['FIT_correction_Jacobian']['mean_half_squared_norm']>1e-14:raise ValueError('Initial correction/input derivative differs')
            if any(not c['adaptation']['original_parameters_frozen'] for c in curves):raise ValueError('Original tensor changed')
''' +controller[right:]
controller=controller.replace('real_FIT_hidden_nonlinear_edge_protocol_valid','real_FIT_correction_Jacobian_risk_protocol_valid')
controller=controller.replace('actual_FIT_frozen_matrix_update_protocol_valid=True','actual_FIT_correction_Jacobian_risk_valid=True,eighteen_actual_V43_edge_full_trajectories_exact=True')
(DEST/'controller.py').write_text(controller,encoding='utf8')
for name in ('DATA_MANIFEST.json','CAPSULE_GATE.json'):shutil.copy2(OLD/name,DEST/name)
write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
write(DEST/'AUDIT_PLAN.json',dict(fixed_before_any_new_training=True,
    all_artifacts_sources_data_states_curves_saved_inference_dual_metrics=True,
    complete_inner_trajectory_jobs=[f'inner_J_{mode}_{fold}' for mode in ('affine','cubic','shared') for fold in ('dev0','dev1','dev2')],
    full_trajectory_count=9,not_all_NN_trajectories=True))
method='''# FIT correction-function Jacobian risk

The learned-minus-frozen seven-expert smooth Time correction is differentiated
with respect to21 FIT-scaled continuous input coordinates. Add half its mean
squared derivative norm, lambda1 fixed, to original-unit MAE/FIT unit. Discrete
spout is held fixed. All original expert tensors, reference parameters and FIT
statistics are frozen; reference INPUT derivatives remain in the graph.

An exact local affine coordinate chart preserves the original raw values, with
derivative given by the frozen FIT scale. No numerical roundtrip substitutes for
historical coordinates. Bare MAE keeps the actual ordinary path; the additional
label-free FIT forward and double backward implement the new risk. Same FIT
rows, initialization and optimizer update count, with extra derivative work;
this is not equal computational cost. Lambda0 returns the actual ordinary
implementation unchanged. Affine/cubic/shared actual historical trajectories
must reproduce. Scalar functions are row-separable; no batch/query statistics.

Full inference retains Product round10 and oldIron. The penalty concerns only
the smooth correction, not the full rounded predictor, physical derivatives,
global Lipschitz guarantees or a full author method. No external weights/data,
query truth, official-score rewards or original689 exploration. Owninner selects
only completed checkpoints then freezes before blindouter. Reused dev folds and
uncalibrated noise floor remain. No risk-weight/seed/epoch/grid sweeps.
'''
(SOURCE/'METHOD.md').write_text(method,encoding='utf8');(DEST/'PROPOSAL.md').write_text(method,encoding='utf8')
for path in DEST.glob('*.py'):compile(path.read_text(encoding='utf8'),str(path),'exec')
print(dict(phase=str(DEST),configurations=len(grammar),inner_budget=3*len(grammar),training_started=False))
