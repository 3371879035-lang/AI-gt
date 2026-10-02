"""Build a different supervised risk; source-bound own-FIT warm controls."""
import sys,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from common import read,write,sha
SOURCE=ROOT/'group_risk_v40';DEST=ROOT/'group_risk_origin_v40'
OLD=ROOT/'function_origin_v12';PREVIOUS=ROOT/'weight_distribution_origin_v39'
if DEST.exists():raise FileExistsError('No duplicate phase build')
for name in ('warm_model.py','honest_model.py'):
    shutil.copy2(OLD/'snapshot'/name,SOURCE/name)
shutil.copy2(ROOT/'weight_distribution_v39/tiny_fixture.py',SOURCE/'tiny_fixture.py')
original=(OLD/'snapshot/warm_model.py').read_text(encoding='utf8')
start=original.index('    def fit(self,x,y,selection=None,fixed=None,seed=0):')
end=original.index('\n    def predict(',start)
fit=original[start:end]
changes={
    "self.time_floor=float(y[:,1].mean()*1e-5);self.chosen_steps=0":
        "self.time_floor=float(y[:,1].mean()*1e-5);self.chosen_steps=0\n"
        "        self.group_values,group_indices=fit_groups(x)\n"
        "        self.group_state=GroupRiskState(len(self.group_values),self.risk,eta=1.0)\n"
        "        self.events=[]",
    "loss=torch.mean(torch.abs(prediction-targets[ix]))/units":
        "per_row=torch.abs(prediction-targets[ix])/units\n"
        "                loss,event=self.group_state.objective(per_row,group_indices[ix])\n"
        "                event.update(epoch=epoch,batch_start=start,adaptive=self.risk=='adaptive')\n"
        "                self.events.append(event)",
    "saved=copy.deepcopy(self.models.state_dict())":
        "saved=(copy.deepcopy(self.models.state_dict()),self.group_state.log_weights.clone())",
    "curves.append(row)":
        "prob=self.group_state.probabilities()\n"
        "            errors=abs(y[:,1]-p[:,1])/units\n"
        "            group_losses=[float(errors[group_indices.numpy()==i].mean()) for i in range(len(self.group_values))]\n"
        "            row['group_risk']=dict(risk=self.risk,FIT_groups=len(self.group_values),\n"
        "                FIT_group_counts=[int((group_indices==i).sum()) for i in range(len(self.group_values))],\n"
        "                mean_group_loss=float(np.mean(group_losses)),max_group_loss=float(max(group_losses)),\n"
        "                probability_entropy=float(-(prob*torch.log(prob)).sum()),max_probability=float(prob.max()),\n"
        "                adversary_updates=self.group_state.updates,detached=True,only_FIT_real_spout=True)\n"
        "            curves.append(row)",
    "if saved is not None:self.models.load_state_dict(saved)":
        "if saved is not None:\n"
        "            self.models.load_state_dict(saved[0]);self.group_state.log_weights=saved[1]",
    "return dict(steps=int(chosen),curves=curves,parameters=dict(":
        "return dict(steps=int(chosen),curves=curves,stages=self.events,parameters=dict("
}
for a,b in changes.items():
    if a not in fit:raise ValueError('Historical fit anchor missing: '+a)
    fit=fit.replace(a,b)
header='''"""Real official-spout risk at source-exact own-FIT neural starts.

Finite AdamW / minibatch adaptation of detached group-DRO weighting. This is
not RL, a calibrated uncertainty model, or a guarantee of average WMAPE gains.
"""
import copy
import numpy as np
import torch
from torch import nn
from warm_model import WarmT2,FieldExpert
from honest_model import metric
from primitives import GroupRiskState,fit_groups

class GroupWarmT2(WarmT2):
    def __init__(self,cfg):
        super().__init__(cfg)
        self.risk=cfg['risk']
        if self.risk not in ('equal','adaptive'):raise ValueError('Unknown risk')

'''
tail='''

def create(cfg):return GroupWarmT2(cfg)

def recommended_configs():
    return [dict(id='G_'+kind+'_'+risk,method='group_risk',kind=kind,risk=risk,max_steps=16)
        for kind in ('continue','expand','hidden_block') for risk in ('equal','adaptive')]
'''
(SOURCE/'model.py').write_text(header+fit+tail,encoding='utf8')
DEST.mkdir()
shutil.copy2(ROOT/'common.py',DEST/'common.py')
for name in ('warm_model.py','honest_model.py','primitives.py','tiny_fixture.py'):
    shutil.copy2(SOURCE/name,DEST/name)
shutil.copy2(SOURCE/'model.py',DEST/'group_model.py')
(DEST/'test_group.py').write_text((SOURCE/'test_model.py').read_text(encoding='utf8').replace('from model import create','from group_model import create'),encoding='utf8')
(DEST/'router.py').write_text("""def create(config):
    if config['method'] in ('t2_control','honest_forest'):
        from honest_model import create as factory
    elif config['method']=='warm_t2':
        from warm_model import create as factory
    elif config['method']=='group_risk':
        from group_model import create as factory
    else:raise ValueError('Unknown frozen method')
    return factory(config)
""",encoding='utf8')
worker=(PREVIOUS/'worker.py').read_text(encoding='utf8').replace("'weight_distribution'","'group_risk'")
(DEST/'worker.py').write_text(worker,encoding='utf8')
sys.path.insert(0,str(DEST))
from group_model import recommended_configs
grammar=read(OLD/'GRAMMAR.json')+recommended_configs()
for c in grammar:c['line']='group_risk'
write(DEST/'GRAMMAR.json',grammar)
controller=(PREVIOUS/'controller.py').read_text(encoding='utf8')
controller=controller.replace("'weight_distribution'","'group_risk'")
controller=controller.replace("'distribution_model.py','moments.py'","'group_model.py','primitives.py'")
left=controller.index('INITIAL=');right=controller.index('\n',left)
initial=[c['id'] for c in grammar if c.get('risk')!='adaptive']
controller=controller[:left]+'INITIAL='+repr(initial)+controller[right:]
controller=controller.replace("'parameter_mean','function_mean','gaussian_integral'","'equal','adaptive'")
start=controller.index("            for name in (");end=controller.index(':\n',start)
roles=[c['id'] for c in grammar if c['method'] in ('warm_t2','group_risk')]
controller=controller[:start]+'            for name in '+repr(tuple(roles))+controller[end:]
# Replace distribution-specific bank checks with true FIT-group role/trajectory
# gates; no outer truth is opened by any of these checks.
start=controller.index('        for config in configs():',controller.index('def pre_metric_gate():'))
end=controller.index("    for path in sorted((ROOT/'results').glob('*/RESULT.json')):",start)
controller=controller[:start]+'''        for config in configs():
            if config['method']!='group_risk':continue
            now=ROOT/'results'/f"inner_{config['id']}_{fold}"
            curves=read(now/'CURVES.json');events=read(now/'STAGES.json')
            if not events or any(not row['adversary_detached'] or not row['absent_group_has_no_loss_update'] for row in events):
                raise ValueError('Group risk state protocol invalid')
            if not curves[0]['exact_start_function_preserved'] or curves[0]['mean_expert_delta_RMS']!=0:
                raise ValueError('Initial actual parent functions differ')
            if any(not row['group_risk']['only_FIT_real_spout'] for row in curves):
                raise ValueError('Non-FIT group risk input')
''' + controller[end:]
controller=controller.replace("all_new_inner_endpoint_curves_equal_actual_ordinary=True,\n        same_actual_bank_across_decoders=True",
    "same_actual_ordinary_historical_trajectories_exact=True,\n        real_FIT_group_risk_and_detached_adversary_protocol_valid=True")
controller=controller.replace("distribution_endpoint_and_bank_pairings_exact=True",
    "actual_FIT_group_role_adversary_protocol_valid=True")
(DEST/'controller.py').write_text(controller,encoding='utf8')
for name in ('DATA_MANIFEST.json','CAPSULE_GATE.json'):
    shutil.copy2(OLD/name,DEST/name)
write(DEST/'SETTINGS.json',read(ROOT/'SETTINGS.json'))
write(DEST/'reviewed_jobs.json',dict(reviewed=[],proposal='PROPOSAL.md'))
write(DEST/'AUDIT_PLAN.json',dict(fixed_before_any_new_training=True,
    all_artifacts_sources_data_states_curves_saved_inference_dual_metrics=True,
    complete_inner_trajectory_jobs=[f'inner_G_{kind}_{risk}_{fold}' for kind,risk in
        [('continue','equal'),('continue','adaptive'),('expand','adaptive')] for fold in ('dev0','dev1','dev2')],
    full_trajectory_count=9,not_all_NN_trajectories=True))
method="""# Real-spout supervised risk

Actual own-FIT seven-expert T2 continue/expand/hidden-block starts and ordinary
V12 continuations remain immutable controls. Only risk aggregation changes:
equal mean of actual spout-group mean losses, versus adaptive detached
exponentiated group weights. Loss units use global FIT mean Time.
Adversary eta=1.0 is fixed. Missing group receives no fabricated loss increment;
its unnormalized log weight is retained, all weights normalize for state, and
only present groups normalize in a minibatch objective. This is declared
minibatch/AdamW adaptation, no convex convergence or average-score guarantee.

Real groups are official spout1/2, approximately balanced, not anonymous IDs.
No demonstrated rare-group or test-domain-shift cause. Group loss and adversary
consume only FIT targets. Inner query only chooses completed checkpoints;
freeze graph/risk/epoch before blind outer refit. Reused dev folds and sealed
original689 are declared. Old Iron and complete Product round10/MDV2 restoration
are retained. No external weights/data, online inference, synthetic prior, RL,
test-feedback calibration, or official score reward.
"""
(SOURCE/'METHOD.md').write_text(method,encoding='utf8');(DEST/'PROPOSAL.md').write_text(method,encoding='utf8')
shutil.copy2(ROOT/'SUPERVISOR.txt',DEST/'SUPERVISOR.txt')
print(dict(phase=str(DEST),configs=len(grammar),inner_budget=3*len(grammar),protected=len(initial),training_started=False))
