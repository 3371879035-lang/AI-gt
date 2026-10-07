"""Evidence-driven child: independent target optimization and checkpoint selection.

Ancestor paired_local_affine showed Iron benefit and Time damage in both read
pilots. This child uses true-neighbor supervision only for Iron; the matched
child control removes it. Both arms select/refit each target independently
using internal labels, never splice heads based on outer outcomes.
"""
import copy
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from model_common import Preprocessor,threads
from paired_local_affine import LocalAffineNet,TIME_FIELDS

DEFAULTS = dict(n_bins=6,prototypes=16,iron_pair_supervision=True,
    target_schema='time_recipe',lr=.003,weight_decay=.002,batch_size=128,
    max_epochs=180,patience=25)
PAIR_WEIGHT = .25


class TargetSeparableModel:
    def __init__(self,nets,config,prep,center,scale):
        self.nets = nets
        self.config = config
        self.prep = prep
        self.center = np.asarray(center)
        self.scale = np.asarray(scale)

    def physical(self,pred,target):
        return torch.exp(float(self.center[target])+float(self.scale[target])*pred.clamp(-8.,8.))

    def predict(self,x,parent=None):
        threads()
        tx = torch.from_numpy(self.prep.transform(x))
        values = []
        for target,net in enumerate(self.nets):
            net.eval()
            outputs = []
            with torch.no_grad():
                for start in range(0,len(tx),128):
                    p,_ = net(tx[start:start+128])
                    outputs.append(self.physical(p[:,target],target).numpy())
            values.append(np.concatenate(outputs) if outputs else np.empty(0))
        return np.stack(values,1).astype(float)

    def save(self,path):
        torch.save(dict(schema='target_separable_local_affine_v1',
            states=[net.state_dict() for net in self.nets],network_configs=[net.c for net in self.nets],
            config=self.config,prep=self.prep.__dict__,center=self.center,scale=self.scale),path)

    @classmethod
    def load(cls,path):
        threads()
        v = torch.load(path,map_location='cpu',weights_only=False)
        if v['schema']!='target_separable_local_affine_v1':
            raise ValueError('Wrong separable model schema')
        prep = Preprocessor.__new__(Preprocessor)
        prep.__dict__.update(v['prep'])
        nets = []
        for c,state in zip(v['network_configs'],v['states']):
            net = LocalAffineNet(prep.output_dim,c)
            net.load_state_dict(state)
            nets.append(net)
        return cls(nets,v['config'],prep,v['center'],v['scale'])


@threadpool_limits.wrap(limits=1)
def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None):
        raise ValueError('Internal selection labels OR fixed refit settings required')
    x = np.asarray(x,float)
    y = np.asarray(y,float)
    query_x = np.asarray(query_x,float)
    if y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any() or len(x)<3:
        raise ValueError('Expected positive finite two-target fit labels')
    c = {**DEFAULTS,**config}
    if selected_settings is not None:
        for key in DEFAULTS:
            if key in selected_settings:
                c[key] = selected_settings[key]
        if selected_settings.get('independent_target_checkpoint_selection') is not True:
            raise ValueError('Wrong checkpoint-selection mechanism')
        budgets = [int(e) for e in selected_settings['target_epochs']]
    else:
        budgets = [int(c['max_epochs'])]*2
        selection_y = np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all() or (selection_y<=0).any():
            raise ValueError('Invalid internal labels')
    if len(budgets)!=2 or any(not 0<=e<=260 for e in budgets):
        raise ValueError('Invalid two-head epoch budget')
    prep = Preprocessor(x,names,c['n_bins'])
    fields = [names[j] for j in prep.num_indices]
    if c['target_schema'] not in ('time_recipe','all_fields'):
        raise ValueError('Unknown target schema')
    masks = np.ones((2,prep.output_dim),float)
    if c['target_schema']=='time_recipe':
        g = int(c['n_bins'])+1
        for i,name in enumerate(fields):
            if name not in TIME_FIELDS:
                masks[1,i*g:(i+1)*g] = 0.
    tx = torch.from_numpy(prep.transform(x))
    ty = torch.from_numpy(y.astype('float32'))
    center = np.median(np.log(y),0)
    scale = np.maximum(np.log(y).std(0),.001)
    normalized = torch.from_numpy(((np.log(y)-center)/scale).astype('float32'))
    denominators = torch.from_numpy(y.mean(0).astype('float32'))
    nominal = np.where(np.isfinite(x[:,prep.cat_index]),x[:,prep.cat_index],prep.center[prep.cat_index])
    nets = []
    for target in range(2):
        # Identical ridge/prototype initialization to ancestor on each head;
        # duplicating networks removes optimizer/clipping/stopping cross-talk.
        torch.manual_seed(int(seed))
        nc = {**c,'encoded_target_mask':masks.tolist(),
              'pair_weight':PAIR_WEIGHT if target==0 and c['iron_pair_supervision'] else 0.}
        net = LocalAffineNet(prep.output_dim,nc)
        net.initialize_fit(tx,normalized,nominal,np.random.default_rng(int(seed)))
        nets.append(net)
    model = TargetSeparableModel(nets,c,prep,center,scale)
    curves = []
    chosen_epochs = []
    for target,net in enumerate(nets):
        rng = np.random.default_rng(int(seed))
        optimizer = torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
        best = float('inf')
        state = None
        best_epoch = 0
        stale = 0
        if selection_y is not None:
            best = float(np.abs(model.predict(query_x)[:,target]-selection_y[:,target]).sum()/
                         np.abs(selection_y[:,target]).sum())
            state = copy.deepcopy(net.state_dict())
            curves.append(dict(target=['Iron','Time'][target],epoch=0,selection_target_WMAPE=best))
        for epoch in range(1,budgets[target]+1):
            if callback:
                callback()
            net.train()
            order = rng.permutation(len(tx))
            stats = []
            for start in range(0,len(tx),int(c['batch_size'])):
                ix = order[start:start+int(c['batch_size'])]
                optimizer.zero_grad(set_to_none=True)
                pred,_ = net(tx[ix])
                physical = model.physical(pred[:,target],target)
                risk = (physical-ty[ix,target]).abs().mean()/denominators[target]
                paired = risk.new_zeros(())
                if net.c['pair_weight']:
                    partners = net.partners[ix,target]
                    neighbor,_ = net(tx[partners])
                    neighbor_physical = model.physical(neighbor[:,target],target)
                    paired = ((physical-neighbor_physical)-(ty[ix,target]-ty[partners,target])).abs().mean()/denominators[target]
                # Preserve ancestor's per-target gradient scale (two-target
                # average), while independently clipping this active head.
                loss = .5*(risk+net.c['pair_weight']*paired)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite separable loss')
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),5.)
                optimizer.step()
                stats.append(dict(target_WMAPE=float(risk.detach()),
                    target_neighbor_difference_WMAPE=float(paired.detach()),training_objective=float(loss.detach())))
            row = dict(target=['Iron','Time'][target],epoch=epoch,
                **{key:float(np.mean([s[key] for s in stats])) for key in stats[0]})
            if selection_y is not None:
                value = float(np.abs(model.predict(query_x)[:,target]-selection_y[:,target]).sum()/
                              np.abs(selection_y[:,target]).sum())
                row['selection_target_WMAPE'] = value
                if value<best-1e-7:
                    best = value
                    state = copy.deepcopy(net.state_dict())
                    best_epoch = epoch
                    stale = 0
                else:
                    stale += 1
            curves.append(row)
            if selection_y is not None and stale>=int(c['patience']):
                break
        if state is not None:
            net.load_state_dict(state)
        chosen_epochs.append(best_epoch if selection_y is not None else budgets[target])
        curves.append(dict(target=['Iron','Time'][target],chosen_checkpoint_mechanism=net.diagnostics(tx[:128]),
                           chosen_target_epoch=chosen_epochs[-1]))
    settings = {key:c[key] for key in DEFAULTS}
    settings.update(epochs=max(chosen_epochs),target_epochs=chosen_epochs,
        independent_target_optimizers=True,independent_target_checkpoint_selection=True,
        fixed_pair_weights=[PAIR_WEIGHT if c['iron_pair_supervision'] else 0.,0.],
        target_order=['Iron','Time'],current_fit_only=True,parent_used=False,
        fit_serve_same_function=True,query_labels_used_for_inference=False,
        outer_labels_used_to_splice_heads=False)
    return dict(model=model,prediction=model.predict(query_x),train_prediction=model.predict(x),
                selected_settings=settings,curves=curves)
