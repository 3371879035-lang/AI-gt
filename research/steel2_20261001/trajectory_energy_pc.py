"""Supervise intermediate target inference and its physical-error direction.

K3 energy falls in the prior model while K1 sometimes predicts better. This
changes the learning objective: remove the unused Iron-output auxiliary loss,
then compare final-only Time feedback against feedback on every inference step
with a penalty for physical Time error increasing along the trajectory.
Query labels remain available only to internal epoch selection, never gradients.
"""
import copy
import joblib
import numpy as np
import torch
from torch import nn
from expert_target_pc import ExpertTargetPC
from unrolled_target_pc import TargetNetwork


def time_trajectory_loss(path, parent, truth, scale, mean_time, objective):
    predictions = [parent[:,1]*(1+target[:,1]*scale[1]) for target in path]
    errors = [torch.abs(prediction-truth[:,1])/mean_time for prediction in predictions]
    if objective == 'final_time':
        return errors[-1].mean()
    if objective != 'anytime_alignment':
        raise ValueError('Unknown trajectory supervision')
    if len(path) != 4:
        raise ValueError('K0/K1/K2/K3 training path required')
    physical = torch.stack(errors[1:]).mean()
    directional_regret = torch.stack([torch.relu(after-before) for before,after in zip(errors[:-1],errors[1:])]).mean()
    return physical + .5*directional_regret


class TrajectoryEnergyPC(ExpertTargetPC):
    def training_path(self, tx):
        anchor = self.net.encode(tx); state = anchor
        target = tx.new_zeros((len(tx),2),requires_grad=True); path=[target]
        for _ in range(3):
            energy = self.energy(state,target,anchor)
            dh,dt = torch.autograd.grad(energy.sum(),(state,target),create_graph=True)
            state = state-.1*dh; target = target-.4*dt; path.append(target)
        return path

    def save(self,path):
        state={k:v for k,v in self.__dict__.items() if k!='net'}
        weights={k:v.detach().numpy() for k,v in self.net.state_dict().items()} if hasattr(self,'net') else None
        joblib.dump({'schema':'trajectory_energy_pc_v1','state':state,'weights':weights},path)

    @classmethod
    def load(cls,path):
        data=joblib.load(path)
        if data['schema']!='trajectory_energy_pc_v1':raise ValueError('Wrong trajectory checkpoint')
        obj=cls.__new__(cls);obj.__dict__.update(data['state'])
        if data['weights'] is not None:
            obj.net=TargetNetwork(obj.groups,obj.config['attention'])
            obj.net.load_state_dict({k:torch.tensor(v) for k,v in data['weights'].items()})
        return obj


def fit_predict(config,x,y,parent,qx,qparent,names,seed,selection_y=None,selected_settings=None,callback=lambda:None):
    if selected_settings is not None and selection_y is not None:raise ValueError('Outer labels prohibited')
    if selected_settings is None and selection_y is None:raise ValueError('Internal selection required')
    objective=config['trajectory_supervision']
    if objective not in ('final_time','anytime_alignment'):raise ValueError('Unknown trajectory supervision')
    fixed=dict(selected_settings) if selected_settings is not None else {'epochs':0,'attention':config['attention'],'trajectory_supervision':objective}
    if (fixed['attention'],fixed['trajectory_supervision'])!=(config['attention'],objective):raise ValueError('Frozen learning mechanism differs')
    maximum=fixed['epochs'] if selected_settings is not None else config.get('max_epochs',160)
    model=TrajectoryEnergyPC({**config,'readout':'unrolled'},names,seed);curves=[]
    if maximum:
        tx=model.initialize(x,y,parent);py=torch.tensor(parent,dtype=torch.float32);ty=torch.tensor(y,dtype=torch.float32)
        scale=torch.tensor(model.residual_scale,dtype=torch.float32)
        optimizer=torch.optim.AdamW(model.net.parameters(),lr=.001,weight_decay=.02)
        random=np.random.default_rng(seed);best_state=None
        best=float(np.abs(qparent[:,1]-selection_y[:,1]).mean()) if selection_y is not None else None
        for epoch in range(1,maximum+1):
            callback();model.net.train();losses=[]
            for batch in np.array_split(random.permutation(len(x)),max(1,int(np.ceil(len(x)/256)))):
                path=model.training_path(tx[batch])
                loss=time_trajectory_loss(path,py[batch],ty[batch],scale,model.mean_y[1],objective)
                optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.net.parameters(),2.);optimizer.step();losses.append(float(loss.detach()))
            model.epochs=epoch
            if epoch%10==0 or epoch==maximum:
                row={'epoch':epoch,'trajectory_supervision':objective,'training_normalized_time_objective':float(np.mean(losses)),
                     'training_auxiliary_iron_loss':False,'train_time_mae':float(np.abs(model.predict(x,parent)[:,1]-y[:,1]).mean()),
                     'query_targets_used_for_fit':False}
                if selection_y is not None:
                    value=float(np.abs(model.predict(qx,qparent)[:,1]-selection_y[:,1]).mean());row['internal_selection_time_mae']=value
                    row['internal_selection_steps_time_mae']={str(k):float(np.abs(model.predict_with_steps(qx,qparent,k)[:,1]-selection_y[:,1]).mean()) for k in (0,1,3)}
                    if value<best:best=value;fixed['epochs']=epoch;best_state=copy.deepcopy(model.net.state_dict())
                curves.append(row)
        model.epochs=fixed['epochs']
        if selection_y is not None and best_state is not None:model.net.load_state_dict(best_state)
    return {'model':model,'prediction':model.predict(qx,qparent),'train_prediction':model.predict(x,parent),
            'selected_settings':fixed,'selected_iterations':fixed['epochs'],'curves':curves}
