"""Frozen physical teacher input deformation versus exact matched input tangent.
No compressed student, teacher body updates, or teacher parameter tangent.
"""
import copy,importlib.util,pathlib
_spec=importlib.util.spec_from_file_location('_input_transport_teacher',pathlib.Path(__file__).with_name('frozen_teacher.py'))
t=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(t)
np=t.np;torch=t.torch;nn=t.nn
DEFAULTS=dict(arm='nonlinear',width=64,max_epochs=120,patience=25,batch_size=128,lr=.001,weight_decay=.001,max_displacement=.25)
class Warp(nn.Module):
    def __init__(self,d,n,width):
        super().__init__();self.body=nn.Sequential(nn.Linear(d,width),nn.Tanh());self.head=nn.Linear(width,n)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,z):return torch.tanh(self.head(self.body(z)))
class Model:
    def __init__(self,prep,teacher,warp,c):self.prep=prep;self.teacher=teacher;self.warp=warp;self.c=c
    def displacement(self,raw):
        z=self.prep.transform(raw.to(next(self.warp.parameters()).dtype));small=self.c['max_displacement']*self.warp(z).double()*raw.new_tensor(self.prep.scale)
        result=torch.zeros_like(raw);result[:,self.prep.numeric]=small;return result
    def correction(self,raw):
        if self.c['arm']=='nonlinear':return self.teacher(raw+self.displacement(raw))-self.teacher(raw).detach()
        q=raw.detach().clone().requires_grad_(True);value=self.teacher(q)
        jac=torch.autograd.grad(value.sum(),q)[0].detach()
        return (jac*self.displacement(raw)).sum(1)
    def predict(self,x,parent):
        t.guard();x=np.asarray(x,float);p=np.asarray(parent,float).copy()
        if p.shape!=(len(x),2) or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Parent layout')
        self.warp.eval()
        # Tangent input derivatives require grad even in serving; teacher params frozen.
        with torch.enable_grad():
            for start in range(0,len(x),64):
                t.guard();q=torch.tensor(x[start:start+64],dtype=torch.float64)
                p[start:start+64,1]=np.maximum(p[start:start+64,1]+self.correction(q).detach().numpy(),1e-6)
        return p
    def save(self,path):torch.save(dict(prep=self.prep.__dict__,teacher_states=self.teacher.states,warp=self.warp.state_dict(),c=self.c),path)
    @classmethod
    def load(cls,path):
        t.guard();d=torch.load(path,map_location='cpu',weights_only=False);prep=t.Prep.__new__(t.Prep);prep.__dict__.update(d['prep']);teacher=t.Teacher(d['teacher_states'],prep.names)
        warp=Warp(prep.output_dim,len(prep.numeric),d['c']['width']);warp.load_state_dict(d['warp']);return cls(prep,teacher,warp,d['c'])
def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    t.guard(callback)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection XOR fixed setting')
    c={**DEFAULTS,**{k:v for k,v in config.items() if k in DEFAULTS}}
    if c['arm'] not in ('nonlinear','tangent'):raise ValueError('Arm')
    if selected_settings is not None and (any(c[k]!=selected_settings[k] for k in DEFAULTS) or not 0<=selected_settings['epochs']<=c['max_epochs']):raise ValueError('Refit recipe')
    x=np.asarray(x,float);y=np.asarray(y,float);parent=np.asarray(parent,float)
    if y.shape!=(len(x),2) or parent.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Fit layout')
    if len(config['fit_idx'])!=len(x) or len(config['query_idx'])!=len(query_x):raise ValueError('Stage sizes')
    if selection_y is not None and (np.asarray(selection_y).shape!=(len(query_x),2) or not np.isfinite(selection_y).all()):raise ValueError('Inner targets')
    teacher=t.Teacher.from_entries(config,list(names));prep=t.Prep(x,list(names));torch.manual_seed(int(seed));rng=np.random.default_rng(int(seed))
    warp=Warp(prep.output_dim,len(prep.numeric),c['width']);model=Model(prep,teacher,warp,c)
    # Both serving and fit origins must be bitwise supplied parent before updates.
    if not np.array_equal(model.predict(x,parent),parent) or not np.array_equal(model.predict(query_x,query_parent),query_parent):raise ValueError('Identity origin failed')
    optimizer=torch.optim.AdamW(warp.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    budget=c['max_epochs'] if selection_y is not None else int(selected_settings['epochs']);curves=[];best=float('inf');chosen=0;stale=0;state=copy.deepcopy(warp.state_dict())
    for epoch in range(budget+1):
        t.guard(callback);prediction=model.predict(x,parent);row=dict(epoch=epoch,fit_time_mae_min=float(np.abs(prediction[:,1]-y[:,1]).mean()))
        raw=torch.tensor(x,dtype=torch.float64)
        with torch.no_grad():row['displacement_standardized_rms']=float((model.displacement(raw)[:,prep.numeric]/raw.new_tensor(prep.scale)).square().mean().sqrt())
        if selection_y is not None:
            metric=float(np.abs(model.predict(query_x,query_parent)[:,1]-np.asarray(selection_y)[:,1]).mean());row['selection_time_mae_min']=metric
            if metric<best-1e-10:best=metric;chosen=epoch;state=copy.deepcopy(warp.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if epoch==budget or (selection_y is not None and stale>=c['patience']):break
        warp.train();order=rng.permutation(len(x))
        for start in range(0,len(x),c['batch_size']):
            t.guard(callback);rows=order[start:start+c['batch_size']];q=torch.tensor(x[rows],dtype=torch.float64)
            truth=q.new_tensor(y[rows,1]);base=q.new_tensor(parent[rows,1]);optimizer.zero_grad()
            loss=((base+model.correction(q)).clamp_min(1e-6)-truth).abs().mean()/float(y[:,1].mean());loss.backward();optimizer.step()
    if selection_y is not None:warp.load_state_dict(state)
    else:chosen=budget
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings={**c,'epochs':chosen},curves=curves,diagnostics=dict(exact_parent_origin=True,teacher_members=13,teacher_coefficient_mass=.4276785714285714,teacher_parameters_trainable=False,fit_rows=len(x),query_labels_in_fit=False,nominal_spout_displacement_zero=True,teacher_scope='fit-local13; not full19, no honestOOF claim',arm=c['arm']))
