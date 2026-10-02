"""Scratch-trained alternating feature/row context, with masked labels and thinking rows."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import copy,hashlib
import numpy as np
import torch
from torch import nn
from common import metric
torch.set_num_threads(1)
DTYPE=torch.float32

def state_hash(state):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()

class Preprocessor:
    def fit(self,x):
        a=np.asarray(x,float)
        if a.ndim!=2 or a.shape[1]!=24 or not np.isfinite(a[:,:22]).all():raise ValueError('Official raw22')
        self.center=a[:,:21].mean(0);self.scale=np.maximum(a[:,:21].std(0),1e-8)
        self.categories=np.unique(a[:,21]);return self
    def transform(self,x):
        a=np.asarray(x,float)
        if a.ndim!=2 or a.shape[1]!=24 or not np.isfinite(a[:,:22]).all():raise ValueError('Official raw22')
        z=torch.tensor((a[:,:21]-self.center)/self.scale,dtype=DTYPE).reshape(-1,7,3)
        codes=np.full(len(a),len(self.categories),dtype=int)
        for i,c in enumerate(self.categories):codes[a[:,21]==c]=i
        cat=torch.nn.functional.one_hot(torch.tensor(codes),len(self.categories)+1).to(DTYPE)
        return z,cat
    def digest(self):return hashlib.sha256(self.center.tobytes()+self.scale.tobytes()+self.categories.tobytes()).hexdigest()

class Attention(nn.Module):
    def __init__(self,dim,heads=4):
        super().__init__();self.dim,self.heads=dim,heads;self.q=nn.Linear(dim,dim);self.k=nn.Linear(dim,dim);self.v=nn.Linear(dim,dim);self.out=nn.Linear(dim,dim)
        self.norm=nn.LayerNorm(dim);self.ff_norm=nn.LayerNorm(dim);self.ff=nn.Sequential(nn.Linear(dim,2*dim),nn.GELU(),nn.Linear(2*dim,dim))
        self.base=nn.Sequential(nn.Linear(1,64),nn.GELU(),nn.Linear(64,dim))
        self.gate=nn.Sequential(nn.Linear(dim//heads,64),nn.GELU(),nn.Linear(64,dim//heads))
        nn.init.zeros_(self.base[-1].weight);nn.init.ones_(self.base[-1].bias)
        nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)
    def forward(self,query,memory,scaling='plain'):
        q,k,v=self.q(self.norm(query)),self.k(self.norm(memory)),self.v(self.norm(memory))
        def split(z):return z.reshape(z.shape[0],z.shape[1],self.heads,self.dim//self.heads).transpose(1,2)
        q,k,v=split(q),split(k),split(v)
        if scaling!='plain':
            logn=q.new_tensor(np.log(max(1,memory.shape[1]))).reshape(1,1)
            factor=self.base(logn).reshape(1,self.heads,1,self.dim//self.heads)
            if scaling=='query':factor=factor*(1+torch.tanh(self.gate(q)))
            q=q*factor
        probability=(q@k.transpose(-1,-2)/np.sqrt(self.dim//self.heads)).softmax(-1)
        value=(probability@v).transpose(1,2).reshape(query.shape)
        result=query+self.out(value);result=result+self.ff(self.ff_norm(result))
        entropy=float(-(probability*probability.clamp_min(1e-12).log()).sum(-1).detach().mean())
        return result,entropy

class Column(nn.Module):
    def __init__(self):
        super().__init__();self.inducing=nn.Parameter(torch.randn(8,32)*.02);self.aggregate=Attention(32);self.broadcast=Attention(32)
    def forward(self,memory,query,scaling):
        # Column axes are independent batch dimensions. Aggregation never reads queries.
        m,q=memory.transpose(0,1),query.transpose(0,1)
        h,e=self.aggregate(self.inducing[None].expand(m.shape[0],-1,-1),m,scaling)
        updated_m,_=self.broadcast(m,h);updated_q,_=self.broadcast(q,h)
        return updated_m.transpose(0,1),updated_q.transpose(0,1),e,float(h.detach().square().mean().sqrt())

class Net(nn.Module):
    def __init__(self,categories,outputs):
        super().__init__();self.numeric=nn.Linear(3,32);self.category=nn.Linear(categories+1,32)
        self.field=nn.Parameter(torch.randn(22,32)*.02);self.column_label=nn.Linear(outputs,32);self.icl_label=nn.Linear(outputs,64)
        self.decoder=nn.Linear(32,3);self.columns=nn.ModuleList([Column() for _ in range(2)])
        self.CLS=nn.Parameter(torch.randn(2,32)*.02);self.row_blocks=nn.ModuleList([Attention(32) for _ in range(2)])
        self.row_norm=nn.LayerNorm(32);self.icl_blocks=nn.ModuleList([Attention(64) for _ in range(2)])
        self.head=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,128),nn.GELU(),nn.Linear(128,outputs))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def groups(self,z):
        values=z.reshape(len(z),21);indices=torch.arange(21)
        return torch.stack([values[:,(indices+shift)%21] for shift in (0,1,3)],-1)
    def tokens(self,z,cat,pc):
        grouped=self.groups(z);h=self.numeric(grouped)+self.field[:21]
        before=.5*(self.decoder(h)-grouped).square().sum(-1);aux=(self.decoder(h)-grouped).square().mean();initial=h
        if pc:
            with torch.enable_grad():
                if not h.requires_grad:h=h.detach().requires_grad_(True)
                eta=.2/(1+self.decoder.weight.detach().square().sum())
                for _ in range(2):
                    h=h-eta*torch.autograd.grad(.5*(self.decoder(h)-grouped).square().sum(),h,create_graph=self.training)[0]
        after=.5*(self.decoder(h)-grouped).square().sum(-1)
        return torch.cat([h,(self.category(cat)+self.field[21])[:,None]],1),aux,dict(
            energy_before=float(before.detach().mean()),energy_after=float(after.detach().mean()),PC_movement=float((h-initial).detach().square().mean().sqrt()))
    def compress(self,cells):
        h=torch.cat([self.CLS[None].expand(len(cells),-1,-1),cells],1)
        for block in self.row_blocks:h,_=block(h,h)
        return self.row_norm(h[:,:2]).reshape(len(cells),64)
    def forward(self,qz,qcat,sz,scat,sy,mechanism):
        pc=mechanism.endswith('_pc');scaling='query' if mechanism.startswith('query_scaling') else ('length' if mechanism=='length_scaling' else 'plain')
        m,ma,_=self.tokens(sz,scat,pc);q,qa,diag=self.tokens(qz,qcat,pc)
        m=m+self.column_label(sy.detach())[:,None,:];column_energy=0.;entropy=[]
        if mechanism!='row_only':
            for block in self.columns:m,q,e,column_energy=block(m,q,scaling);entropy.append(e)
        m=self.compress(m)+self.icl_label(sy.detach());q=self.compress(q)
        for block in self.icl_blocks:
            # Both use the previous SUPPORT states. Query results never become support keys.
            old_m=m;m,me=block(old_m[None],old_m[None],scaling);q,qe=block(q[None],old_m[None],scaling)
            m,q=m[0],q[0];entropy.append(qe)
        diag.update(context_entropy=float(np.mean(entropy)),column_state_RMS=column_energy,thinking_rows=0,thinking_state_movement=0.)
        return self.head(q),.5*(qa+ma),diag

def recommended_configs():
    return [dict(id=f'C_{origin}_{mechanism}',method='column_compression',origin=origin,mechanism=mechanism,
        max_steps=320,checkpoints=[0,80,160,320],lr=.001,weight_decay=.0001,auxiliary_weight=.01,
        context_size=96,query_batch=32,evaluation_panels=2,line='column_compression')
        for origin in ('time','direct') for mechanism in ('row_only','induced_column','length_scaling','query_scaling','query_scaling_pc')]

class Model:
    def __init__(self,config):self.config=dict(config)
    def bind_ids(self,fit_ids,query_ids):
        f,q=np.asarray(fit_ids).copy(),np.asarray(query_ids).copy()
        if len(set(f.tolist()))!=len(f) or len(set(q.tolist()))!=len(q) or set(f.tolist())&set(q.tolist()):raise ValueError('Actual roles')
        self.fit_ids,self.query_ids=f,q
    def decode(self,x,value):
        if self.config['origin']=='time':
            p=np.asarray(x,float)[:,22:24].copy()
            if not np.isfinite(p).all() or (p<=0).any():raise ValueError('Legal parent')
            p[:,1]=np.maximum(p[:,1]+value[:,0]*self.unit[1],1e-6);return p
        return np.maximum(self.baseline+value*self.unit,1e-6)
    def episode(self,q,s):
        return self.net(self.memory_z[q],self.memory_cat[q],self.memory_z[s],self.memory_cat[s],self.memory_target[s],self.config['mechanism'])
    def panel_indices(self,excluded=()):
        excluded=set(np.asarray(excluded).tolist());panels=[]
        for order in self.panel_orders:
            selected=[i for i in order if self.memory_ids[i] not in excluded][:self.config['context_size']]
            if not selected:raise ValueError('No lawful support')
            panels.append(torch.tensor(selected,dtype=torch.long))
        return panels
    def raw_query(self,x,excluded=()):
        z,cat=self.pre.transform(x);outputs=[]
        for indices in self.panel_indices(excluded):
            chunks=[]
            for start in range(0,len(x),64):
                chunks.append(self.net(z[start:start+64],cat[start:start+64],self.memory_z[indices],self.memory_cat[indices],self.memory_target[indices],self.config['mechanism'])[0])
            outputs.append(torch.cat(chunks))
        return torch.stack(outputs).mean(0)
    def fit_values(self):
        values=[]
        for start in range(0,len(self.memory_ids),64):
            stop=min(start+64,len(self.memory_ids))
            values.append(self.raw_query(self.memory_x[start:stop],self.memory_ids[start:stop]))
        return torch.cat(values)
    def predict(self,x):
        self.net.eval()
        with torch.no_grad():v=self.raw_query(x).detach().numpy()
        return self.decode(x,v)
    def fit(self,x,y,selection=None,fixed=None,seed=20261002):
        x,y=np.asarray(x,float),np.asarray(y,float)
        if not hasattr(self,'fit_ids') or len(self.fit_ids)!=len(x):raise ValueError('IDs required')
        if x.shape!=(len(y),24) or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any() or len(x)<6:raise ValueError('FIT')
        torch.manual_seed(seed);c=self.config;self.pre=Preprocessor().fit(x);self.unit=y.mean(0);self.baseline=np.median(y,axis=0)
        target=(y[:,1:2]-x[:,23:24])/self.unit[1] if c['origin']=='time' else (y-self.baseline)/self.unit
        labels=(y[:,1:2]-self.baseline[1])/self.unit[1] if c['origin']=='time' else (y-self.baseline)/self.unit
        if not np.isfinite(target).all():raise ValueError('Legal own FIT OOF offset')
        order=np.argsort(self.fit_ids,kind='stable');self.memory_ids=self.fit_ids[order];self.memory_x=x[order].copy();self.memory_y=y[order].copy()
        self.memory_z,self.memory_cat=self.pre.transform(self.memory_x)
        self.memory_target=torch.tensor(labels[order],dtype=DTYPE);ty=torch.tensor(target[order],dtype=DTYPE)
        self.net=Net(len(self.pre.categories),target.shape[1]);rng=np.random.default_rng(seed+91)
        self.panel_orders=[rng.permutation(len(x)) for _ in range(c['evaluation_panels'])]
        initial={n:v.detach().clone() for n,v in self.net.state_dict().items()};self.initial_parameter_sha256=state_hash(initial)
        budget=c['max_steps'] if fixed is None else int(fixed)
        if not 0<=budget<=c['max_steps']:raise ValueError('Frozen epoch')
        checkpoints=set(c['checkpoints']) if fixed is None else {0,budget}
        events=[];curves=[];best=-float('inf');chosen=0;selected=initial
        def record(step):
            nonlocal best,chosen,selected
            self.net.eval()
            with torch.no_grad():values=self.fit_values().detach().numpy()
            p=self.decode(self.memory_x,values)
            q=np.arange(min(c['query_batch'],len(x)//3));s=np.arange(len(q),min(len(x),len(q)+c['context_size']))
            with torch.no_grad():_,aux,diag=self.episode(q,s)
            row=dict(step=step,training=metric(self.memory_y,p),auxiliary=float(aux.detach()),**diag,
                initial_parameter_sha256=self.initial_parameter_sha256,actual_parameter_sha256=state_hash(self.net.state_dict()),
                preprocessing_sha256=self.pre.digest(),FIT_support_queries_disjoint=True,query_labels_masked=True,
                FIT_metric_context_excludes_whole_diagnostic_query_chunk=True,floor_fraction=float(np.mean(p<=1e-6)))
            if fixed is None and selection is not None:
                row['selection']=metric(np.asarray(selection[1]),self.predict(selection[0]));score=row['selection']['score']
            else:score=step
            curves.append(row)
            if score>best:best=score;chosen=step;selected={n:v.detach().clone() for n,v in self.net.state_dict().items()}
        record(0);opt=torch.optim.AdamW(self.net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
        for step in range(1,budget+1):
            order=rng.permutation(len(x));count=min(c['query_batch'],len(x)//3)
            q,s=order[:count],order[count:count+c['context_size']]
            if set(self.memory_ids[q])&set(self.memory_ids[s]):raise ValueError('Self/query support label')
            self.net.train();opt.zero_grad(set_to_none=True);value,aux,diag=self.episode(q,s)
            mae=(value-ty[q]).abs().mean();loss=mae+c['auxiliary_weight']*aux
            if not torch.isfinite(loss):raise ValueError('Nonfinite FIT objective')
            loss.backward()
            def grad(prefix):
                a=[p.grad.flatten() for n,p in self.net.named_parameters() if n.startswith(prefix) and p.grad is not None]
                return float(torch.cat(a).norm()) if a else 0.
            events.append(dict(step=step,FIT_only=True,query_rows=count,support_rows=len(s),support_queries_disjoint=True,
                query_ID_sha256=hashlib.sha256(self.memory_ids[q].tobytes()).hexdigest(),support_ID_sha256=hashlib.sha256(self.memory_ids[s].tobytes()).hexdigest(),
                FIT_loss=float(loss.detach()),FIT_MAE=float(mae.detach()),auxiliary=float(aux.detach()),
                row_attention_gradient_norm=grad('icl_blocks'),feature_attention_gradient_norm=grad('row_blocks'),
                column_gradient_norm=grad('columns'),inducing_gradient_norm=grad('columns.0.inducing'),
                query_scaling_gradient_norm=grad('icl_blocks.0.gate'),label_gradient_norm=grad('column_label'),**diag))
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.net.parameters()):raise ValueError('Gradient')
            nn.utils.clip_grad_norm_(self.net.parameters(),2.);opt.step()
            if step in checkpoints or step==budget:record(step)
        self.net.load_state_dict(selected);self.net.eval();self.steps=chosen
        return dict(steps=chosen,parameters=sum(p.numel() for p in self.net.parameters()),curves=curves,stage_events=events)

def create(config):return Model(config)
