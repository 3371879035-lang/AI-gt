"""Independent implementation of source-reviewed column compression primitives."""
from common import ROOT,write,sha
source=ROOT/'column_compression_v32';source.mkdir(exist_ok=False)
old=(ROOT/'axial_context_v30/model.py').read_text()
header=old[:old.index('class RowAttention')]
net='''class Attention(nn.Module):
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

'''
pipeline=old[old.index('class Model:'):]
pipeline=pipeline.replace("row_attention_gradient_norm=grad('blocks.0.rows'),feature_attention_gradient_norm=grad('blocks.0.fields'),\n                thinking_gradient_norm=grad('thinking'),label_gradient_norm=grad('label')",
    "row_attention_gradient_norm=grad('icl_blocks'),feature_attention_gradient_norm=grad('row_blocks'),\n                column_gradient_norm=grad('columns'),inducing_gradient_norm=grad('columns.0.inducing'),\n                query_scaling_gradient_norm=grad('icl_blocks.0.gate'),label_gradient_norm=grad('column_label')")
text=header+net+pipeline
compile(text,'column_model.py','exec');(source/'model.py').write_text(text,encoding='utf8')
print(dict(source=str(source/'model.py'),sha256=sha(source/'model.py'),training_started=False))
