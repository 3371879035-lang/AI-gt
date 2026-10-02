"""Build a distinct feature-topology model; provenance-bound utility reuse only."""
from common import ROOT, sha, write

old = ROOT/'arithmetic_attention_v33/model.py'
dest = ROOT/'relation_graph_v34'
if dest.exists():raise FileExistsError('Do not overwrite a prepared implementation')
dest.mkdir()
s=old.read_text(encoding='utf8')
prefix=s[:s.index('def sparse_weights')]
prefix=prefix.replace('Independent sparse additive/log-exponential feature interactions','Independent shared feature topology and adaptive bilinear edge interactions')
graph=r'''
def allowed_edges(n=23):
    a=~torch.eye(n,dtype=torch.bool)
    a[:,0]=False
    return a

def topology_from_score(score,bias,learned=True):
    allowed=allowed_edges(score.shape[-1]).to(score.device)[None]
    probs=(score+bias).sigmoid()*allowed
    hard=((probs>.5)&allowed).to(score.dtype)
    empty=hard.sum(-1)==0
    pick=score.masked_fill(~allowed,-torch.inf).argmax(-1)
    fallback=torch.zeros_like(hard).scatter_(-1,pick[...,None],empty[...,None].to(score.dtype))
    hard=hard+fallback
    # Hard forward; explicitly declared sigmoid surrogate derivative.
    adj=hard+(probs-probs.detach()) if learned else hard.detach()
    return adj,empty

def graph_weights(scores,adj):
    allowed=allowed_edges(scores.shape[-1]).to(scores.device)[None,None]
    # Author-style finite mask for learned topology, strict structural pruning.
    logits=(scores+(1-adj[None])*(-10000)).masked_fill(~allowed,-torch.inf)
    return logits.softmax(-1)

class GraphAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=nn.Linear(32,32);self.value=nn.Linear(32,32);self.out=nn.Linear(32,32)
        self.relation=nn.Parameter(torch.ones(4,8))
        self.col_head=nn.Parameter(torch.randn(4,23,10)*.1)
        self.col_tail=nn.Parameter(torch.randn(4,23,10)*.1)
        self.topology_bias=nn.Parameter(torch.zeros(()))
        with torch.no_grad():
            a,e=topology_from_score(self.column_score(),self.topology_bias,False)
        self.register_buffer('initial_adjacency',a)
        self.register_buffer('initial_empty',e)
    def column_score(self):
        h=torch.nn.functional.normalize(self.col_head,dim=-1)
        t=torch.nn.functional.normalize(self.col_tail,dim=-1)
        return h@t.transpose(-1,-2)
    def adjacency(self,mechanism):
        if mechanism.startswith('unmasked'):
            return allowed_edges()[None].expand(4,-1,-1).to(self.col_head.dtype),torch.zeros(4,23,dtype=torch.bool)
        if mechanism=='frozen_graph':
            return self.initial_adjacency,self.initial_empty
        return topology_from_score(self.column_score(),self.topology_bias,True)
    def forward(self,x,mechanism):
        def heads(t):return t.reshape(len(x),23,4,8).transpose(1,2)
        q=heads(self.weight(x));v=heads(self.value(x))
        relation=torch.ones_like(self.relation) if mechanism=='learned_fixed_relation' else self.relation
        scores=(q*relation[None,:,None])@q.transpose(-1,-2)/np.sqrt(8)
        adj,empty=self.adjacency(mechanism);weights=graph_weights(scores,adj)
        value=(weights@v).transpose(1,2).reshape(len(x),23,32)
        illegal=torch.where(adj[None].detach()<.5,weights.detach(),0.)
        d=dict(graph_density=float(adj.detach().mean()),backoff_fraction=float(empty.float().mean()),
            graph_edge_changes=int((adj.detach()!=self.initial_adjacency).sum()),
            topology_sha256=hashlib.sha256(adj.detach().cpu().numpy().tobytes()).hexdigest(),
            attention_entropy=float(-(weights.detach()*weights.detach().clamp_min(1e-12).log()).sum(-1).mean()),
            closed_edge_mass_max=float(illegal.max()),max_abs_edge_score=float(scores.detach().abs().max()))
        return self.out(value),d

class Block(nn.Module):
    def __init__(self):
        super().__init__();self.norm=nn.LayerNorm(32);self.attention=GraphAttention()
        self.ff_norm=nn.LayerNorm(32);self.ff=nn.Sequential(nn.Linear(32,64),nn.GELU(),nn.Linear(64,32))
    def forward(self,x,mechanism):
        a,d=self.attention(self.norm(x),mechanism)
        h=x+a
        return h+self.ff(self.ff_norm(h)),d

class Net(nn.Module):
    def __init__(self,categories,outputs):
        super().__init__()
        self.numeric_weight=nn.Parameter(torch.randn(21,32)*.1)
        self.numeric_bias=nn.Parameter(torch.randn(21,32)*.02)
        self.category=nn.Linear(categories+1,32);self.decoder=nn.Linear(32,1)
        self.cls=nn.Parameter(torch.randn(1,1,32)*.1)
        self.blocks=nn.ModuleList([Block() for _ in range(2)])
        self.head=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,64),nn.GELU(),nn.Linear(64,outputs))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def configure(self,mechanism):
        for block in self.blocks:
            learn=mechanism.startswith('learned')
            for p in (block.attention.col_head,block.attention.col_tail,block.attention.topology_bias):p.requires_grad_(learn)
            block.attention.relation.requires_grad_(mechanism!='learned_fixed_relation')
    def forward(self,z,cat,mechanism):
        h=z[:,:,None]*self.numeric_weight[None]+self.numeric_bias[None]
        initial=h;target=z[:,:,None]
        before=.5*(self.decoder(h)-target).square().sum(-1)
        aux=(self.decoder(h)-target).square().mean()
        if mechanism.endswith('_pc'):
            with torch.enable_grad():
                if not h.requires_grad:h=h.detach().requires_grad_(True)
                eta=.2/(1+self.decoder.weight.detach().square().sum())
                for _ in range(2):
                    h=h-eta*torch.autograd.grad(.5*(self.decoder(h)-target).square().sum(),h,create_graph=self.training)[0]
        after=.5*(self.decoder(h)-target).square().sum(-1)
        h=torch.cat([self.cls.expand(len(h),-1,-1),h,self.category(cat)[:,None]],1)
        ds=[]
        for b in self.blocks:h,d=b(h,mechanism);ds.append(d)
        readout=h[:,1:].mean(1) if mechanism=='unmasked_mean' else h[:,0]
        diag=dict(energy_before=float(before.detach().mean()),energy_after=float(after.detach().mean()),
            PC_movement=float((h.new_tensor(0.) if not mechanism.endswith('_pc') else (initial.detach()*0).sum()).detach()))
        # Record numeric PC state movement before graph blocks using energy input.
        # Exact RMS is stored independently below.
        diag.update(attention_entropy=float(np.mean([d['attention_entropy'] for d in ds])),
            graph_density=float(np.mean([d['graph_density'] for d in ds])),
            backoff_fraction=float(np.mean([d['backoff_fraction'] for d in ds])),
            graph_edge_changes=sum(d['graph_edge_changes'] for d in ds),
            closed_edge_mass_max=max(d['closed_edge_mass_max'] for d in ds),
            max_abs_edge_score=max(d['max_abs_edge_score'] for d in ds),
            topology_sha256=hashlib.sha256(''.join(d['topology_sha256'] for d in ds).encode()).hexdigest())
        return self.head(readout),aux,diag

def recommended_configs():
    modes=('unmasked_mean','unmasked_readout','frozen_graph','learned_fixed_relation','learned_graph','learned_graph_pc')
    return [dict(id=f'F_{origin}_{m}',method='relation_graph',line='relation_graph',origin=origin,
        mechanism=m,max_steps=120,checkpoints=[0,20,40,80,120],lr=.001,weight_decay=.0001,auxiliary_weight=.01)
        for origin in ('time','direct') for m in modes]

'''
# Preserve the checked preprocessing, target units, parent offset and selection
# protocol, while replacing the actual learned function and diagnostics.
tail=s[s.index('class Model:'):]
tail=tail.replace("self.net=Net(len(self.pre.categories),target.shape[1])","self.net=Net(len(self.pre.categories),target.shape[1]);self.net.configure(c['mechanism'])")
tail=tail.replace("prompt_RMS_movement=float((self.net.blocks[0].second.prompt.detach()-initial['blocks.0.second.prompt']).square().mean().sqrt())",
    "topology_RMS_movement=float((self.net.blocks[0].attention.col_head.detach()-initial['blocks.0.attention.col_head']).square().mean().sqrt()),\n                relation_RMS_movement=float((self.net.blocks[0].attention.relation.detach()-initial['blocks.0.attention.relation']).square().mean().sqrt())")
tail=tail.replace("second_stream_gradient_norm=grad('blocks.0.second'),\n                prompt_gradient_norm=grad('blocks.0.second.prompt')",
    "topology_gradient_norm=grad(('blocks.0.attention.col_head','blocks.0.attention.col_tail','blocks.0.attention.topology_bias')),\n                relation_gradient_norm=grad('blocks.0.attention.relation'),readout_gradient_norm=grad('cls')")
if '.second' in tail or 'prompt_gradient' in tail:raise ValueError('Old neural mechanism references retained')
# Correct PC RMS before h is overwritten by concatenation/graph processing.
graph=graph.replace("after=.5*(self.decoder(h)-target).square().sum(-1)\n        h=torch.cat", "after=.5*(self.decoder(h)-target).square().sum(-1)\n        movement=float((h-initial).detach().square().mean().sqrt())\n        h=torch.cat")
graph=graph.replace("PC_movement=float((h.new_tensor(0.) if not mechanism.endswith('_pc') else (initial.detach()*0).sum()).detach())","PC_movement=movement")
graph=graph.replace("        # Record numeric PC state movement before graph blocks using energy input.\n        # Exact RMS is stored independently below.\n","")
(dest/'model.py').write_text(prefix+graph+tail,encoding='utf8')
write(dest/'UTILITY_PROVENANCE.json',dict(source=str(old),source_sha256=sha(old),
    reused='FIT preprocessing/state hash/target units/OOF output offset/selection protocol utilities; no old model weights.',
    replaced='Shared topology, adaptive symmetric bilinear edges, dedicated readout and graph diagnostics.'))
print(dict(model_written=True,path=str(dest/'model.py'),sha256=sha(dest/'model.py'),frozen=False,training_started=False))
