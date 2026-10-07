"""Derive a new standalone source without altering the in-use quantile source."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parent
src=ROOT/'monotone_quantile_pc.py';dest=ROOT/'ranked_quantile_pc.py'
if dest.exists():raise FileExistsError('New source already exists')
text=src.read_text('utf8');base_sha=hashlib.sha256(src.read_bytes()).hexdigest()
start=text.index('class Block(nn.Module):');stop=text.index('    def decode(self,z):',start)
body='''def fit_field_order(prep,x,target,ordering,seed):
    from sklearn.feature_selection import mutual_info_regression
    z=prep.transform(x);g=prep.n_bins+1
    numerical=z[:,:21*g].reshape(len(x),21,g)[:,:,0]
    category=z[:,21*g:].argmax(1)
    fields=np.c_[numerical,category]
    if ordering=='canonical':return list(range(22)),[0.]*22
    scores=mutual_info_regression(fields,np.asarray(target,float),
        discrete_features=np.r_[np.zeros(21,dtype=bool),True],n_neighbors=3,random_state=int(seed))
    if not np.isfinite(scores).all():raise FloatingPointError('Invalid fit-only field information')
    order=sorted(range(22),key=lambda i:(-float(scores[i]),i))
    return order,scores.tolist()


def attenuate(layer,scale):
    nn.init.kaiming_uniform_(layer.weight,a=np.sqrt(5))
    with torch.no_grad():layer.weight.mul_(scale)
    if layer.bias is not None:nn.init.zeros_(layer.bias)


class GatedToken(nn.Module):
    def __init__(self,d,w):
        super().__init__();self.value=nn.Linear(d,w);self.gate=nn.Linear(d,w)
    def forward(self,x):return self.value(x)*self.gate(x).tanh()


class Block(nn.Module):
    def __init__(self,c):
        super().__init__();w=c['width'];self.n1=nn.LayerNorm(w);self.n2=nn.LayerNorm(w)
        self.masked=c['mask'];self.heads=c['heads'];self.dropout=c['dropout']
        self.qkv=nn.Linear(w,3*w);self.out=nn.Linear(w,w);self.ff=nn.Linear(w,2*w)
        for layer in (self.qkv,self.out,self.ff):attenuate(layer,c['init_scale'])
    def forward(self,t):
        x=self.n1(t);b,n,w=x.shape
        q,k,v=self.qkv(x).chunk(3,-1)
        q,k,v=[a.reshape(b,n,self.heads,w//self.heads).transpose(1,2) for a in (q,k,v)]
        scores=q@k.transpose(-1,-2)/np.sqrt(w//self.heads)
        if self.masked:
            forbidden=torch.triu(torch.ones((n,n),dtype=torch.bool,device=x.device),diagonal=1)
            scores=scores.masked_fill(forbidden,float('-inf'))
        attention=nn.functional.softmax(scores,-1)
        attention=nn.functional.dropout(attention,p=self.dropout,training=self.training)
        mixed=(attention@v).transpose(1,2).reshape(b,n,w)
        t=t+nn.functional.dropout(self.out(mixed),p=self.dropout,training=self.training)
        value,gate=self.ff(self.n2(t)).chunk(2,-1)
        return t+nn.functional.dropout(value*gate.tanh(),p=self.dropout,training=self.training)


class QuantileNet(nn.Module):
    def __init__(self,d,c):
        super().__init__();self.c=c;g=c['n_bins']+1;w=c['width'];self.g=g
        self.maps=nn.ModuleList([GatedToken(g,w) for _ in range(21)])
        self.cat=GatedToken(d-21*g,w)
        self.register_buffer('field_order',torch.tensor(c['field_order'],dtype=torch.long))
        self.blocks=nn.ModuleList([Block(c) for _ in range(c['layers'])]);self.norm=nn.LayerNorm(w)
        self.pool=nn.Parameter(torch.full((22,),1/22))
        self.head=nn.Linear(w,9);self.decoder_hidden=nn.Linear(w,16);self.decoder_head=nn.Linear(16,9)
        for layer in (self.head,self.decoder_head):
            nn.init.zeros_(layer.weight)
            with torch.no_grad():layer.bias.copy_(torch.tensor(c['initial_raw'],dtype=torch.float32))
    def representation(self,x):
        tokens=torch.stack([m(x[:,i*self.g:(i+1)*self.g]) for i,m in enumerate(self.maps)]+[self.cat(x[:,21*self.g:])],1)
        tokens=tokens[:,self.field_order]
        for block in self.blocks:tokens=block(tokens)
        return self.norm(torch.einsum('bfw,f->bw',tokens,self.pool))
'''
text=text[:start]+body+text[stop:]
text=text.replace("DEFAULTS=dict(backbone='attention',objective='quantiles',origin='direct',steps=3,", "DEFAULTS=dict(backbone='attention',objective='quantiles',origin='direct',steps=3,\n    mask=True,ordering='mutual_information',init_scale=.1,")
text=text.replace("if c['backbone'] not in ('attention','mlp')", "if c['mask'] not in (True,False) or c['ordering'] not in ('mutual_information','canonical') or c['init_scale']!=.1:raise ValueError('Unknown ordered-attention mechanism')\n    if c['backbone'] not in ('attention',)")
text=text.replace('center=float(np.median(target));scale=max(float(target.std()),1e-4)', "center=0. if c['origin']=='residual' else float(np.median(target));scale=max(float(target.std()),1e-4)")
text=text.replace("nc={**c,'initial_raw':initial_raw((target-center)/scale)}", "field_order,information=fit_field_order(prep,x,target,c['ordering'],seed)\n    raw=initial_raw((target-center)/scale)\n    if c['origin']=='residual':raw[0]=0. # iteration0 exact parent; tails retain positive gaps\n    nc={**c,'initial_raw':raw,'field_order':field_order,'fit_field_information':information}")
text=text.replace("if epoch:row['training_dropout_composite_loss']=float(np.mean(losses))", "if epoch:row['training_dropout_composite_loss']=float(np.mean(losses))\n        if epoch==0:row.update(fit_field_order=field_order,fit_field_information=information,field_order_not_sample_time=True)")
text=text.replace("'full_paper_Dream_RSI_RRSI':False}", "'full_paper_Dream_RSI_RRSI':False,'full_ExcelFormer':False,\n        'fit_local_information_order':c['ordering']=='mutual_information','semi_permeable_feature_attention':c['mask'],\n        'nominal_spout_token':True,'no_synthetic_augmentation_or_external_weights':True}")
docend=text.index('"""',3)+3
text='''"""Fit-ranked semi-permeable feature Attention with joint quantile PC.

Architecture ideas from the author's ExcelFormer source: gated tokens/feedforward,
small Attention initialization and triangular feature mixing. Custom fit-only MI
ordering, nominal category token, learned token pooling and ordered quantile/PC
readout. No augmentation, external weights, row chronology or full-paper claim.
"""'''+text[docend:]
compile(text,str(dest),'exec');dest.write_text(text,encoding='utf8')
(ROOT/'RANKED_SOURCE_DERIVATION.json').write_text(json.dumps(dict(base_source_sha256=base_sha,
    base_file=src.name,new_file=dest.name,base_modified=False,
    changes=['Gatedtokens/FF','attenuated attention initialization','fit-only MI field order','triangular numeric/category attention','learned token pooling','zero-residual median initialization'],
    author_source='https://raw.githubusercontent.com/WhatAShot/ExcelFormer/main/bin/excel_former.py'),indent=2)+'\n','utf8')
print(json.dumps(dict(new_file=dest.name,base_modified=False)))
