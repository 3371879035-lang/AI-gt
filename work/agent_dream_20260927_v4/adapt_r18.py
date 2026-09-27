"""New immutable source version: continuous local leaves in learned split coordinates."""
from pathlib import Path
H=Path(__file__).resolve().parent;old=H.parent/'structural_dream_20260927_r17_roots'
new=H.parent/'structural_dream_20260927_r18_local_leaves'
if (new/'neural.py').exists():raise FileExistsError('Do not overwrite a source version')
t=(old/'neural.py').read_text(encoding='utf-8')
t=t.replace("shared=True, degree=2,", "shared=True, degree=2, leaf_affine=False,")
t=t.replace("if type(p['shared']) is not bool or p['degree'] not in (1,2):", "if type(p['shared']) is not bool or type(p['leaf_affine']) is not bool or p['degree'] not in (1,2):")
anchor="            self.leaves=nn.Parameter(torch.zeros(groups,p['trees'],2**p['depth'],outputs))"
assert anchor in t
t=t.replace(anchor,anchor+"\n            if p['leaf_affine']:\n                self.slopes=nn.Parameter(torch.zeros(groups,p['trees'],2**p['depth'],p['depth'],outputs))")
anchor="            correction=raw[:,0,:] if p['shared'] else raw[:,:,0]"
extra="""            if p['leaf_affine']:
                direction=self.directions/self.directions.norm(dim=-1,keepdim=True).clamp_min(1e-6)
                coords=torch.einsum('bf,gtdf->bgtd',x,direction)
                local=torch.einsum('bgtd,gtndo->bgtno',coords,self.slopes)
                raw=raw+(self.routes(x)[...,None]*local).sum((2,3))/(p['trees']**.5)
"""
assert anchor in t;t=t.replace(anchor,extra+anchor)
(new/'neural.py').write_text(t,encoding='utf-8')
(new/'research.py').write_bytes((old/'research.py').read_bytes())
print('Created separate R18 source; original R17 unchanged')
