#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
cat > ftt_full.py <<'PYEOF'
"""Full-train FT-Transformer -> TEST predictions (both targets), same protocol as OOF: seeds 11,22 x 300 epochs."""
import os,sys,csv,time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(int(os.environ.get('TORCH_THREADS','8')))
D=Path('/root/autodl-tmp/kit/data')
def load(feat_csv,samp_csv,with_y):
    with open(feat_csv,encoding='utf-8-sig',newline='') as fh:
        r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
    ids=[x[0] for x in rows]; A=np.array([[float(v) for v in x[1:]] for x in rows])
    with open(samp_csv,encoding='utf-8-sig',newline='') as fh:
        S=list(csv.DictReader(fh))
    S={s['sample_id']:s for s in S}
    assert all(i in S for i in ids), "id mismatch"
    A=np.hstack([A,np.array([[float(S[i]['spout_no'])] for i in ids])])
    Y=None
    if with_y: Y=np.array([[float(S[i]['tap_iron']),float(S[i]['tap_time_len'])] for i in ids])
    return A,Y,ids
X,Y,ids=load(D/'train_features.csv',D/'train_samples.csv',True)
XE,_,idsE=load(D/'test_features.csv',D/'test_samples.csv',False)
print("train",X.shape,"test",XE.shape,flush=True)
MU=X.mean(0); SD=X.std(0)+1e-9
class FTT(nn.Module):
    def __init__(s,nf,d=64,heads=4,layers=3):
        super().__init__()
        s.tok=nn.Linear(1,d); s.pos=nn.Parameter(torch.randn(nf,d)*0.02)
        s.cls=nn.Parameter(torch.randn(1,1,d)*0.02)
        enc=nn.TransformerEncoderLayer(d,heads,2*d,batch_first=True,dropout=0.1,activation='gelu')
        s.tr=nn.TransformerEncoder(enc,layers); s.head=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,2))
    def forward(s,x):
        h=s.tok(x.unsqueeze(-1))+s.pos.unsqueeze(0)
        h=torch.cat([s.cls.expand(x.shape[0],-1,-1),h],1)
        o=s.tr(h); return s.head(o[:,0])
def fit(seed,epochs=300):
    torch.manual_seed(seed); m=FTT(X.shape[1]).to('cuda')
    opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
    Xt=torch.tensor((X-MU)/SD,dtype=torch.float32,device='cuda'); Yt=torch.tensor(Y,dtype=torch.float32,device='cuda')
    mu=Yt.mean(0,keepdim=True); sd=Yt.std(0,keepdim=True)+1e-6; Yn=(Yt-mu)/sd
    for ep in range(epochs):
        p=torch.randperm(len(Xt),device='cuda')
        for i in range(0,len(p),128):
            j=p[i:i+128]; loss=(m(Xt[j])-Yn[j]).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        o=(m(torch.tensor((XE-MU)/SD,dtype=torch.float32,device='cuda'))*sd+mu).cpu().numpy()
    return o
t0=time.time()
P=np.mean([fit(sd) for sd in (11,22)],0)
np.save('fttfull_pred.npy',P)
print("DONE %.0fs  iron mean %.4f  time mean %.4f"%(time.time()-t0,P[:,0].mean(),P[:,1].mean()),flush=True)
PYEOF
$PY -c "import ast;ast.parse(open('ftt_full.py').read());print('syntax OK')"
OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 setsid nohup $PY -u ftt_full.py > nf_ftt_full.log 2>&1 < /dev/null &
sleep 5
echo "full-train run: $(pgrep -fc 'ftt_full.py') pid=$(pgrep -f 'ftt_full.py'|head -1)"
head -3 nf_ftt_full.log
echo
echo "=== 已存OOF预测 ==="
ls -l fttsv_*.npy 2>/dev/null
echo "=== 日志 ==="
for f in nf_ftt_save.log nf_ftt_f1.log nf_ftt_f2.log; do echo "-- $f: $(cat $f 2>/dev/null | tr '\n' ' ')"; done