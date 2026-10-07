from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
old='''    Xt=torch.tensor(X,device=device); Yt=enc(Y); Xq_t=torch.tensor(Xq,device=device)'''
new='''    # input standardisation (fit on training rows only) - critical for conditioning
    mu=X.mean(0,keepdims=True); sd=X.std(0,keepdims=True)+1e-9
    Xs=(X-mu)/sd; Xqs=(Xq-mu)/sd
    Xt=torch.tensor(Xs,dtype=torch.float32,device=device); Yt=enc(Y); Xq_t=torch.tensor(Xqs,dtype=torch.float32,device=device)'''
assert old in t
t=t.replace(old,new,1)
p.write_text(t,encoding="utf-8")
import ast; ast.parse(t); print("input standardisation added")