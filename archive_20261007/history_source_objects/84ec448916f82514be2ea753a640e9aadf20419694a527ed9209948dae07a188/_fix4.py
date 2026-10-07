from pathlib import Path
p=Path(r"Z:\GPU_KIT\dreamed_structs.py"); t=p.read_text(encoding="utf-8")
old="""def feats(p):
    with open(p,encoding='utf-8-sig',newline='') as fh:
        r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
    return np.array([[float(v) for v in x[1:]] for x in rows],dtype=np.float32)"""
new="""def feats(p, spout_from=None):
    with open(p,encoding='utf-8-sig',newline='') as fh:
        r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
    A=np.array([[float(v) for v in x[1:]] for x in rows],dtype=np.float32)
    if spout_from is not None:
        with open(spout_from,encoding='utf-8-sig',newline='') as fh:
            rr=csv.DictReader(fh); sp=np.array([[float(x['spout_no'])] for x in rr],dtype=np.float32)
        A=np.hstack([A,sp])
    return A"""
assert old in t; t=t.replace(old,new,1)
t=t.replace("X=feats(D+'/train_features.csv'); Y=labs(D+'/train_samples.csv')",
            "X=feats(D+'/train_features.csv', D+'/train_samples.csv'); Y=labs(D+'/train_samples.csv')")
t=t.replace("nn.Linear(22+2,h)","nn.Linear(X.shape[1]+2,h)")
t=t.replace('GROUPS={"press":[0,1,2,3,10,11,12],"temp":[4,5,14,15],"chem":[6,7,8,9,16,17,18,19],"flow":[20,21]}',
            'GROUPS={"press":[0,1,2,3,10,11,12],"temp":[4,5,14,15],"chem":[6,7,8,9,16,17,18,19],"flow":[20,21],"misc":[13]}')
p.write_text(t,encoding="utf-8")
import ast; ast.parse(t); print("spout_no merged + shapes fixed")