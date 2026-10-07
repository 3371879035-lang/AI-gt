from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
old='''def train_one(cfg,X,Y,Xq,scope,device,seed,epochs=300,patience=60,val=None,base_tr=None,base_q=None):
    import torch'''
new='''def train_one(cfg,X,Y,Xq,scope,device,seed,epochs=300,patience=60,val=None,base_tr=None,base_q=None):
    import torch
    try: torch.set_num_threads(int(os.environ.get("TORCH_THREADS","2")))
    except Exception: pass'''
assert old in t; t=t.replace(old,new,1)
p.write_text(t,encoding="utf-8"); import ast; ast.parse(t); print("torch thread cap added")