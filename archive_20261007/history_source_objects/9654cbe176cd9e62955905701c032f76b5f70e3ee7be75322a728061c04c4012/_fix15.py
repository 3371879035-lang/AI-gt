from pathlib import Path
p=Path(r"Z:\GPU_KIT\integrated.py"); t=p.read_text(encoding="utf-8")
t=t.replace("""        torch.manual_seed(seed); m=FT(Xtr.shape[1],d=cfg.get('d',48),layers=cfg.get('layers',2)).cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
        Xt=torch.tensor((Xtr-MU)/SD,dtype=torch.float32,device='cuda'); Yt=torch.tensor(ytr,dtype=torch.float32,device='cuda')""",
"""        torch.manual_seed(seed); m=FT(Xtr.shape[1],d=cfg.get('d',48),layers=cfg.get('layers',2)).cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
        _mu=Xtr.mean(0); _sd=Xtr.std(0)+1e-9
        Xt=torch.tensor((Xtr-_mu)/_sd,dtype=torch.float32,device='cuda'); Yt=torch.tensor(ytr,dtype=torch.float32,device='cuda')""")
t=t.replace("""            o=m(torch.tensor((Xva-MU)/SD,dtype=torch.float32,device='cuda'))""",
"""            o=m(torch.tensor((Xva-_mu)/_sd,dtype=torch.float32,device='cuda'))""")
p.write_text(t,encoding="utf-8"); import ast; ast.parse(t); print("FT normalisation fixed")