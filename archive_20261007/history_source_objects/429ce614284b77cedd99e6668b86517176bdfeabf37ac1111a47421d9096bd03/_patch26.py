from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
# make the harness actually READ the controller-provided seed config and exploit it
old='''    pol=Policy(SPACE,seed=a.seed); log=[]'''
new='''    pol=Policy(SPACE,seed=a.seed); log=[]
    # --- controller hand-off: if <out>.seedcfg exists, seed the policy with that config (real cloning)
    _seedcfg=Path(str(out)+".seedcfg")
    if _seedcfg.exists():
        try:
            _c=json.loads(_seedcfg.read_text(encoding="utf-8"))
            for k,v in _c.items():
                if k in SPACE and v in SPACE[k]:
                    i=SPACE[k].index(v)
                    pol.n[k][i]=max(pol.n[k][i],3); pol.s[k][i]=max(pol.s[k][i],0.30)  # strong prior on the clone
            pol.N=max(pol.N,50)
            print("seeded with controller config: %s"%json.dumps(_c,sort_keys=True)[:120],flush=True)
        except Exception as e:
            print("seedcfg ignored: %s"%e,flush=True)'''
assert old in t; t=t.replace(old,new,1)
p.write_text(t,encoding="utf-8"); import ast; ast.parse(t); print("harness now consumes controller seedcfgs (cloning becomes real)")