import io,re
p=r"Z:\driver\dream_engine_v31.py"
t=io.open(p,encoding="utf-8").read()
san='''def _san(g):
    D2={"width":16,"depth":2,"epochs":300,"min_epochs":80,"patience":40,"batch_size":256,
        "inner_fraction":0.2,"learning_rate":0.001,"weight_decay":0.003,"aux_weight":0.2,
        "mixup_alpha":0.0,"input_noise":0.0,"ema_decay":0.0}
    for k,dv in D2.items():
        v=g.get(k,dv)
        try: v=float(v)
        except Exception: v=float(dv)
        if v is None or not np.isfinite(v): v=float(dv)
        g[k]=v
    return g
def repair(g):
'''
t=t.replace("def repair(g):\n",san,1)
t=t.replace('''    g=dict(g); g.setdefault("quantiles",[0.1,0.5,0.9])''','''    g=_san(dict(g)); g.setdefault("quantiles",[0.1,0.5,0.9])''',1)
io.open(p,"w",encoding="utf-8").write(t)
print("patched:", "_san(dict(g))" in t, t.count("def _san"))