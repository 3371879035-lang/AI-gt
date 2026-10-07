from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
# record per-candidate wall time so the replay can charge REAL cost
old='''        cfgs=[pol.sample(temp=max(0.6,1.0-0.03*gen)) for _ in range(a.batch)]
        rewards=[]; details=[]'''
new='''        cfgs=[pol.sample(temp=max(0.6,1.0-0.03*gen)) for _ in range(a.batch)]
        rewards=[]; details=[]; _t_cand=time.time()'''
assert old in t; t=t.replace(old,new,1)
t=t.replace('''                _rec={"gen":gen,"cand":ci,"reward":r,"folds":list(map(float,fold_rewards)),"cfg":cfg}''',
            '''                _rec={"gen":gen,"cand":ci,"reward":r,"folds":list(map(float,fold_rewards)),"cfg":cfg,
                      "secs":round(time.time()-_t_cand,2)}''')
p.write_text(t,encoding="utf-8"); import ast; ast.parse(t); print("per-candidate cost logging added")