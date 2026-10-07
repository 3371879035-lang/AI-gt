import io
p=r"Z:\driver\dream_engine_v31.py"
t=io.open(p,encoding="utf-8").read()
t=t.replace('    g=_san(dict(g)); g.setdefault("quantiles",[0.1,0.5,0.9])',
            '    g=_san({k:v for k,v in dict(g).items() if k in D.DEFAULTS}); g.setdefault("quantiles",[0.1,0.5,0.9])',1)
t=t.replace('g2=mutate(elites[int(ch.randint(len(elites)))],ch)','g2=mutate(elites[int(ch.randint(len(elites)))]["genome"],ch)')
t=t.replace('g2=crossover(elites[int(ch.randint(len(elites)))],elites[int(ch.randint(len(elites)))],ch)',
            'g2=crossover(elites[int(ch.randint(len(elites)))]["genome"],elites[int(ch.randint(len(elites)))]["genome"],ch)')
io.open(p,"w",encoding="utf-8").write(t)
print("filter:", 'k in D.DEFAULTS' in t, "| elite0:", '["genome"],ch)' in t, "| elites list:", t.count('elites[int(ch.randint(len(elites)))]["genome"]'))