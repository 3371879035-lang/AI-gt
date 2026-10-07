import io
p=r"Z:\driver\dream_engine_v31.py"
t=io.open(p,encoding="utf-8").read()
t=t.replace('seen={h["key"] for h in hist}',
 'seen={h["key"] for h in hist}\nelites=[dict(h) for h in sorted([h for h in hist if float(h.get("reward",9.9))<9.0],key=lambda h:float(h["reward"]))[:8]]\nprint("resume: hist=%d elites=%d" % (len(hist),len(elites)),flush=True)',1)
io.open(p,"w",encoding="utf-8").write(t)
print("patched:", 'resume: hist=' in t)