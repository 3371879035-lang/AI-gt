from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); L=p.read_text(encoding="utf-8").split("\n")
def find(pred,start=0):
    for i in range(start,len(L)):
        if pred(L[i]): return i
    return -1
i_ver=find(lambda l: l.strip().startswith("if a.verify_cfg:"))
i_exp=find(lambda l: l.strip().startswith("if a.export_cfg:"))
i_yard=find(lambda l: 'z=np.load(str(yard))' in l)
i_base=find(lambda l: l.strip().startswith('BASE={"iron"'))
assert min(i_ver,i_exp,i_yard,i_base)>0 and i_ver<i_exp<i_yard<i_base, (i_ver,i_exp,i_yard,i_base)
ver_block=L[i_ver:i_exp]
exp_block=L[i_exp:i_yard]
rest=L[:i_ver]+L[i_yard:]
# insert both blocks right after the BASE definition line
i_b=next(i for i,l in enumerate(rest) if l.strip().startswith('BASE={"iron"'))
new=rest[:i_b+1]+["    "]+ver_block+["    "]+exp_block+rest[i_b+1:]
t="\n".join(new); p.write_text(t,encoding="utf-8"); import ast; ast.parse(t)
for i,l in enumerate(t.split("\n")):
    if any(k in l for k in ("if a.verify_cfg","if a.export_cfg","z=np.load(str(yard))",'BASE={"iron"',"while (time.time()")):
        print(i+1, l.strip()[:60])