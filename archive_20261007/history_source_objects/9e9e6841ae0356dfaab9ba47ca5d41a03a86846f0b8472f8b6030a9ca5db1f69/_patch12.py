from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
lines=t.split("\n")
# find the subset block (lines 131-137, 0-indexed 130..136) and remove it, then insert right after Yt/... building order
block_start=None
for i,l in enumerate(lines):
    if "optional feature subset" in l: block_start=i; break
assert block_start is not None
block=[]
i=block_start
while i < len(lines):
    block.append(lines[i])
    if "keep=np.argsort(-c)[:12]; X=X[:,keep]; Xq=Xq[:,keep]" in lines[i]: break
    i+=1
del lines[block_start:block_start+len(block)]
# insert before nf=X.shape[1]
out=[]
for l in lines:
    if l.strip().startswith("nf=X.shape[1]; out_dim="):
        out.extend(block); out.append("    ")
    out.append(l)
t2="\n".join(out)
p.write_text(t2,encoding="utf-8")
import ast; ast.parse(t2)
# verify order
src=p.read_text(encoding="utf-8").split("\n")
for i,l in enumerate(src):
    if "optional feature subset" in l or "nf=X.shape[1]" in l or "model=build_model" in l:
        print(i+1, l.strip()[:70])