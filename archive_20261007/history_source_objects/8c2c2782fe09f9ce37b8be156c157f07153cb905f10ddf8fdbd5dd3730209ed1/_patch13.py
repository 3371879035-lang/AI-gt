from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); src=p.read_text(encoding="utf-8").split("\n")
# locate
i_sub=next(i for i,l in enumerate(src) if "optional feature subset" in l)
i_cols=next(i for i,l in enumerate(src) if l.strip().startswith('cols={"iron":[0],"time":[1],"both":[0,1]}[scope]'))
i_useres=next(i for i,l in enumerate(src) if l.strip().startswith('use_res ='))
i_nf=next(i for i,l in enumerate(src) if l.strip().startswith("nf=X.shape[1]"))
sub_block=src[i_sub:i_nf]
rest=[l for l in src[i_nf:] if not (l.strip().startswith('cols={"iron"') or l.strip().startswith('use_res ='))]
head=src[:i_sub]
mid=[ '    cols={"iron":[0],"time":[1],"both":[0,1]}[scope]',
      '    use_res = (cfg.get("target","direct")=="resid") and scope in ("iron","time") and base_tr is not None' ]
out=head+mid+sub_block+rest
t2="\n".join(out); p.write_text(t2,encoding="utf-8")
import ast; ast.parse(t2)
for i,l in enumerate(t2.split("\n")):
    if any(k in l for k in ("cols={","use_res =","optional feature","nf=X.shape","model=build_model")):
        print(i+1, l.strip()[:74])