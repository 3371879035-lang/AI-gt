from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
old='''                col=1 if a.scope=="time" else 0
                base=folds["%s_base"%("dev%d"%fi)]
                p=pred[:,0 if a.scope!="time" else 0]
                # reward = improvement of level-aligned best blend vs incumbent
                best=0.0
                for w in (0.1,0.2,0.3,0.4,0.5):
                    c=p-(p.mean()-base.mean()); b=(1-w)*base+w*c
                    best=max(best, wmape(base,yv[:,col])-wmape(b,yv[:,col]))'''
new='''                col=1 if a.scope=="time" else 0
                base=folds["%s_base"%("dev%d"%fi)][:,col]
                yy=yv[:,col]
                p=pred[:,0]
                # reward = improvement of the level-aligned best blend over the incumbent
                best=0.0
                for w in (0.05,0.1,0.2,0.3,0.4,0.5):
                    c=p-(p.mean()-base.mean()); b=(1-w)*base+w*c
                    best=max(best, wmape(base,yy)-wmape(b,yy))'''
assert old in t
p.write_text(t.replace(old,new),encoding="utf-8")
print("patched")