from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
old='''                best=0.0
                for w in (0.05,0.1,0.2,0.3,0.4,0.5):
                    c=p-(p.mean()-base.mean()); b=(1-w)*base+w*c
                    best=max(best, wmape(base,yy)-wmape(b,yy))
                fold_rewards.append(best)'''
new='''                best=0.0
                for w in (0.05,0.1,0.2,0.3,0.4,0.5):
                    c=p-(p.mean()-base.mean()); b=(1-w)*base+w*c
                    best=max(best, wmape(base,yy)-wmape(b,yy))
                # dense reward: absolute quality + blend gain (keeps the policy learning early)
                fold_rewards.append(best - 0.2*wmape(p,yy))'''
assert old in t
p.write_text(t.replace(old,new),encoding="utf-8"); print("reward patched")