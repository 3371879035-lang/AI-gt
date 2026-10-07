from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
old='''                best=0.0
                for w in (0.05,0.1,0.2,0.3,0.4,0.5):
                    c=p-(p.mean()-base.mean()); b=(1-w)*base+w*c
                    best=max(best, wmape(base,yy)-wmape(b,yy))
                # dense reward: absolute quality + blend gain (keeps the policy learning early)
                fold_rewards.append(5.0*best - 0.05*wmape(p,yy))'''
new='''                best=0.0
                for w in (0.05,0.1,0.2,0.3,0.4,0.5):
                    c=p-(p.mean()-base.mean()); b=(1-w)*base+w*c
                    best=max(best, wmape(base,yy)-wmape(b,yy))
                # reward = complementary signal (corr of deviation vs incumbent residual) + realised blend gain
                dev=p-(p.mean()-base.mean()); res=yy-base
                sd=dev.std(); sr=res.std()
                corr=float(((dev-dev.mean())*(res-res.mean())).mean()/(sd*sr+1e-12)) if (sd>1e-12 and sr>1e-12) else 0.0
                corr=max(corr,0.0)
                fold_rewards.append(20.0*best + corr)'''
assert old in t; t=t.replace(old,new,1)
# log corr/gain in details
t=t.replace('''            r=float(np.mean(fold_rewards)); rewards.append(r); details.append({"cfg":cfg,"reward":r,"folds":fold_rewards})''','''            r=float(np.mean(fold_rewards)); rewards.append(r)
            details.append({"cfg":cfg,"reward":r,"folds":fold_rewards})''')
p.write_text(t,encoding="utf-8")
import ast; ast.parse(t); print("reward = 20*blend_gain + corr(deviation, incumbent_residual) -> written")