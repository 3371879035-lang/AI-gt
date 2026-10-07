from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
# reward: realized blend gain dominant; small corr tie-break; penalise worse-than-incumbent
old='''                corr=max(corr,0.0)
                fold_rewards.append(20.0*best + corr)'''
new='''                corr=max(corr,0.0)
                worse=max(0.0, wmape(p,yy)-wmape(base,yy))
                fold_rewards.append(100.0*best + 0.1*corr - 20.0*worse)'''
assert old in t; t=t.replace(old,new,1)
# drop the never-converging lr
t=t.replace(' "lr":[1e-4,3e-4,7e-4,1.5e-3,3e-3],',' "lr":[3e-4,7e-4,1.5e-3,3e-3],')
p.write_text(t,encoding="utf-8"); import ast; ast.parse(t); print("reward v5: 100*gain + 0.1*corr - 20*worse ; lr>=3e-4")