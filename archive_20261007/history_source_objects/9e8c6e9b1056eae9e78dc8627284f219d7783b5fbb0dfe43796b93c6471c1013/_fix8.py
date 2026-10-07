from pathlib import Path
p=Path(r"Z:\GPU_KIT\run_jpc.py"); t=p.read_text(encoding="utf-8")
old="groups={'press':[0,1,2,3,10,11,12],'temp':[4,5,14,15],'chem':[6,7,8,9,16,17,18,19],'flow':[20,21]}"
new="groups={'press':[0,1,2,8,9,10,11,12],'temp':[4,13,14,15],'chem':[5,6,7,16,17,18,19,20],'flow':[3,21]}"
assert old in t; t=t.replace(old,new,1); p.write_text(t,encoding="utf-8")
import itertools
gs=eval(new.split('=')[1]); allv=sorted(itertools.chain(*gs.values())); print("partition covers:",allv==list(range(22)),len(allv))