import csv,glob,os
from pathlib import Path
te=list(csv.DictReader(open(r"Z:\repro_repo\work\v20y_final_20260926\data\test_samples.csv",encoding="utf-8-sig")))
test_ids=set(r['sample_id'] for r in te)
print("official round-2 test ids:",len(test_ids),"sample:",list(test_ids)[:2])
roots=[r"Z:\research",r"D:\AI+钢铁1",r"D:\AI+钢铁2",r"C:\Users\huani\Desktop\AI+钢铁云"]
hits=[]; scanned=0
for R in roots:
    if not os.path.exists(R): continue
    for q in glob.glob(os.path.join(R,"**","*.csv"),recursive=True):
        scanned+=1
        try:
            with open(q,encoding="utf-8-sig",newline="") as fh:
                rd=csv.DictReader(fh); hdr=rd.fieldnames or []
                if not any(('id' in (h or '').lower()) for h in hdr): continue
                ids=set()
                for i,row in enumerate(rd):
                    if i>6000: break
                    for h in hdr:
                        if 'id' in h.lower(): ids.add(str(row[h]))
        except Exception: continue
        ov=len(test_ids & ids)
        if ov>0: hits.append((ov,q,len(hdr),hdr[:8]))
        if scanned%4000==0: print("  scanned",scanned,flush=True)
print("scanned csvs:",scanned,"files containing round-2 test ids:",len(hits))
for ov,q,n,h in sorted(hits,reverse=True)[:10]: print("  overlap=%d cols=%d %s %s"%(ov,n,q,h))