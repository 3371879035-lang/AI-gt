"""Only query previously recorded identities for this line."""
import json,hashlib
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parent;OLD=ROOT.parent/'history_crossfit'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    identities=[read(OLD/'DRIVER.json')]+list(read(OLD/'LIVE.json')['running'].values());rows=[]
    for d in identities:
        try:
            p=psutil.Process(d['pid']);created=p.create_time()
            same=created==d['created']
            alive=same and p.exe()==d['exe'] and p.cmdline()==d['cmdline']
        except psutil.Error:same=False;alive=False;created=None
        rows.append(dict(recorded=d,recorded_identity_alive=alive,creation_time_matches=same,current_created=created))
    if any(r['recorded_identity_alive'] for r in rows):raise RuntimeError('Own recorded process still alive; no recovery preparation')
    results=[]
    for rp in (OLD/'results').glob('*/RESULT.json'):results.append(dict(id=read(rp)['id'],path=str(rp),sha256=sha(rp)))
    d=dict(own_identities_only=True,all_recorded_own_identities_ended=True,identities=rows,completed_to_preserve=results,
           prior_SESSION_sha256=sha(OLD/'SESSION.json'),prior_DRIVE_FAILED_sha256=sha(OLD/'DRIVER_FAILED.json'),
           missing_job_FAILED_sha256=sha(OLD/'results'/'inner_RFR_crossfit_dev2'/'FAILED.json'))
    (ROOT/'PRIOR_IDENTITY_AND_FAILURE.json').write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(dict(all_recorded_own_identities_ended=True,completed=len(results))))
if __name__=='__main__':main()
