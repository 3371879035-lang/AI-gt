"""Local resource-aware queue. Codex, not this scheduler, proposes new science."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import psutil

ROOT=Path(__file__).resolve().parent
PYTHON=Path(r"D:\python\python.exe")


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p, default=None):
    try: return json.loads(Path(p).read_text(encoding="utf-8"))
    except FileNotFoundError: return default
def save(p,value):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(tmp,p)
def now(): return datetime.now(timezone.utc)
def log(event,**data):
    with (ROOT/"events.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps({"time":now().isoformat(),"event":event,**data},ensure_ascii=False)+"\n")


def alive(identity):
    if not identity: return False
    try:
        p=psutil.Process(identity["pid"])
        return abs(p.create_time()-identity["create_time"])<.5 and str(PYTHON).lower()==p.exe().lower() and identity["marker"] in " ".join(p.cmdline())
    except (psutil.NoSuchProcess,psutil.AccessDenied): return False


def snapshot():
    jobs=[read(p) for p in sorted((ROOT/"jobs").glob("*.json"))]
    statuses={j["job_id"]:read(ROOT/"status"/(j["job_id"]+".json"),{"status":"queued"}) for j in jobs}
    counts={k:sum(s["status"]==k for s in statuses.values()) for k in ("queued","running","completed","failed","cancelled")}
    completed=sorted(k for k,v in statuses.items() if v["status"] in ("completed","failed"))
    seen=read(ROOT/"SUPERVISOR_STATE.json",{}).get("reviewed_jobs",[])
    daemon=read(ROOT/"daemon.json",{})
    result={"time":now().isoformat(),"daemon_alive":alive(daemon),"counts":counts,
            "new_terminal_jobs":[j for j in completed if j not in seen],
            "running":[{"job_id":k,**v,"process_alive":alive(v)} for k,v in statuses.items() if v["status"]=="running"],
            "memory_available_gb":round(psutil.virtual_memory().available/2**30,2),
            "settings":read(ROOT/"SETTINGS.json"),"closed":(ROOT/"CLOSED.json").exists()}
    save(ROOT/"SNAPSHOT.json",result)
    return result


def queue(proposal_path):
    proposal=read(proposal_path)
    settings=read(ROOT/"SETTINGS.json")
    if now()>=datetime.fromisoformat(settings["no_new_training_after"]) or (ROOT/"STOP").exists():
        raise RuntimeError("New training is closed")
    dataset=ROOT/"data/dataset.npz"
    filenames={"models.py","worker.py"}
    for exp in proposal["experiments"]:
        if exp.get("entrypoint")=="alternative_worker.py":
            filenames.update(("alternative_worker.py","alternative.py"))
            if exp.get('config',{}).get('family') in ('local_residual','honest_forest','sparse_symbolic','projection_residual'):
                filenames.add('structural_alternatives.py')
            if exp.get('config',{}).get('family') in ('paired_component','conditional_component'):
                filenames.update(('paired_noise.py','control_variate_models.py'))
            if exp.get('config',{}).get('family')=='ordinal_residual':filenames.add('ordinal_models.py')
            if exp.get('config',{}).get('family')=='conditional_denoising':filenames.add('denoising_models.py')
        if exp.get('config',{}).get('input_view') in ('task_spline_blocks','task_spectral_blocks','parent_context'):filenames.add('input_views.py')
        if exp.get('config',{}).get('paired_denoise',False):filenames.add('paired_noise.py')
        if exp.get('config',{}).get('input_view')=='residual_projection' or exp.get('config',{}).get('family')=='projection_residual':filenames.add('projection.py')
    sourcefiles={name:sha(ROOT/name) for name in sorted(filenames)}
    sourcehash=hashlib.sha256(json.dumps(sourcefiles,sort_keys=True).encode()).hexdigest()
    dest=ROOT/"snapshots"/sourcehash[:16]
    dest.mkdir(parents=True,exist_ok=True)
    for name,digest in sourcefiles.items():
        if not (dest/name).exists(): shutil.copyfile(ROOT/name,dest/name)
        assert sha(dest/name)==digest
    created=[]
    for exp in proposal["experiments"]:
        for seed in exp["seeds"]:
            jobid=f"{exp['experiment_id']}__{seed}"
            path=ROOT/"jobs"/f"{jobid}.json"
            folds=[]
            for fold in exp["folds"]:
                pp=Path(fold["parent_path"])
                if not pp.is_absolute(): pp=ROOT/pp
                assert pp.resolve().is_relative_to(ROOT.resolve()),"Parent must be frozen inside this research root"
                mp=pp.with_name("metadata.json");meta=read(mp)
                assert meta["parent_recipe_hash"]==exp["parent_recipe_hash"],"Parent recipe identity mismatch"
                assert meta["contract"]["protocol_sha256"]==exp["protocol_hash"],"Parent protocol mismatch"
                assert meta["contract"]["dataset_sha256"]==sha(dataset),"Parent dataset mismatch"
                assert meta["prediction_sha256"]==sha(pp),"Parent prediction digest mismatch"
                folds.append({"id":fold["id"],"parent_path":str(pp),"parent_hash":sha(pp),
                              "parent_metadata":str(mp),"parent_metadata_hash":sha(mp)})
                if exp.get('config',{}).get('input_view')=='canonical_expert_bank':
                    bank=Path(fold['bank_path']);bankmeta=Path(fold['bank_metadata'])
                    assert bank.resolve().is_relative_to(ROOT.resolve()) and bankmeta.resolve().is_relative_to(ROOT.resolve())
                    bm=read(bankmeta)
                    assert bm['parent_prediction_sha256']==sha(pp) and bm['dataset_sha256']==sha(dataset)
                    assert bm['features_sha256']==sha(bank) and bm['selection_A_and_B_independently_fitted'] and not bm['query_labels_used']
                    folds[-1].update(bank_path=str(bank),bank_hash=sha(bank),bank_metadata=str(bankmeta),bank_metadata_hash=sha(bankmeta))
            record={**exp,"seed":int(seed),"job_id":jobid,"root":str(ROOT),"source_dir":str(dest),
                    "source_files":sourcefiles,"source_hash":sourcehash,"dataset_hash":sha(dataset),
                    "folds":folds,"created_at":now().isoformat(),"proposal":str(Path(proposal_path).resolve())}
            record["family"]=exp["config"]["family"]
            if path.exists():
                existing=read(path)
                if any(existing[k]!=record[k] for k in ("config","seed","source_hash","protocol_hash","parent_recipe_hash","dataset_hash")):
                    raise ValueError(f"Existing experiment identity would be overwritten: {jobid}")
                continue
            save(path,record);created.append(jobid)
    log("queued",proposal=str(proposal_path),jobs=created)
    return {"queued":created,"source_hash":sourcehash}


def queue_parents(kind="retrained_T2"):
    if now()>=datetime.fromisoformat(read(ROOT/"SETTINGS.json")["no_new_training_after"]):
        raise RuntimeError("New training is closed")
    files={name:sha(ROOT/name) for name in ("parent_protocol.py","parent_worker.py")}
    digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    dest=ROOT/"snapshots"/digest[:16];dest.mkdir(parents=True,exist_ok=True)
    for name,h in files.items():
        if not (dest/name).exists():shutil.copyfile(ROOT/name,dest/name)
        assert sha(dest/name)==h
    jobs=[]
    for fold in ("dev0","dev1","dev2"):
        jobid=f"parent_{kind}_{fold}_{digest[:8]}"
        p=ROOT/"jobs"/f"{jobid}.json"
        if p.exists():continue
        save(p,{"kind":"parent","parent_kind":kind,"fold":fold,"job_id":jobid,"root":str(ROOT),
                "source_dir":str(dest),"source_files":files,"source_hash":digest,"priority":0,
                "created_at":now().isoformat()});jobs.append(jobid)
    log("parent_jobs_queued",jobs=jobs)
    return {"queued":jobs}


def resources(active):
    total=psutil.cpu_count() or 1
    rss=[]
    for identity in active.values():
        if alive(identity):
            try:rss.append(psutil.Process(identity["pid"]).memory_info().rss/2**30)
            except psutil.Error: pass
    free=psutil.virtual_memory().available/2**30
    estimate=max(1.0,max(rss,default=0)*1.4)
    memory_slots=max(0,int((free+sum(rss)-4.0)//estimate))
    external_cpu=max(0.,psutil.cpu_percent(interval=.2)/100*total-len(active))
    cpu_slots=max(1,int(total-external_cpu-2))
    slots=min(max(1,total-2),memory_slots,cpu_slots)
    return {"slots":slots,"free_gb":free,"worker_estimate_gb":estimate,"logical_cpus":total,"estimated_external_cpu_cores":external_cpu}


def daemon():
    settings=read(ROOT/"SETTINGS.json")
    for directory in ("jobs","status","logs","results","artifacts"):(ROOT/directory).mkdir(exist_ok=True)
    previous=read(ROOT/"daemon.json",{})
    if alive(previous): raise RuntimeError("A verified daemon already owns this queue")
    lock=ROOT/"daemon.lock"
    if lock.exists():
        if alive(read(lock,{})): raise RuntimeError("Live owner holds queue lock")
        lock.unlink()
    identity={"pid":os.getpid(),"create_time":psutil.Process().create_time(),"marker":str(ROOT/"runner.py"),"started_at":now().isoformat()}
    with lock.open("x",encoding="utf-8") as f:json.dump(identity,f)
    save(ROOT/"daemon.json",identity)
    log("daemon_started",**identity)
    children={}
    try:
        # Recover verified children after daemon death without duplicate launches.
        for p in (ROOT/"status").glob("*.json"):
            st=read(p)
            if st["status"]=="running":
                if alive(st):children[p.stem] = st
                else:
                    done=read(ROOT/"artifacts"/p.stem/"DONE.json")
                    st.update(status="completed" if done else "failed",reason="recovered exited worker")
                    save(p,st)
        # Claim an owned process launched just before a previous daemon died.
        for proc in psutil.process_iter(["pid","exe","cmdline","create_time"]):
            try:
                if str(proc.info["exe"]).lower()!=str(PYTHON).lower():continue
                command=proc.info["cmdline"] or []
                if "--job" not in command:continue
                jp=Path(command[command.index("--job")+1]).resolve()
                if jp.parent!= (ROOT/"jobs").resolve() or not jp.exists():continue
                if jp.stem in children:continue
                st={"status":"running","pid":proc.pid,"create_time":proc.info["create_time"],"marker":str(jp),"recovered":True}
                children[jp.stem]=st;save(ROOT/"status"/jp.name,st)
            except (psutil.Error,ValueError,IndexError):continue
        while True:
            # The user may adjust the bounded session while jobs are running.
            # Re-read cutoffs without restarting or duplicating owned children.
            settings=read(ROOT/"SETTINGS.json")
            for jobid,st in list(children.items()):
                if alive(st): continue
                done=read(ROOT/"artifacts"/jobid/"DONE.json")
                st.update(status="completed" if done else "failed",finished_at=now().isoformat())
                save(ROOT/"status"/f"{jobid}.json",st)
                log("job_finished",job_id=jobid,status=st["status"])
                del children[jobid]
            ending=(ROOT/"STOP").exists() or now()>=datetime.fromisoformat(settings["stop_at"])
            if ending:
                for jobid,st in children.items():
                    if alive(st):
                        psutil.Process(st["pid"]).terminate()
                        st.update(status="cancelled",reason="authorized end time",finished_at=now().isoformat())
                        save(ROOT/"status"/f"{jobid}.json",st)
                save(ROOT/"CLOSED.json",{"time":now().isoformat(),"reason":"authorized stop","official_best_unchanged":96.5116})
                log("session_closed")
                break
            budget=resources(children)
            save(ROOT/"RESOURCE_STATE.json",budget)
            if now()<datetime.fromisoformat(settings["no_new_training_after"]) and budget["free_gb"]>4.5:
                for p in sorted((ROOT/"jobs").glob("*.json"),key=lambda p:(read(p).get("priority",1),p.name)):
                    if len(children)>=budget["slots"]:break
                    if (ROOT/"status"/p.name).exists():continue
                    if (ROOT/"STOP").exists() or now()>=datetime.fromisoformat(settings["no_new_training_after"]) or now()>=datetime.fromisoformat(settings["stop_at"]):break
                    j=read(p)
                    filename="parent_worker.py" if j.get("kind")=="parent" else j.get("entrypoint","worker.py")
                    if filename not in ("parent_worker.py","worker.py","alternative_worker.py"):raise ValueError("Unknown owned worker entrypoint")
                    command=[str(PYTHON),"-X","utf8","-B",str(Path(j["source_dir"])/filename),"--job",str(p)]
                    env=os.environ.copy();env["PYTHONHASHSEED"]="0"
                    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):env[k]="1"
                    with (ROOT/"logs"/(p.stem+".log")).open("ab") as out:
                        proc=subprocess.Popen(command,cwd=str(ROOT),env=env,stdout=out,stderr=subprocess.STDOUT,
                                              creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
                    child={"status":"running","pid":proc.pid,"create_time":psutil.Process(proc.pid).create_time(),
                           "marker":str(p),"started_at":now().isoformat()}
                    save(ROOT/"status"/p.name,child);children[p.stem]=child
                    log("job_started",job_id=p.stem,pid=proc.pid)
                    # Stagger initialization so resource readings include newly loaded workers.
                    time.sleep(2)
                    if psutil.virtual_memory().available/2**30<4.5:break
            snapshot()
            time.sleep(8)
    finally:
        snapshot()
        if read(lock,{}).get("pid")==os.getpid():lock.unlink(missing_ok=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["snapshot","queue","parents","daemon"])
    parser.add_argument("--proposal")
    args=parser.parse_args()
    if args.command=="snapshot":print(json.dumps(snapshot(),ensure_ascii=False,indent=2))
    elif args.command=="queue":print(json.dumps(queue(args.proposal),ensure_ascii=False,indent=2))
    elif args.command=="parents":print(json.dumps(queue_parents(),ensure_ascii=False,indent=2))
    else:daemon()
