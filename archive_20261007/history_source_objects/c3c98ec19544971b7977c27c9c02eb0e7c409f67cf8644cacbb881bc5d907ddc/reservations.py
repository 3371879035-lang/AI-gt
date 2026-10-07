"""Root-owned finite launch reservations; stdlib, injected IO for generated tests.

One Windows kernel lock encloses ledger reconciliation/admission/Popen/identity
binding. Never deletes a foreign process or treats an unknown identity as exit.
"""
import pathlib,json,os,uuid,time,contextlib,math
class Deferred(RuntimeError):pass
class IdentityUnknown(RuntimeError):pass
@contextlib.contextmanager
def kernel_lock(home):
    home=pathlib.Path(home);home.mkdir(exist_ok=True);f=(home/"START_MUTEX.bin").open("a+b")
    if f.tell()==0:f.write(b"0");f.flush()
    f.seek(0)
    try:
        import msvcrt
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:
        f.close();raise Deferred("Root start mutex busy")
    try:yield
    finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1);f.close()

def same(a,b):
    keys=("pid","create_time","executable","cmdline")
    if not all(k in a and k in b for k in keys):raise IdentityUnknown("Incomplete process identity")
    return all(a[k]==b[k] for k in keys)

def store(path,obj):
    tmp=path.with_name(path.name+"."+uuid.uuid4().hex+".partial")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n","utf-8");os.replace(tmp,path)

class Launcher:
    def __init__(self,home,lookup,resources,owner,clock=time.time,lock=kernel_lock,cpu_cap=None,minimum_gib=5.9,reserve_gib=5):
        self.home=pathlib.Path(home);self.lookup=lookup;self.resources=resources;self.owner=owner;self.clock=clock;self.lock=lock;self.cpu_cap=cpu_cap;self.minimum_gib=minimum_gib;self.reserve_gib=reserve_gib
    def outstanding(self,ledger):
        memory=0.;native=0
        for e in ledger["entries"]:
            if e["state"] in ("EXIT_PROVEN","FAILED_BEFORE_LAUNCH"):continue
            if e["state"]=="RESERVED":
                owner=self.lookup(e["owner"]["pid"])
                if owner is None or not same(owner,e["owner"]):raise IdentityUnknown("Unlaunched reservation owner unavailable; manual root reconciliation")
                memory+=e["budget_gib"];native+=1;continue
            old=e["identity"];current=self.lookup(old["pid"])
            if current is None:
                e["state"]="EXIT_PROVEN";e["exit_proof"]="NoSuchProcess";continue
            if not same(current,old):
                # Even PID reuse is held failclosed, retaining exact previous
                # receipt. Root may explicitly reconcile, no automatic deletion.
                raise IdentityUnknown("Live PID/creation/exe/cmd drift")
            rss=current.get("rss_gib")
            if rss is None or not math.isfinite(rss) or rss<0:raise IdentityUnknown("RSS unavailable")
            memory+=max(0.,e["budget_gib"]-rss)
            start=pathlib.Path(e["start_path"])
            if start.exists():
                receipt=json.loads(start.read_text("utf-8"))
                if not same(receipt,current) or receipt.get("helper_sha256")!=e["helper_sha256"] or receipt.get("source_sha256")!=e["source_sha256"]:raise IdentityUnknown("Exclusive START drift")
            else:native+=1
        return memory,native
    def launch(self,cmd,start_path,helper_sha256,source_sha256,launch,budget=1.4):
        with self.lock(self.home):
            path=self.home/"LEDGER.json";ledger=json.loads(path.read_text("utf-8")) if path.exists() else dict(schema="root_owned_launch_v1",entries=[])
            if ledger.get("schema")!="root_owned_launch_v1":raise IdentityUnknown("Ledger schema")
            mem,native=self.outstanding(ledger)
            if any(e["start_path"]==str(start_path) for e in ledger["entries"]):raise IdentityUnknown("Duplicate initial launch forbidden")
            free,busy=self.resources()
            logical=os.cpu_count() or 1;cpu_cap=min(20,max(0,logical-2)) if self.cpu_cap is None else min(logical,self.cpu_cap)
            if not math.isfinite(free) or not math.isfinite(busy) or free<0 or busy<0:raise IdentityUnknown("Invalid resource observation")
            if free<self.minimum_gib or free-mem-budget<self.reserve_gib or busy+native+1>cpu_cap:
                store(path,ledger);raise Deferred("Measured profile/reservation admission")
            token=uuid.uuid4().hex
            cmd=[token if value=="{reservation_token}" else value for value in cmd]
            if cmd.count(token)!=1:raise IdentityUnknown("Exact argv nonce witness required")
            entry=dict(token=token,state="RESERVED",owner=self.owner,cmdline=list(cmd),start_path=str(start_path),budget_gib=budget,native_threads=1,helper_sha256=helper_sha256,source_sha256=source_sha256,intent_time=self.clock(),admission=dict(free_gib=free,busy_cores=busy,outstanding_gib=mem,pending_native=native))
            ledger["entries"].append(entry);store(path,ledger)
            # Any launch exception retains full reservation: may have spawned
            # before failure. No silent release/retry or PID-only success.
            child=launch(cmd)
            current=self.lookup(child.pid)
            if current is None or not all(k in current for k in ("pid","create_time","executable","cmdline")):raise IdentityUnknown("Launched child identity unavailable")
            if current["cmdline"]!=list(cmd) or pathlib.Path(current["executable"]).resolve()!=pathlib.Path(cmd[0]).resolve() or current["create_time"]<entry["intent_time"]:raise IdentityUnknown("Launch identity/freshness mismatch")
            if any(e.get("identity",{}).get("pid")==child.pid for e in ledger["entries"] if e is not entry):raise IdentityUnknown("Existing child identity replay")
            entry["registered_time"]=self.clock();entry["state"]="LAUNCHED";entry["identity"]={k:current[k] for k in ("pid","create_time","executable","cmdline")};store(path,ledger)
            return child,entry
