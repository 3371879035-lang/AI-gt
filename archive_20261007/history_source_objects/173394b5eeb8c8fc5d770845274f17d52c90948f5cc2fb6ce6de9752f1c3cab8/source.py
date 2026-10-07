"""Future controller core. No real launcher, numerical imports, or module IO.
Production adapters and exact frozen jobs require a separate root/peer gate.
"""
import contextlib, copy, hashlib, json, math, os, re, threading, uuid
from pathlib import Path

class Rejected(RuntimeError): pass
class Busy(RuntimeError): pass

PHASES = ('proposal','reviewed','frozen','ready','running','persisted','cold_pending','complete','failed')
def finite(v):
    if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v): raise Rejected('finite number required')
    return float(v)
def digest(v): return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def key(v):
    if not isinstance(v,str) or not re.fullmatch('[a-zA-Z0-9_]{1,64}',v): raise Rejected('safe ledger key required')
    return v
def identity(v):
    if not isinstance(v,dict) or set(('pid','create_time','exe','cmdline'))-v.keys(): raise Rejected('identity incomplete')
    if isinstance(v['pid'],bool) or not isinstance(v['pid'],int) or v['pid']<=0: raise Rejected('PID')
    if finite(v['create_time'])<=0 or not isinstance(v['exe'],str) or not v['exe'] or not isinstance(v['cmdline'],list) or not all(isinstance(x,str) for x in v['cmdline']): raise Rejected('identity fields')
    return copy.deepcopy(v)
def process_state(old,lookup):
    old=identity(old)
    try: current=lookup(old['pid'])
    except Exception: return 'unknown'
    if current is None: return 'exited'
    try: current=identity(current)
    except Rejected: return 'unknown'
    if current['pid']!=old['pid']: return 'unknown'
    if current['create_time']!=old['create_time']: return 'exited'
    if current['exe']!=old['exe'] or current['cmdline']!=old['cmdline']: return 'unknown'
    return 'alive'

def empty(): return dict(version=1,jobs={},cold_queue=[],cold_active=None,reservations={},events=[],fit_launch_calls=0,zero_fit_recovery_calls=0,recovery_fit_calls=0)
class MemoryLedger:
    def __init__(self): self.state=empty(); self.starts={}; self.lock=threading.RLock()
    @contextlib.contextmanager
    def transaction(self):
        with self.lock:
            value=copy.deepcopy(self.state)
            yield value
            self.state=value
    def exclusive_start(self,kind,name,record):
        k=(kind,key(name))
        if k in self.starts: raise Rejected('exclusive START already exists; no retry')
        self.starts[k]=copy.deepcopy(record)
    def snapshot(self):
        with self.lock:return copy.deepcopy(self.state)

class FileLedger:
    """One directory shared by competing controllers; kernel lock and atomic JSON.
    Crash after START but before ledger commit remains fail-closed. No stale
    lock deletion, process termination or automatic fit intent recovery.
    """
    def __init__(self,home):
        self.home=Path(home);self.home.mkdir(parents=True,exist_ok=True)
    @contextlib.contextmanager
    def transaction(self):
        f=(self.home/'MUTEX.bin').open('a+b')
        if f.tell()==0:f.write(b'0');f.flush()
        f.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            f.close();raise Busy('ledger transaction held')
        try:
            path=self.home/'LEDGER.json';value=json.loads(path.read_text()) if path.exists() else empty()
            yield value
            tmp=self.home/('LEDGER_'+uuid.uuid4().hex+'.partial')
            with tmp.open('x',encoding='utf-8') as out:
                json.dump(value,out,allow_nan=False,indent=2);out.flush();os.fsync(out.fileno())
            os.replace(tmp,path)
        finally:
            f.seek(0)
            if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f.fileno(),fcntl.LOCK_UN)
            f.close()
    def exclusive_start(self,kind,name,record):
        directory=self.home/'STARTS';directory.mkdir(exist_ok=True)
        with (directory/(key(kind)+'_'+key(name)+'.json')).open('x',encoding='utf-8') as out:
            json.dump(record,out,allow_nan=False);out.flush();os.fsync(out.fileno())
    def snapshot(self):
        with self.transaction() as s:return copy.deepcopy(s)

class Controller:
    """All effects injected: hash_reader, gate_reader, resource, process_lookup,
    launcher and stage_checker. Launcher receives only a preclaimed intent.
    No real implementation of those adapters is provided by this module.
    """
    def __init__(self,ledger,*,clock,hash_reader,gate_reader,resource,process_lookup,launcher,stage_checker,receipt_checker,controller_identity,process_inventory,epoch_clock,portfolio_limit=2):
        if portfolio_limit!=2:raise Rejected('initial approved ready-family portfolio is two')
        self.store=ledger;self.clock=clock;self.hash_reader=hash_reader;self.gate_reader=gate_reader;self.resource=resource;self.lookup=process_lookup;self.launcher=launcher;self.stage_checker=stage_checker;self.receipt_checker=receipt_checker;self.owner=identity(controller_identity);self.inventory=process_inventory;self.epoch_clock=epoch_clock
    def event(self,s,j,phase,reason,**extra):
        if phase not in PHASES:raise Rejected('phase')
        row=s['jobs'][j];row.update(phase=phase,reason=reason,updated_at=finite(self.clock()))
        s['events'].append(dict(job_id=j,phase=phase,time=row['updated_at'],reason=reason,**extra))
    def propose(self,job_id,family,model_decision):
        key(job_id);key(family)
        with self.store.transaction() as s:
            if job_id in s['jobs']:raise Rejected('duplicate job; no automatic fit retry')
            s['jobs'][job_id]=dict(family=family,decision=copy.deepcopy(model_decision),phase='proposal',failures=[])
            self.event(s,job_id,'proposal','model-owned proposal; no controller graph selection')
    def reviewed(self,j,review_binding):
        self.check_binding(review_binding)
        with self.store.transaction() as s:
            if s['jobs'][j]['phase']!='proposal':raise Rejected('review transition')
            s['jobs'][j]['review']=copy.deepcopy(review_binding);self.event(s,j,'reviewed','root source review bound')
    def check_binding(self,v):
        if not isinstance(v,dict) or set(v)!= {'path','sha256'} or not isinstance(v['path'],str) or not re.fullmatch('[a-f0-9]{64}',str(v['sha256'])):raise Rejected('binding required')
        if self.hash_reader(v['path'])!=v['sha256']:raise Rejected('hash drift '+v['path'])
    def validate(self,spec):
        required={'job_id','family','model_decision','root_review','root_gate','helper','protocol','source_files','input_files','python_prefix','fit_argv','resume_arm','learner_slots','resources'}
        if set(spec)!=required:raise Rejected('exact frozen job schema')
        key(spec['job_id']);key(spec['family']);key(spec['resume_arm'])
        for k in ('model_decision','root_review','root_gate','helper','protocol'):self.check_binding(spec[k])
        for k in ('source_files','input_files'):
            if not isinstance(spec[k],dict) or not spec[k]:raise Rejected('empty hash collection')
            for path,h in spec[k].items():self.check_binding(dict(path=path,sha256=h))
        if spec['source_files'].get(spec['helper']['path'])!=spec['helper']['sha256'] or spec['source_files'].get(spec['protocol']['path'])!=spec['protocol']['sha256']:raise Rejected('helper/protocol missing source binding')
        prefix=spec['python_prefix']
        if not isinstance(prefix,list) or len(prefix)!=5 or prefix[1:4]!=['-X','utf8','-B'] or prefix[4]!=spec['helper']['path'] or not isinstance(prefix[0],str) or not prefix[0]:raise Rejected('python helper prefix')
        if not isinstance(spec['fit_argv'],list) or spec['fit_argv'][:5]!=prefix or len(spec['fit_argv'])<=5 or not all(isinstance(x,str) for x in spec['fit_argv']):raise Rejected('root exact fit argv')
        slots=spec['learner_slots']
        if isinstance(slots,bool) or not isinstance(slots,int) or not 1<=slots<=20:raise Rejected('native learner slots')
        res=spec['resources'];base=dict(native_threads=1,cpu_total_cap=20,reserve_gib=5.,preimport_gib=5.9,per_learner_gib=1.4,profile=None)
        if set(res)!=set(base) or any(res[k]!=base[k] for k in base if k not in ('per_learner_gib','profile')):raise Rejected('resource contract')
        if finite(res['per_learner_gib'])<=0:raise Rejected('allowance')
        if res['per_learner_gib']!=1.4:
            if res['profile'] is None:raise Rejected('separate approved measured profile required')
            self.check_binding(res['profile'])
        elif res['profile'] is not None:self.check_binding(res['profile'])
        expected={k:copy.deepcopy(v) for k,v in spec.items() if k!='root_gate'}
        g=self.gate_reader(spec['root_gate']['path'])
        if g!=dict(status='ROOT_APPROVED_FROZEN_CONTROLLER_JOB',bound_job=expected,cold_target_free=True,automatic_fit_retry=False):raise Rejected('root gate semantics/bindings')
        return copy.deepcopy(spec)
    def frozen(self,j,spec):
        spec=self.validate(spec)
        with self.store.transaction() as s:
            row=s['jobs'][j]
            if row['phase']!='reviewed' or spec['job_id']!=j or spec['family']!=row['family'] or spec['model_decision']!=row['decision'] or spec['root_review']!=row['review']:raise Rejected('frozen ancestry mismatch')
            row['spec']=spec;row['spec_digest']=digest(spec);self.event(s,j,'frozen','root-approved exact job frozen')
    def ready(self,j):
        with self.store.transaction() as s:
            row=s['jobs'][j]
            if row['phase']!='frozen':raise Rejected('ready transition; failed jobs never retry')
            self.validate(row['spec'])
            families={v['family'] for v in s['jobs'].values() if v['phase']=='ready'}|{row['family']}
            if len(families)>2:raise Rejected('initial independent ready-family portfolio limit')
            self.event(s,j,'ready','prepared and validated; capacity controls actual concurrency')
    def admit(self,s,cores,gib):
        v=self.resource();free=finite(v['available_gib']);busy=finite(v['busy_cores']);logical=v['logical_cores']
        if isinstance(logical,bool) or not isinstance(logical,int) or logical<3 or free<0 or busy<0 or busy>logical:raise Rejected('resource observation')
        future_gib=sum(x['gib'] for x in s['reservations'].values());future_cores=sum(x['cores'] for x in s['reservations'].values())
        return free>=5.9 and free-5.-future_gib-gib>=0 and busy+future_cores+cores<=min(20,logical-2)
    def preintent(self):
        # Trusted production adapters are still required; caller booleans are not evidence.
        observed=self.inventory()
        if not isinstance(observed,list):raise Rejected('complete process inventory required')
        observed=[identity(v) for v in observed]
        if len({v['pid'] for v in observed})!=len(observed):raise Rejected('duplicate inventory PID')
        now=finite(self.epoch_clock())
        if now<=0:raise Rejected('epoch observation required')
        return dict(nonce=uuid.uuid4().hex,not_before=now,preexisting=observed)
    def _launch_result(self,j,intent,argv,kind):
        try:
            with self.store.transaction() as st:
                witness=copy.deepcopy(st['jobs'][j]['launch_witness'][intent])
            result=self.launcher(dict(kind=kind,job_id=j,intent_id=intent,nonce=witness['nonce'],argv=copy.deepcopy(argv),new_fit_calls=0 if kind=='cold' else None))
            if not isinstance(result,dict) or set(result)!={'identity','intent_id','nonce'} or result['intent_id']!=intent or result['nonce']!=witness['nonce']:raise Rejected('launch receipt intent/nonce mismatch')
            pid=identity(result['identity'])
            if pid['create_time']<witness['not_before']:raise Rejected('process predates preintent observation')
            if any(v['pid']==pid['pid'] for v in witness['preexisting']):raise Rejected('returned PID was already present before intent')
            with self.store.transaction() as st:
                owned=[self.owner]
                owned.extend(v['fit_identity'] for v in st['jobs'].values() if 'fit_identity' in v)
                if st['cold_active'] and 'identity' in st['cold_active']:owned.append(st['cold_active']['identity'])
                if any((v['pid'],v['create_time'])==(pid['pid'],pid['create_time']) for v in owned):raise Rejected('identity already owned by ledger')
            if pid['exe']!=argv[0] or pid['cmdline']!=argv:raise Rejected('launch identity differs from root argv')
            if process_state(pid,self.lookup)!='alive':raise Rejected('launch identity unavailable/reused; retain reservation')
        except Exception as e:
            with self.store.transaction() as s:
                row=s['jobs'][j];row['failures'].append(dict(intent=intent,kind=kind,error=repr(e),time=self.clock(),identity_unknown=True))
                if kind=='fit':self.event(s,j,'failed','launch uncertain; reservation and START retained; no fit retry')
                else:row['cold_status']='INDETERMINATE';s['cold_active']['uncertain']=True
            return 'INDETERMINATE'
        with self.store.transaction() as s:
            row=s['jobs'][j]
            if kind=='fit':row['fit_identity']=pid;s['fit_launch_calls']+=1
            else:s['cold_active']['identity']=pid;s['zero_fit_recovery_calls']+=1
        return 'LAUNCHED'
    def tick_fit(self):
        if process_state(self.owner,self.lookup)!='alive':return 'CONTROLLER_IDENTITY_UNVERIFIED'
        try:
            with self.store.transaction() as s:
                candidate=next((j for j,v in s['jobs'].items() if v['phase']=='ready'),None)
                if candidate is None:return 'NO_READY_TASK'
                row=s['jobs'][candidate];spec=self.validate(row['spec']);slots=spec['learner_slots'];gib=slots*spec['resources']['per_learner_gib']
                if not self.admit(s,slots,gib):return 'RESOURCE_DEFERRED'
                witness=self.preintent()
                intent='fit_'+candidate
                row.setdefault('launch_witness',{})[intent]=witness
                self.store.exclusive_start('fit',candidate,dict(intent_id=intent,controller_identity=self.owner,spec_digest=digest(spec),time=self.clock(),launch_witness=copy.deepcopy(witness),automatic_fit_retry=False))
                s['reservations'][intent]=dict(cores=slots,gib=gib,job_id=candidate)
                row['fit_intent']=intent;self.event(s,candidate,'running','exclusive fit intent reserved before injected launcher')
            return self._launch_result(candidate,intent,spec['fit_argv'],'fit')
        except Busy:return 'LEDGER_BUSY'
    def persisted(self,j):
        with self.store.transaction() as s:
            row=s['jobs'][j]
            if row['phase']!='running' or 'fit_identity' not in row:raise Rejected('owned fit identity required')
            spec=self.validate(row['spec']);proof=self.stage_checker(copy.deepcopy(spec),copy.deepcopy(row['fit_identity']))
            if not isinstance(proof,dict) or set(proof)!={'selection','refit','original_identity','preserved_failures'} or proof['original_identity']!=row['fit_identity']:raise Rejected('persisted identity proof')
            for stage in ('selection','refit'):
                v=proof[stage]
                if not isinstance(v,dict) or v.get('status')!='SUCCESSFUL_STAGE_PERSISTED' or v.get('helper_sha256')!=spec['helper']['sha256'] or not v.get('file_sha256'):raise Rejected('both stages required')
                for path,h in v['file_sha256'].items():self.check_binding(dict(path=path,sha256=h))
            if not isinstance(proof['preserved_failures'],list):raise Rejected('failure history')
            for binding in proof['preserved_failures']:self.check_binding(binding)
            row['persisted_proof']=copy.deepcopy(proof);self.event(s,j,'persisted','both stages hash verified; old failures preserved')
    def reap_fit(self,j):
        with self.store.transaction() as s:
            row=s['jobs'][j]
            if 'fit_identity' not in row:return 'UNKNOWN_OWNER'
            state=process_state(row['fit_identity'],self.lookup)
            if state!='exited':return state.upper()
            s['reservations'].pop(row['fit_intent'],None)
            if row['phase']=='running':self.event(s,j,'failed','worker exited without validated both-stage proof; no fit retry')
            row['original_worker_exit_proved']=True
            return 'EXIT_PROVED'
    def request_cold(self,j,wait_seconds=60):
        wait=finite(wait_seconds)
        if not 0<wait<=60:raise Rejected('finite cold wait must be <=60seconds')
        with self.store.transaction() as s:
            row=s['jobs'][j]
            if row['phase'] not in ('persisted','cold_pending') or 'persisted_proof' not in row:raise Rejected('both stages before cold')
            if any(t['job_id']==j for t in s['cold_queue']) or s['cold_active'] and s['cold_active']['job_id']==j:raise Rejected('duplicate cold ticket')
            self.validate(row['spec']);now=finite(self.clock());ticket=dict(job_id=j,attempt_id='cold_'+uuid.uuid4().hex,enqueued_at=now,deadline=now+wait,new_fit_calls=0)
            s['cold_queue'].append(ticket);row['cold_status']='QUEUED';self.event(s,j,'cold_pending','explicit target-free recovery request',attempt_id=ticket['attempt_id'])
            return ticket['attempt_id']
    def tick_cold(self):
        if process_state(self.owner,self.lookup)!='alive':return 'CONTROLLER_IDENTITY_UNVERIFIED'
        try:
            with self.store.transaction() as s:
                now=finite(self.clock())
                if any(now<t['enqueued_at'] for t in s['cold_queue']):raise Rejected('clock moved backwards; fail closed')
                expired=[t for t in s['cold_queue'] if now>=t['deadline']]
                for t in expired:
                    s['cold_queue'].remove(t);s['jobs'][t['job_id']]['cold_status']='DEFERRED';self.event(s,t['job_id'],'cold_pending','finite wait exhausted; old proof/failures intact',attempt_id=t['attempt_id'])
                if s['cold_active']:return 'DEFERRED' if expired else 'TOKEN_HELD'  # never infer completion from exit
                if expired:return 'DEFERRED'
                if not s['cold_queue']:return 'NO_COLD_PENDING'
                ticket=s['cold_queue'][0];j=ticket['job_id'];row=s['jobs'][j]
                if now>=ticket['deadline']:
                    s['cold_queue'].pop(0);row['cold_status']='DEFERRED';self.event(s,j,'cold_pending','finite wait exhausted; old proof/failures intact',attempt_id=ticket['attempt_id']);return 'DEFERRED'
                spec=self.validate(row['spec'])
                # Reverify stages and original exit immediately before cold launch.
                proof=self.stage_checker(copy.deepcopy(spec),copy.deepcopy(row['fit_identity']))
                if proof!=row['persisted_proof']:raise Rejected('persisted proof drift')
                for stage in ('selection','refit'):
                    for path,h in proof[stage]['file_sha256'].items():self.check_binding(dict(path=path,sha256=h))
                state=process_state(row['fit_identity'],self.lookup)
                if state!='exited':return 'OWNER_'+state.upper()
                s['reservations'].pop(row['fit_intent'],None)
                gib=spec['resources']['per_learner_gib']
                if not self.admit(s,1,gib):return 'RESOURCE_DEFERRED'
                argv=spec['python_prefix']+['--resume-cold',spec['resume_arm']]
                if '--arm' in argv or '--pair' in argv or argv[-2]!='--resume-cold':raise Rejected('cold command whitelist')
                witness=self.preintent()
                row.setdefault('launch_witness',{})[ticket['attempt_id']]=witness
                self.store.exclusive_start('cold',ticket['attempt_id'],dict(**ticket,controller_identity=self.owner,original_exit_proof=copy.deepcopy(row['fit_identity']),launch_witness=copy.deepcopy(witness),argv=argv))
                s['cold_queue'].pop(0);s['cold_active']=copy.deepcopy(ticket);s['reservations'][ticket['attempt_id']]=dict(cores=1,gib=gib,job_id=j);row['cold_status']='RUNNING'
            return self._launch_result(j,ticket['attempt_id'],argv,'cold')
        except Busy:return 'LEDGER_BUSY'
    def finish_cold(self,receipt):
        """Receipt checker is supplied by root as data: accepted receipt identity,
        input/model/output+helper hashes verified externally without target IO.
        Exit alone is not successful completion. Old failure records stay intact.
        """
        with self.store.transaction() as s:
            t=s['cold_active']
            if not t or 'identity' not in t or t.get('uncertain'):raise Rejected('known cold token identity required')
            if process_state(t['identity'],self.lookup)!='exited':raise Rejected('cold owner not proved exited')
            j=t['job_id'];row=s['jobs'][j];self.validate(row['spec'])
            needed={'attempt_id','identity','helper_sha256','new_fit_calls','target_free','receipt_binding','verified_state_count','expected_state_count'}
            if not isinstance(receipt,dict) or set(receipt)!=needed or receipt['attempt_id']!=t['attempt_id'] or receipt['identity']!=t['identity'] or receipt['helper_sha256']!=row['spec']['helper']['sha256'] or receipt['new_fit_calls']!=0 or receipt['target_free'] is not True or receipt['expected_state_count']<=0 or receipt['verified_state_count']!=receipt['expected_state_count']:raise Rejected('cold receipt required')
            self.check_binding(receipt['receipt_binding'])
            if receipt['expected_state_count']!=4 or self.receipt_checker(copy.deepcopy(row['spec']),copy.deepcopy(t),copy.deepcopy(receipt)) is not True:raise Rejected('root receipt adapter must verify four target-free state parity receipts and exact model/input/output/helper hashes')
            row['cold_receipt']=copy.deepcopy(receipt);row['cold_status']='COMPLETE';s['reservations'].pop(t['attempt_id'],None);s['cold_active']=None;self.event(s,j,'complete','verified zero-fit cold receipt; failure history preserved')
    def cold_failed_after_exit(self,reason):
        with self.store.transaction() as s:
            t=s['cold_active']
            if not t or 'identity' not in t or process_state(t['identity'],self.lookup)!='exited':raise Rejected('cold exit required')
            row=s['jobs'][t['job_id']];row['failures'].append(dict(kind='cold',attempt_id=t['attempt_id'],reason=str(reason),new_fit_calls=0,time=self.clock()));row['cold_status']='DEFERRED';s['reservations'].pop(t['attempt_id'],None);s['cold_active']=None;self.event(s,t['job_id'],'cold_pending','cold failed; explicit new cold request only, never fit retry')
