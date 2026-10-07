"""SOURCE ONLY exclusive-member analytical geometry threads; no forward AD.

Thread paths never invoke torch.func.jvp. Model state is swapped only for one
exclusive member job; job BODY leaves are private; canonical parent reduction.
"""
import concurrent.futures as cf
import os
import threading
import time
import psutil
import torch
import parallel_geometry as resources
from source_factory_parallel import tensor_hash


class ThreadGeometry:
    def __init__(self,analytic,workers=None):
        if workers is not None and (type(workers) is not int or workers<1):raise ValueError('positive thread count or automatic free-core mode')
        self.analytic=analytic;self.view=analytic.view;self.requested=(os.cpu_count() or 1) if workers is None else workers;self.pool=None
        self.locks=analytic.member_locks
        self.api_lock=analytic.round_lock;self.snapshots={};self.threads=set();self.job_count=0
        self.max_buffer_budget=0;self.min_available=resources.free_memory()
        self.cpu_previous=psutil.cpu_times(percpu=True);self.own_previous=psutil.Process().cpu_times();self.time_previous=time.monotonic()
        self.admission_history=[]
        for b in range(3):
            for o in range(19):
                expert=self.view.experts[b][o]
                self.snapshots[(b,o)]=(tensor_hash({**dict(expert.named_parameters()),**dict(expert.named_buffers())}),
                                      tuple((n,id(t),t.data_ptr()) for n,t in [*expert.named_parameters(),*expert.named_buffers()]))

    def _estimate(self,x):
        peak=0
        for b in range(3):
            for o in range(19):
                p=self.analytic.recipes[b][o];channels=len(p['input_features'])+len(p['pair_names'] or [])
                state=sum(t.numel()*t.element_size() for t in [*self.view.frozen[b][o].values(),*self.view.buffers[b][o].values()])
                direction=sum(t.numel()*t.element_size() for d in self.analytic.directions[(b,o)] for t in d.values())
                # Explicit conservative SOURCE estimate, not a measured actual
                # graph peak: base64MiB + state/leaves + direction/head graph.
                graph=len(x)*channels*p['width']*(p['depth']+4)*8*64
                peak=max(peak,64*1024**2+4*state+direction+graph)
        return peak

    def __enter__(self):
        if torch.get_num_threads()!=1:raise ValueError('caller must set torch intraop1 before threads')
        self.workers=min(self.requested,os.cpu_count() or 1)
        if resources.free_memory()<resources.RESERVE+64*1024**2:raise RuntimeError('DEFER: thread admission reserve')
        self.pool=cf.ThreadPoolExecutor(self.workers,thread_name_prefix='analytic-member')
        return self

    def _free_core_cap(self):
        current=psutil.cpu_times(percpu=True);own=psutil.Process().cpu_times();now=time.monotonic();elapsed=now-self.time_previous
        idle=0.;observed=0
        for before,after in zip(self.cpu_previous,current):
            total=sum(max(0.,getattr(after,n)-getattr(before,n)) for n in after._fields if n not in ('guest','guest_nice'))
            if total>0:
                quiet=max(0.,after.idle-before.idle)+max(0.,getattr(after,'iowait',0)-getattr(before,'iowait',0))
                idle+=quiet/total;observed+=1
        own_cores=max(0.,(own.user-self.own_previous.user)+(own.system-self.own_previous.system))/max(elapsed,1e-9)
        self.cpu_previous=current;self.own_previous=own;self.time_previous=now
        # Add this process's prior consumption back so its own successful round
        # does not incorrectly classify its workers as foreign CPU pressure.
        capacity=max(1,min(self.workers,int(idle+own_cores))) if observed else self.workers
        return capacity,dict(observed_cores=observed,idle_core_equivalents=idle,own_core_equivalents=own_cores)

    def __exit__(self,*args):
        self.pool.shutdown(wait=True,cancel_futures=True);self.pool=None

    def _state(self,b,o):
        expert=self.view.experts[b][o]
        return (tensor_hash({**dict(expert.named_parameters()),**dict(expert.named_buffers())}),
                tuple((n,id(t),t.data_ptr()) for n,t in [*expert.named_parameters(),*expert.named_buffers()]))

    def _member_job(self,theta,x,b,o,wa,wd):
        # Separate thread caller cannot run the same member concurrently.
        if not self.locks[(b,o)].acquire(blocking=False):raise RuntimeError('exclusive member admission violated')
        try:
            if self._state(b,o)!=self.snapshots[(b,o)]:raise RuntimeError('immutable model state before member changed')
            body={f'{b}/{o}/{n}':theta[f'{b}/{o}/{n}'].detach().clone().requires_grad_(wa is not None) for n in self.view.frozen[b][o] if n.startswith('backbone.')}
            self.threads.add(threading.get_ident())
            if wa is None:
                with torch.no_grad():a,r=self.analytic.member_geometry(body,x,b,o)
                result=(a.detach(),r.detach(),None)
            else:
                with torch.enable_grad():g=self.analytic.member_vjp(body,x,b,o,wa,wd)
                result=(None,None,{n:v.detach() for n,v in g.items()})
            if torch.get_num_threads()!=1:raise RuntimeError('intraop thread contract changed')
            if resources.free_memory()<resources.RESERVE:raise RuntimeError('DEFER: analytical member reserve')
            return result
        finally:
            restored=self._state(b,o)==self.snapshots[(b,o)]
            self.locks[(b,o)].release()
            if not restored:raise RuntimeError('functional_call member state was not restored')

    def _jobs(self,theta,x,wa=None,wd=None):
        if self.pool is None:raise RuntimeError('explicit thread pool context required')
        if set(theta)!=set(self.view.body_keys):raise ValueError('mutable BODY whitelist')
        if x.device.type!='cpu':raise ValueError('CPU only')
        # Concurrent public operations on this view are rejected; they could
        # otherwise overlap member module swapping even with private leaves.
        if not self.api_lock.acquire(blocking=False):raise RuntimeError('exclusive geometry round already running')
        pending={};result=[];active=[]
        try:
            # One private immutable round snapshot prevents member jobs from
            # sampling different caller BODY revisions as they are scheduled.
            original_revision=tensor_hash(theta)
            snapshot_bytes=sum(t.numel()*t.element_size() for t in theta.values())
            budget=self._estimate(x);self.max_buffer_budget=max(self.max_buffer_budget,budget)
            core_cap,cores=self._free_core_cap()
            admitted=min(core_cap,max(0,(resources.free_memory()-resources.RESERVE-64*1024**2-snapshot_bytes)//budget))
            if admitted<1:raise RuntimeError('DEFER: per-thread conservative buffer admission')
            self.admission_history.append(dict(admitted=admitted,buffer_bytes_per_worker=budget,snapshot_bytes=snapshot_bytes,**cores))
            round_theta={n:t.detach().clone() for n,t in theta.items()}
            round_x=x.detach().clone();round_wa=None if wa is None else wa.detach().clone();round_wd=None if wd is None else wd.detach().clone()
            for i,(b,o) in enumerate((b,o) for b in range(3) for o in range(19)):
                if i>=admitted:result.append(pending.pop(i-admitted).result())
                free=resources.free_memory();self.min_available=min(self.min_available,free)
                if free<resources.RESERVE+64*1024**2:raise RuntimeError('DEFER: thread buffer reserve changed')
                future=self.pool.submit(self._member_job,round_theta,round_x,b,o,round_wa,round_wd);pending[i]=future;active.append(future)
            for i in sorted(pending):result.append(pending[i].result())
            if tensor_hash(theta)!=original_revision:raise RuntimeError('caller BODY revision changed during geometry round')
            self.job_count+=57
            return result
        except BaseException:
            for future in active:future.cancel()
            # Drain own already-running jobs BEFORE releasing the round lock,
            # so a caller catching the error cannot overlap old model swaps.
            cf.wait(active)
            raise
        finally:self.api_lock.release()

    def components(self,theta,x):
        results=self._jobs(theta,x);fixed=self.view.fixed_time(x);anchors=[];responses=[]
        for b in range(3):
            a=fixed[:,b].to(torch.float64);r=torch.zeros((len(x),32),dtype=torch.float64)
            for o in range(19):
                value,tangent,_=results[b*19+o];c=self.view.coefficients[b,o].to(torch.float64)
                a=a+c*value;r=r+c*tangent
            anchors.append(a);responses.append(r)
        return torch.stack(anchors,1),torch.stack(responses,1)

    def view_geometry(self,theta,x):
        norm=self.view.normalization
        if norm is None:raise ValueError('fixed normalization required')
        a,r=self.components(theta,x)
        return a.mean(1),(norm['mean_time']*r/norm['rms']/3).reshape(len(x),96)

    def geometry_vjp(self,theta,x,wa,wd):
        result={n:torch.zeros_like(t) for n,t in theta.items()}
        for _,_,gradient in self._jobs(theta,x,wa,wd):
            for n,g in gradient.items():result[n]=result[n]+g
        return result

    def status(self):
        return dict(workers=self.workers,observed_thread_ids=len(self.threads),jobs=self.job_count,intraop_threads=torch.get_num_threads(),
                    max_estimated_buffer_bytes_per_worker=self.max_buffer_budget,min_observed_available_bytes=self.min_available,
                    admission_history=self.admission_history,
                    all_member_states_restored=all(self._state(b,o)==self.snapshots[(b,o)] for b in range(3) for o in range(19)))
