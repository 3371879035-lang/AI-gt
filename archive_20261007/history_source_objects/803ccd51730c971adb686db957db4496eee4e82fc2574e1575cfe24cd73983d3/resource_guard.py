"""Periodic measured guard. No foreign process access or mutation."""
import time
class ResourceDeferred(RuntimeError):pass
class RuntimeResourceViolation(RuntimeError):pass
class PeriodicGuard:
    def __init__(self,free_fn,cpu_fn,logical,clock=time.monotonic,period=1.,cpu_cap=None,minimum_gib=5.9,reserve_gib=5):
        self.free_fn=free_fn;self.cpu_fn=cpu_fn;self.clock=clock;self.period=period;self.cap=min(20,max(0,logical-2)) if cpu_cap is None else min(logical,cpu_cap);self.next_sample=0.;self.samples=[];self.minimum_free=float('inf');self.minimum_gib=minimum_gib;self.reserve_gib=reserve_gib
    def admission(self,additional=1,minimum_gib=None):
        if minimum_gib is None:minimum_gib=self.minimum_gib
        ram=self.free_fn();busy=self.cpu_fn();self.minimum_free=min(self.minimum_free,ram);self.samples.append(dict(kind='admission',time=self.clock(),busy_cores=busy,free_gib=ram,additional_cores=additional))
        if ram<minimum_gib or busy+additional>self.cap:raise ResourceDeferred('Measured admission deferred')
    def check(self):
        ram=self.free_fn();self.minimum_free=min(self.minimum_free,ram)
        if ram<self.reserve_gib:raise RuntimeResourceViolation('RuntimeRAM below configured reserve')
        now=self.clock()
        if now>=self.next_sample:
            busy=self.cpu_fn();self.next_sample=now+self.period;self.samples.append(dict(kind='runtime',time=now,busy_cores=busy,free_gib=ram))
            if busy>self.cap:raise RuntimeResourceViolation('Periodic totalCPU exceeds configured cap')
    def report(self):return dict(cap=self.cap,period_seconds=self.period,samples=self.samples,minimum_free_gib=self.minimum_free,scope='Periodic sampled guard at owned callback/boundedphase boundaries; not continuous guarantee; only owned worker raises')
