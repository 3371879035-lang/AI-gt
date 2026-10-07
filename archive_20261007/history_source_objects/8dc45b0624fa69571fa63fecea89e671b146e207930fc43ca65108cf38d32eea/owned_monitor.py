"""Stdlib async reserve watchdog; exit callback targets THIS worker only.

No task enumeration, kill(pid), terminate foreign handle or fit retries.
Identity uncertainty records error and fails closed at next Python boundary;
native LP is separately bounded45s. Verified low RAM exits current worker74.
"""
import threading,time,os,math
class OwnedMonitor:
    def __init__(self,identity,lookup,free,record,exit_self,period=.1,identity_same=None):
        self.identity=dict(identity);self.lookup=lookup;self.free=free;self.record=record;self.exit_self=exit_self;self.period=period;self.same=identity_same
        self.stop=threading.Event();self.thread=None;self.error=None;self.samples=0;self.minimum=float('inf');self.peak_rss_gib=0.
    def sample(self):
        try:
            observed=self.lookup(self.identity['pid'])
            if observed is None or self.same is None or not self.same(self.identity,observed):raise RuntimeError('Owned monitor exact PID/birth/exe/cmd unknown or changed')
            rss=float(observed['rss_gib']);value=float(self.free())
            if not math.isfinite(rss) or rss<0 or not math.isfinite(value) or value<0:raise ValueError('Unknown/nonfinite RSS or RAM')
            self.peak_rss_gib=max(self.peak_rss_gib,rss)
            self.samples+=1;self.minimum=min(self.minimum,value)
            if value<5:
                payload={'status':'OWNED_LP_RESOURCE_ABORT','minimum_available_GiB':value,'identity':self.identity,'native_LP_may_be_in_progress':True,'automatic_fit_retry':False,'only_own_verified_identity':True}
                try:self.record(payload)
                except BaseException:pass # disk failure cannot disable verified own exit
                self.error=MemoryError('Runtime RAM reserve below5GiB')
                # os._exit has no PID parameter. Actual caller additionally proves
                # identity.pid==os.getpid before start; never exits another process.
                self.exit_self(74);return False
            return True
        except BaseException as e:
            self.error=e
            try:self.record({'status':'OWNED_MONITOR_IDENTITY_OR_SAMPLE_FAILED','identity':self.identity,'error':repr(e),'self_exit_attempted':False,'native_wait_bound_seconds':45,'automatic_fit_retry':False})
            except BaseException:pass
            return False
    def start(self):
        if self.thread is not None:raise RuntimeError('Monitor already started')
        if self.identity['pid']!=os.getpid():raise ValueError('Actual monitor must belong to this process')
        if not self.sample():self.check()
        self.thread=threading.Thread(target=self._run,name='owned-LP-reserve',daemon=True);self.thread.start()
    def _run(self):
        while not self.stop.wait(self.period):
            if not self.sample():return
    def check(self):
        if self.error is not None:raise RuntimeError('Owned asynchronous monitor failed') from self.error
    def close(self):
        self.stop.set()
        if self.thread is not None:self.thread.join(timeout=1)
    def report(self):return {'samples':self.samples,'minimum_available_GiB':self.minimum if self.samples else None,'peak_sampled_own_RSS_GiB':self.peak_rss_gib,'error':repr(self.error) if self.error else None,'period_seconds':self.period,'own_worker_only':True}
