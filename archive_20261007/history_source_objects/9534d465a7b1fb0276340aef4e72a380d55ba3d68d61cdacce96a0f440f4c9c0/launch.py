from common import *
import subprocess,traceback

def main():
    gate,preimport=bind_before_import()
    import psutil
    cpu=psutil.cpu_percent(interval=1);cores=psutil.cpu_count(logical=True);available=cores*(1-cpu/100);ram=available_gib()
    admission=dict(logical_cores=cores,cpu_busy_percent=cpu,estimated_idle_logical_cores=available,available_gib=ram,native_threads_per_arm=1,reserve_available_gib=5,maximum_fits=4,maximum_structural_epochs=144,maximum_exact_LP_calls=1396,core_cap=20,reserved_logical_cores=2)
    if ram<5.9 or available<3:write(REPORTS/'ADMISSION.json',dict(status='DEFERRED_NO_FIT',**admission));return
    mode='parallel' if ram>=7.5 and available>=4 else 'sequential';write(REPORTS/'ADMISSION.json',dict(status='AUTHORIZED_FINITE_LAUNCH',mode=mode,**admission))
    with (HERE/'LAUNCH_STARTED.json').open('x',encoding='utf-8') as marker:json.dump(dict(mode=mode,source_sha256=SOURCE_HASH),marker)
    procs=[];streams=[];results=[]
    def start(arm):
        busy=psutil.cpu_percent(interval=1);idle=cores*(1-busy/100);nowram=available_gib()
        write(REPORTS/(arm+'_ADMISSION.json'),dict(cpu_busy_percent=busy,estimated_idle_logical_cores=idle,available_gib=nowram,core_cap=20,reserved_logical_cores=2,minimum_idle_cores_for_one_arm=3))
        if nowram<5.9 or idle<3:raise RuntimeError('DEFERRED_ARM_CPU_OR_PREIMPORT_RAM')
        folder=REPORTS/arm;folder.mkdir(parents=True,exist_ok=True);out=(folder/'STDOUT.txt').open('w',encoding='utf-8');err=(folder/'STDERR.txt').open('w',encoding='utf-8');streams.extend([out,err])
        proc=subprocess.Popen([sys.executable,'-X','utf8','-B',str(HERE/'SOURCE/worker.py'),'--arm',arm],stdout=out,stderr=err,cwd=HERE);procs.append(proc);return proc
    try:
        if mode=='parallel':
            active=[(arm,start(arm)) for arm in ('additive','interaction')]
            for arm,proc in active:results.append(dict(arm=arm,returncode=proc.wait()))
        else:
            for arm in ('additive','interaction'):
                proc=start(arm);code=proc.wait();results.append(dict(arm=arm,returncode=code))
                if code:break
    finally:
        # Finish only children created here if later admission fails; do not touch unrelated work.
        for proc in procs:
            if proc.poll() is None:proc.wait()
        for stream in streams:stream.close()
    write(REPORTS/'PROCESS_RESULTS.json',dict(results=results,no_other_process_touched=True))
    if len(results)!=2 or any(r['returncode'] for r in results):raise RuntimeError('Engineering child failed or secondarm deferred; no automatic retry')
    reports={arm:json.loads((REPORTS/arm/'REPORT.json').read_text('utf-8')) for arm in ('additive','interaction')}
    if sum(r['actual_fits'] for r in reports.values())!=4:raise ValueError('Actual fit allocation')
    compact=dict(status='PAIRED_DEV0_ENGINEERING_PASS_PENDING_ROOT_REVIEW',mode=mode,local_only=True,all_development_reused=True,outer_targets_decoded=False,outer_scored=False,actual_fits=4,maximum_structural_epochs=144,maximum_exact_LP_calls=1396,actual_structural_epochs=sum(r['actual_structural_epochs'] for r in reports.values()),actual_exact_LP_calls=sum(r['actual_LP_calls'] for r in reports.values()),source_sha256=SOURCE_HASH,arms={arm:dict(selected_settings=r['selected_settings'],parent_inner_min=r['selection_W07_inner_min'],cold_initial_inner_min=r['cold_initial_inner_min'],selected_inner_min=r['selected_inner_min'],refit_initial_fit_min=r['refit_curves'][0]['fit_time_mae_min'],refit_final_fit_min=r['refit_curves'][-1]['fit_time_mae_min'],same_process_bitwise=r['same_process_bitwise'],fresh_process_bitwise=r['fresh_process_bitwise'],Iron_bitwise=r['Iron_bitwise'],min_available_gib=r['min_available_gib'],max_rss_gib=r['max_rss_gib'],report_sha256=sha(REPORTS/arm/'REPORT.json')) for arm,r in reports.items()})
    write(HERE/'COMPACT/PAIRED.json',compact);print(json.dumps(dict(status=compact['status'],mode=mode,arms={arm:v['selected_inner_min'] for arm,v in compact['arms'].items()})),flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:write(REPORTS/'LAUNCH_ERROR.json',dict(status='FAIL_CLOSED_NO_RETRY',error=str(e),traceback=traceback.format_exc(),outer_scored=False));raise
