"""Finite GENERATED LP/interface/cold contracts; resource-gated before NumPy."""
import json,os,ctypes,time,tempfile,hashlib,warnings
from pathlib import Path
import main
HERE=Path(__file__).resolve().parent
def cpu_busy():
    if os.name!='nt':return os.cpu_count() # fail closed on unsupported surface
    class FT(ctypes.Structure):_fields_=[('low',ctypes.c_ulong),('high',ctypes.c_ulong)]
    def snapshot():
        a,b,c=FT(),FT(),FT()
        if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(a),ctypes.byref(b),ctypes.byref(c)):raise OSError('CPU')
        return [v.low+(v.high<<32) for v in (a,b,c)]
    a=snapshot();time.sleep(1);b=snapshot();d=[y-x for x,y in zip(a,b)];total=d[1]+d[2]
    if total<=0:raise ValueError('CPU counter')
    import math
    return math.ceil((os.cpu_count() or 1)*(1-d[0]/total))
report={'scope':'GENERATED only','actual_official_fits':0,'actual_target_decodes':0,'actual_checkpoint_loads':0,'source_sha256':hashlib.sha256((HERE/'main.py').read_bytes()).hexdigest(),'preimport_available_GiB':main.available_gib(),'busy_logical':cpu_busy(),'cap':min(20,(os.cpu_count() or 1)-2),'checks':[]}
def check(name,value):
    report['checks'].append({'name':name,'PASS':bool(value)})
    if not value:raise AssertionError(name)
try:
    if report['preimport_available_GiB']<5.9 or report['busy_logical']+1>report['cap']:
        report['status']='DEFERRED_RESOURCE_GATE'
    else:
        np,_,_=main.dependencies();names=['total_press_diff','fuel_rate']+['field'+str(i) for i in range(20)]
        rng=np.random.default_rng(6);x=rng.normal(size=(24,22));p=np.c_[np.linspace(400,600,24),np.full(24,120.)]
        y=p.copy();y[:,0]+=8*np.sin(x[:,0])+4*x[:,1];query=x[::3].copy();qp=p[::3].copy();sy=y[::3].copy()
        fits={}
        for arm in ('free','ordered'):
            with warnings.catch_warnings(record=True) as captured:
                fit=main.fit_predict({'arm':arm},x,y,p,query,qp,names,main.SEED,selection_y=sy)
            fits[arm]=fit
            check(arm+'_LP_certificate',fit['diagnostics']['LP_status']==0 and fit['diagnostics']['KKT_residual']<1e-6)
            check(arm+'_Time_copy',np.array_equal(fit['prediction'][:,1],qp[:,1]))
            check(arm+'_positive_finite',np.isfinite(fit['prediction']).all() and (fit['prediction']>0).all())
            check(arm+'_parent_initial',fit['curves'][0]['fit_Iron_MAE_t']==float(np.mean(abs(p[:,0]-y[:,0]))))
            refit=main.fit_predict({'arm':arm},x,y,p,query,qp,names,main.SEED,selected_settings=fit['selected_settings'])
            check(arm+'_own_refit',np.array_equal(refit['prediction'],fit['prediction']))
            with tempfile.TemporaryDirectory(dir=HERE) as temp:
                path=Path(temp)/'model.json';fit['terminal_model'].save(path);cold=main.Model.load(path)
                check(arm+'_cold',np.array_equal(cold.predict(query,qp),fit['terminal_model'].predict(query,qp)))
                check(arm+'_serialized_arm',cold.config['arm']==arm)
            report.setdefault('solver_warnings',[]).extend(str(w.message) for w in captured)
        ordered=fits['ordered']['terminal_model'];g,h=main.shape_constraints(ordered)
        check('ordered_constraints',np.max(g@ordered.theta-h)<1e-6)
        check('shared_preparation',fits['free']['diagnostics']['knots']==fits['ordered']['diagnostics']['knots'])
        check('capacity_equal',fits['free']['diagnostics']['vertices']==fits['ordered']['diagnostics']['vertices'])
        parentgrid=np.c_[np.linspace(200,800,121),np.full(121,120.)];xgrid=np.repeat(query[:1],121,0)
        served=ordered.predict(xgrid,parentgrid)[:,0]
        check('ordered_served_grid_including_tails',np.min(np.diff(served))>=-1e-6)
        pp=qp.copy();pp[:,0]+=.001;pm=qp.copy();pm[:,0]-=.001
        derivative=(ordered.predict(query,pp)[:,0]-ordered.predict(query,pm)[:,0])/.002
        check('ordered_FD_nonnegative',np.min(derivative)>=-1e-6)
        report['status']='PASS';report['generated_fit_calls']=4;report['max_generated_LPs']=4
        report['runtime_end_available_GiB']=main.available_gib()
except Exception as e:
    report['status']='FAIL';report['error']=repr(e)
finally:
    (HERE/'GENERATED_NUMERIC_REPORT.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({'status':report['status'],'checks':len(report['checks']),'RAM':report['preimport_available_GiB'],'busy':report['busy_logical']}))
if report['status']=='FAIL':raise SystemExit(1)
