import ctypes,pathlib,json,hashlib,importlib.util,tempfile,time
P=pathlib.Path(__file__).resolve().parent
class S(ctypes.Structure):
    _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
s=S();s.length=ctypes.sizeof(s);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
if s.avail/2**30<5.9:raise MemoryError('No synthetic admission')
spec=importlib.util.spec_from_file_location('_synthetic_symbolic',P/'main.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);np=m.np
start=time.monotonic();r=np.random.default_rng(19);x=r.normal(size=(96,4));x[:,3]=r.integers(3,size=96);names=['a','b','c','spout_no'];y=np.c_[400+10*x[:,0],80+3*x[:,0]+2*np.tanh(x[:,1])*x[:,2]];parent=np.c_[np.full(96,410.),np.full(96,85.)];results={}
with tempfile.TemporaryDirectory(dir=P) as tmp:
    for arm in ('random_search','evolution'):
        v=m.fit_predict({'arm':arm},x[:72],y[:72],parent[:72],x[72:],parent[72:],names,37,selection_y=y[72:]);results[arm]=v
        assert len(v['curves'])==25 and v['diagnostics']['candidate_fits']==384
        assert np.array_equal(v['prediction'][:,0],parent[72:,0])
        assert all(row['smooth_objective_end']<=row['smooth_objective_start']+1e-8 for row in v['curves'][1:])
        learn=v['learned_model'];p=pathlib.Path(tmp)/(arm+'.json');learn.save(p);assert np.array_equal(m.Model.load(p).predict(x[72:],parent[72:]),learn.predict(x[72:],parent[72:]))
        whole=learn.predict(x[72:],parent[72:]);parts=np.r_[learn.predict(x[72:81],parent[72:81]),learn.predict(x[81:],parent[81:])];assert np.allclose(whole,parts,rtol=0,atol=1e-12)
        settings={**v['selected_settings'],'epochs':3};own=m.fit_predict({'arm':arm},x,y,parent,x[72:],parent[72:],names,37,selected_settings=settings)
        assert len(own['curves'])==4 and own['diagnostics']['candidate_fits']==48 and own['diagnostics']['fit_rows']==96
        zero=m.fit_predict({'arm':arm},x,y,parent,x[72:],parent[72:],names,37,selected_settings={**settings,'epochs':0});assert zero['learned_model'] is None and zero['diagnostics']['candidate_fits']==0 and np.array_equal(zero['prediction'],parent[72:])
    a,b=[results[k] for k in ('random_search','evolution')];assert a['curves'][1]==b['curves'][1]
    assert a['diagnostics']['supervised_lineage_trace'][1]['population_hash']!=b['diagnostics']['supervised_lineage_trace'][1]['population_hash']
    for v in results.values():
        for tr in v['diagnostics']['supervised_lineage_trace']:
            assert all(q['nodes']<=60 for q in tr['candidate_lineage'])
report=dict(status='SYNTHETIC_ONLY_PASS',contract_groups=8,source_sha256=hashlib.sha256((P/'main.py').read_bytes()).hexdigest(),seconds=time.monotonic()-start,initial_available_gib=s.avail/2**30,real_data_models_labels_loaded=False,benefit_established=False,checks=['24generations384candidates','matched first generation','active guided lineage','IRLS descent','ownfit rebuild','origin0 no candidatefit','learned JSON persistence','querybatch invariance and Iron unchanged'])
(P/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2),'utf-8');print(json.dumps(report))
