import pathlib,json,sys,numpy as np
O=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(O));import full19_decoder as f
with np.load(O/'data/dataset.npz') as z:X=z['X'];names=z['names'].tolist()
a=json.loads((O/'data/warm_experts/dev0/manifest.json').read_text())['selection'];checks=[]
for label,fit,query in [('overlap',a['fit_idx'],a['query_idx'][:-1]+[a['fit_idx'][0]]),('changed_query_order',a['fit_idx'],a['query_idx'][::-1]),('changed_fit_order',a['fit_idx'][::-1],a['query_idx'])]:
 try:f.load_stage(dict(fit_idx=fit,query_idx=query),X[fit],X[query],names)
 except (AssertionError,KeyError):checks.append(label)
 else:raise AssertionError('Invalid row binding accepted')
p=O/'FULL19_ENGINEERING_REPORT.json';r=json.loads(p.read_text());r['negative_scope_checks']=checks;r['trained_cold_load_tests']=json.loads((O/'TRAINED_COLD_LOAD_TEST.json').read_text());r['numerical_metric_tests']=json.loads((O/'FIT_METRIC_TEST_REPORT.json').read_text());r['source_hashes']['test_fit_metric_update.py']=f.sha(O/'test_fit_metric_update.py');r['source_hashes']['test_scope.py']=f.sha(pathlib.Path(__file__));p.write_text(json.dumps(r,indent=2)+'\n','utf-8');print('SCOPE_NEGATIVE_TESTS_PASS')
