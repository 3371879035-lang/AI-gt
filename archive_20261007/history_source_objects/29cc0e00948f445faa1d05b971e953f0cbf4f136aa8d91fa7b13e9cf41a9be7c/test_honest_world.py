"""Synthetic-only world calibration contracts; actual loader is always patched."""
import contextlib,copy,hashlib,json,pathlib,shutil,subprocess,sys,tempfile,unittest
from unittest.mock import patch
import numpy as np
import torch
import honest_world as hw
from test_contracts import fixtures,FakeBaseline

HERE=pathlib.Path(__file__).resolve().parent
X=np.array([[-.3,.1],[.2,.3],[.4,-.2],[.5,.5],[.6,-.1],[.8,.4]])
Y=np.c_[np.full(6,5.),np.array([11.,12.,13.,14.,15.,16.])]
Q=np.array([[.1,.2],[.4,.6]])
CONFIG=dict(arm='body',fit_idx=list(range(6)),query_idx=[6,7])
CAPTURE=[]

def payloads():
    out=[]
    for w in range(3):
        f=fixtures('body');hold=[2*w,2*w+1];teacher=[r for r in range(6) if r not in hold]
        for ck in f['checkpoints']:
            ck['state_dict']['log_center']=ck['state_dict']['log_center']+.02*w
        binding={**f['binding'],**dict(teacher_fit_idx=teacher,teacher_hold_idx=hold,correction_calibration_idx=hold,
            fit_hash=hw.ih(teacher),teacher_fit_hash=hw.ih(teacher),calibration_fit_hash=hw.ih(teacher),
            current_fit_hash=hw.ih(range(6)),query_hash=hw.ih(hold),current_query_hash=hw.ih([6,7]),
            correction_calibration_hash=hw.ih(hold),world_ordinal=w)}
        out.append(dict(binding=binding,checkpoints=f['checkpoints'],sources=f['sources'],coefficients=f['coefficients']))
    return out

def fake_features(world,x,**kwargs):
    w=world.binding['world_ordinal'];x=np.asarray(x)
    features=np.zeros((len(x),32))
    features[:,0]=1+x[:,0]+w*.1
    features[:,1]=.3+x[:,1]-.05*w
    permutation=world.binding.get('synthetic_permutation',list(range(32)))
    return features[:,permutation]

@contextlib.contextmanager
def fake_stage(ps=None):
    ps=payloads() if ps is None else ps
    def loader(config,x,q,names):return {},copy.deepcopy(ps)
    original=hw.solve_lad
    def spy(phi,r,**kwargs):
        result=original(phi,r,**kwargs)
        CAPTURE.append(dict(phi=phi.copy(),residual=r.copy(),beta=result[0].copy(),certificate=result[1]))
        return result
    with patch.object(hw,'load_world_stage',loader),patch.object(hw,'Baseline',FakeBaseline),\
         patch.object(hw.pt,'Baseline',FakeBaseline),patch.object(hw.pt.ParentTangentModel,'raw_features',fake_features),\
         patch.object(hw,'solve_lad',spy):yield

def fit(y=Y,selection=None,fixed=None,config=CONFIG,ps=None):
    with fake_stage(ps):
        return hw.fit_predict(config,X,y,None,Q,None,['a','b'],999,selection_y=selection,selected_settings=fixed)

FIXED=dict(arm='body',stage=1,rank=32,direction_seed=261003,lambda_l2=.003)

class WorldContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_actual_metadata_only_audit_provenance(self):
        report=json.loads((HERE/'AUDIT_REPORT.json').read_text())
        self.assertEqual(report['status'],'METADATA_SOURCE_HASH_AUDIT_PASS_NO_MODEL_DATA_LOAD')
        self.assertEqual(len(report['worlds']),12)
        self.assertFalse(report['raw_data_read']);self.assertFalse(report['torch_imported'])
        self.assertTrue(all(w['identity_recomputed'] for w in report['worlds']))
        self.assertEqual(hw.sha(HERE/'validated_world_bindings.json'),report['validated_bindings_sha256'])

    def test_partition_hash_scope_and_coverage_fail_closed(self):
        worlds=[p['binding'] for p in payloads()]
        hw.validate_partitions(worlds,range(6),[6,7])
        for kind in ('inheritance','overlap','coverage'):
            broken=copy.deepcopy(worlds)
            if kind=='inheritance':broken[0]['calibration_fit_hash']=hw.ih(range(6))
            elif kind=='overlap':broken[0]['teacher_fit_idx'].append(0)
            else:broken[1]['correction_calibration_idx']=[0,1]
            with self.assertRaises(ValueError):hw.validate_partitions(broken,range(6),[6,7])

    def test_mean_rms_targets_use_each_excluded_block_only(self):
        CAPTURE.clear();out=fit(fixed=FIXED)
        self.assertEqual(len(CAPTURE),3)
        for w,(world,record) in enumerate(zip(out['model'].worlds,CAPTURE)):
            rows=[2*w,2*w+1];raw=fake_features(world,X[rows])
            rms=np.sqrt(np.mean(raw*raw,axis=0));rms=np.where(rms>1e-12,rms,1.)
            np.testing.assert_array_equal(world.rms,rms)
            self.assertEqual(world.mean_time,float(Y[rows,1].mean()))
            np.testing.assert_array_equal(record['phi'],raw/rms)
            _,anchor=world.anchor(X[rows])
            np.testing.assert_array_equal(record['residual'],(Y[rows,1]-anchor)/Y[rows,1].mean())
            self.assertTrue(record['certificate']['converged'])

    def test_teacher_labels_do_not_feed_own_world_solver(self):
        CAPTURE.clear();first=fit(fixed=FIXED);original=copy.deepcopy(CAPTURE)
        changed=Y.copy();changed[2:,1]+=100 # teacher-fit rows of world0 only
        CAPTURE.clear();second=fit(y=changed,fixed=FIXED)
        for key in ('phi','residual','beta'):
            np.testing.assert_array_equal(original[0][key],CAPTURE[0][key])
        self.assertFalse(np.array_equal(original[1]['residual'],CAPTURE[1]['residual']))
        np.testing.assert_array_equal(first['model'].worlds[0].rms,second['model'].worlds[0].rms)

    def test_independently_permuted_world_coordinates_no_alignment(self):
        first=fit(fixed=FIXED)
        ps=payloads()
        for w,p in enumerate(ps):p['binding']['synthetic_permutation']=np.roll(np.arange(32),w+3).tolist()
        second=fit(fixed=FIXED,ps=ps)
        np.testing.assert_allclose(first['prediction'],second['prediction'],rtol=0,atol=2e-7)
        with patch.object(hw,'Baseline',FakeBaseline):
            iron=FakeBaseline({},[]).predict(Q)[0]
        with fake_stage(ps):
            manual=np.c_[iron,np.mean([w.predict(Q)[:,1] for w in second['model'].worlds],axis=0)]
        np.testing.assert_array_equal(second['prediction'],manual)
        self.assertTrue(second['diagnostics']['separate_world_beta'])
        self.assertFalse(second['diagnostics']['parameter_coordinates_mixed'])

    def test_internal_selection_only_zero_vs_all3_converged(self):
        fitted=fit(fixed=FIXED)
        zero=fitted['model'].zero_prediction(Q)
        CAPTURE.clear();yes=fit(selection=fitted['prediction']);fit_records=copy.deepcopy(CAPTURE)
        CAPTURE.clear();no=fit(selection=zero)
        self.assertEqual(yes['selected_settings']['stage'],1)
        self.assertEqual(no['selected_settings']['stage'],0)
        self.assertEqual(len(fit_records),3);self.assertEqual(len(CAPTURE),3)
        for a,b in zip(fit_records,CAPTURE):
            for key in ('phi','residual','beta'):np.testing.assert_array_equal(a[key],b[key])
        self.assertTrue(all(c['solver_certificate']['converged'] for c in yes['curves']))
        np.testing.assert_array_equal(no['prediction'],zero)

    def test_zero_world_and_fixed_zero_never_solve_or_extract(self):
        for arm in ('zero_world','body','head'):
            config={**CONFIG,'arm':arm};fixed={**FIXED,'arm':arm,'stage':0}
            with fake_stage(),patch.object(hw,'solve_lad',side_effect=AssertionError('no solve')),\
                patch.object(hw.pt.ParentTangentModel,'raw_features',side_effect=AssertionError('no extraction')):
                out=hw.fit_predict(config,X,Y,None,Q,None,['a','b'],1,selected_settings=fixed)
            np.testing.assert_array_equal(out['prediction'],out['model'].zero_prediction(Q))
            self.assertTrue(all(np.array_equal(w.beta,np.zeros(32)) for w in out['model'].worlds))

    def test_any_one_world_uncertified_solution_invalidates_committee(self):
        from lad_map import InvalidConvergence
        with fake_stage(),patch.object(hw,'solve_lad',side_effect=InvalidConvergence(dict(converged=False))):
            with self.assertRaises(InvalidConvergence):
                hw.fit_predict(CONFIG,X,Y,None,Q,None,['a','b'],0,selected_settings=FIXED)

    def test_body_head_scope_remains_original_and_worlds_independent(self):
        with fake_stage():
            ps=payloads();worlds=[hw.pt.ParentTangentModel(config=dict(arm='body'),names=['a','b'],**p) for p in ps]
        self.assertEqual(len({id(w.beta) for w in worlds}),3)
        for world in worlds:
            for arm,prefix in [('body','backbone.'),('head','median_head.')]:
                self.assertTrue(all(n.startswith(prefix) for n in hw.pt.scope_names(world.experts[0],arm)))

    def test_save_load_separate_world_state_and_independent_cold(self):
        out=fit(fixed=FIXED);model=out['model']
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            temp=pathlib.Path(temp);path=temp/'synthetic_worlds.pt';model.save(path)
            with fake_stage():loaded=hw.HonestWorldModel.load(path);same=loaded.predict(Q)
            np.testing.assert_array_equal(out['prediction'],same)
            self.assertEqual(len(loaded.worlds),3)
            proc=subprocess.run([sys.executable,__file__,'--cold',str(path),str(temp/'cold.npy')],cwd=HERE,
                capture_output=True,text=True,timeout=60)
            self.assertEqual(proc.returncode,0,proc.stderr)
            np.testing.assert_array_equal(out['prediction'],np.load(temp/'cold.npy'))

    def test_snapshot_prefers_copied_helpers_without_real_load(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            temp=pathlib.Path(temp)
            shutil.copyfile(HERE/'honest_world.py',temp/'honest_world.py')
            helper=json.loads((HERE/'HELPER_BINDINGS.json').read_text(encoding='utf-8-sig'))
            for name in helper:shutil.copyfile(hw.IMPLEMENTATION/name,temp/name)
            proc=subprocess.run([sys.executable,'-c','import honest_world; print(honest_world.IMPLEMENTATION)'],
                cwd=temp,capture_output=True,text=True,timeout=60)
            self.assertEqual(proc.returncode,0,proc.stderr)
            self.assertEqual(pathlib.Path(proc.stdout.strip()),temp)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--cold':
        torch.set_num_threads(1)
        with fake_stage():model=hw.HonestWorldModel.load(sys.argv[2]);prediction=model.predict(Q)
        np.save(sys.argv[3],prediction)
    else:
        suite=unittest.defaultTestLoader.loadTestsFromTestCase(WorldContracts)
        result=unittest.TextTestRunner(verbosity=2).run(suite)
        report=dict(status='SYNTHETIC_PASS' if result.wasSuccessful() else 'SYNTHETIC_FAIL',tests=result.testsRun,
            failures=len(result.failures),errors=len(result.errors),real_model_loads=0,real_data_loads=0,
            mixed_world_parameter_coordinates=False,teacher_world_actual_worker_runs=0)
        (HERE/'TEST_REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
        sys.exit(0 if result.wasSuccessful() else 1)
