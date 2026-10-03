"""Synthetic-only contracts. Never loads a real dataset, teacher or worker."""
import contextlib,hashlib,json,pathlib,subprocess,sys,tempfile,unittest
from unittest.mock import patch
import numpy as np
import torch
import parent_tangent as pt
import lad_map

SOURCE = '''import numpy as np,torch
from torch import nn
def validate_recipe(p): return p
class Expert(nn.Module):
 def __init__(self):
  super().__init__()
  self.backbone=nn.Sequential(nn.Linear(2,2),nn.Tanh())
  self.median_head=nn.Linear(2,1)
  self.auxiliary_head=nn.Linear(2,1)
  self.register_buffer('log_center',torch.tensor(.3,dtype=torch.float64))
  self.double()
 def forward(self,x):
  median=torch.exp(torch.clamp(self.log_center+self.median_head(self.backbone(x)),-25.,25.))
  return torch.stack([median*.8,median,median*1.2],-1)
def _model(d,y,cols,p,seed):
 torch.manual_seed(seed)
 return Expert()
'''
EVIDENCE={}

class FakeBaseline:
    def __init__(self,binding,names):
        self.binding=binding
    def predict(self,x):
        return np.full(len(x),5.),10.+.1*np.asarray(x)[:,0]

def fixtures(arm='body',permutation=None):
    import types
    scope=types.ModuleType('synthetic_expert')
    exec(SOURCE,scope.__dict__)
    ck=[];entries=[]
    for j in range(19):
        recipe=dict(input_features=['a','b'])
        expert=scope._model(2,None,[1],recipe,j)
        ck.append(dict(recipe=recipe,seed=j,state_dict=expert.state_dict(),center=np.zeros(2),scale=np.ones(2)))
        entries.append(dict(member=dict(index=j),coefficient=.65/19,
            serialized_source_sha256=hashlib.sha256(SOURCE.encode()).hexdigest()))
    if permutation is None: permutation=list(range(19))
    return dict(config=dict(arm=arm),names=['a','b'],binding=dict(entries=[entries[j] for j in permutation]),
        checkpoints=[ck[j] for j in permutation],sources=[SOURCE]*19,coefficients=np.full(19,.65/19))

def make_model(arm='body',permutation=None):
    with patch.object(pt,'Baseline',FakeBaseline):
        return pt.ParentTangentModel(**fixtures(arm,permutation))

class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.x=np.array([[-.2,.4],[.1,-.3],[.7,.2]],dtype=float)

    def test_analytic_jvp_central_difference_and_scopes(self):
        model=make_model()
        e=model.experts[0];inputs=model.inputs(self.x,0)
        original={n:p.clone() for n,p in e.named_parameters()}
        for arm,prefix in [('body','backbone.'),('head','median_head.')]:
            names=pt.scope_names(e,arm)
            self.assertTrue(all(n.startswith(prefix) for n in names))
            self.assertFalse(any('auxiliary' in n for n in names))
            analytic=pt.member_jvp(e,inputs,0,arm,3).numpy()
            with torch.no_grad():
                vals=[]
                for sign in (-1,1):
                    for n,p in e.named_parameters():
                        p.copy_(original[n]+(sign*1e-5*pt.direction(0,n,p,3) if n in names else 0))
                    vals.append(pt.median_time(e(inputs)).numpy())
                for n,p in e.named_parameters():p.copy_(original[n])
            numerical=(vals[1]-vals[0])/(2e-5)
            np.testing.assert_allclose(analytic,numerical,rtol=2e-7,atol=2e-9)
        self.assertTrue(all(not p.requires_grad for p in e.parameters()))
        self.assertTrue(all(torch.equal(p,original[n]) for n,p in e.named_parameters()))
        self.assertFalse(e.training)

    def test_direction_values_geometry_and_original_anchor(self):
        model=make_model()
        tensor=next(model.experts[0].parameters())
        d=pt.direction(0,'backbone.0.weight',tensor,0)
        self.assertTrue(torch.equal(d,pt.direction(0,'backbone.0.weight',tensor+999,0)))
        self.assertTrue(torch.equal(d,pt.direction(0,'backbone.0.weight',tensor,0)))
        # Tiny tensors can legitimately have identical random sign vectors.
        # Check ordinal separation on a larger geometry, not a false promise
        # that every pair of 4-sign projections must differ.
        larger=torch.zeros(128,dtype=tensor.dtype)
        self.assertFalse(torch.equal(pt.direction(0,'backbone.0.weight',larger,0),
                                    pt.direction(0,'backbone.0.weight',larger,1)))
        iron,anchor=model.anchor(self.x)
        expected=FakeBaseline({},[]).predict(self.x)[1].copy()
        for j,e in enumerate(model.experts):
            with torch.no_grad():expected+=model.coefficients[j]*pt.median_time(e(model.inputs(self.x,j))).numpy()
        np.testing.assert_array_equal(anchor,expected)
        np.testing.assert_array_equal(model.predict(self.x)[:,1],anchor)
        np.testing.assert_array_equal(iron,np.full(3,5.))

    def test_chunking_and_member_order(self):
        model=make_model()
        a=model.raw_features(self.x,chunk=1)
        b=model.raw_features(self.x,chunk=3)
        permuted=make_model(permutation=list(reversed(range(19))))
        c=permuted.raw_features(self.x,chunk=2)
        np.testing.assert_allclose(a,b,rtol=1e-13,atol=1e-13)
        np.testing.assert_allclose(a,c,rtol=1e-13,atol=1e-13)
        np.testing.assert_array_equal(model.anchor(self.x)[1],permuted.anchor(self.x)[1])

    def test_lad_exact_independent_solution_and_certificate(self):
        # 1D convex piecewise quadratic exact candidates: each kink r_i/a_i
        # and the stationary point within every sign interval.
        a=np.array([.2,.4,.6,-.3])[:,None]
        r=np.array([.7,-.1,.4,.2])
        kinks=np.sort(r/a[:,0]);edges=np.r_[-np.inf,kinks,np.inf]
        candidates=list(kinks)
        for lo,hi in zip(edges[:-1],edges[1:]):
            mid=(hi-1 if np.isneginf(lo) else lo+1 if np.isposinf(hi) else (lo+hi)/2)
            slope=np.mean(a[:,0]*np.sign(a[:,0]*mid-r))
            root=-slope/lad_map.LAMBDA
            if lo<=root<=hi:candidates.append(root)
        objective=lambda b:np.mean(np.abs(r-a[:,0]*b))+.5*lad_map.LAMBDA*b*b
        exact=min(candidates,key=objective)
        beta,cert=lad_map.solve_lad(a,r)
        self.assertTrue(cert['converged'])
        self.assertAlmostEqual(beta[0],exact,places=5)
        self.assertAlmostEqual(cert['objective'],objective(exact),places=7)
        for value,tolerance in [('primal_l2','primal_tolerance'),('dual_l2','dual_tolerance'),
            ('stationarity_beta_l2','stationarity_beta_tolerance'),('stationarity_z_linf','stationarity_z_tolerance')]:
            self.assertLessEqual(cert[value],cert[tolerance])
        self.solver_certificate=cert
        EVIDENCE['independent_tiny_solver_certificate']=cert
        EVIDENCE['independent_exact_beta']=float(exact)

    def test_failed_convergence_is_invalid(self):
        with patch.object(lad_map,'MAX_ITERATIONS',1):
            with self.assertRaises(lad_map.InvalidConvergence) as exc:
                lad_map.solve_lad(np.array([[.2],[.4],[.6]]),np.array([.7,-.1,.4]))
            self.assertFalse(exc.exception.certificate['converged'])

    def test_float32_jvp_dtype_and_saturated_original_clip(self):
        model=make_model();e=model.experts[0].float();x=torch.tensor(self.x,dtype=torch.float32)
        value=pt.member_jvp(e,x,0,'head',0)
        self.assertEqual(value.dtype,torch.float32)
        with torch.no_grad():e.log_center.fill_(100.)
        clipped=pt.member_jvp(e,x,0,'body',0)
        np.testing.assert_array_equal(clipped.numpy(),np.zeros(3,dtype=np.float32))

    def test_stage_loader_is_source_exact_and_binding_valid(self):
        import ast,stage_binding
        meta=json.loads(pathlib.Path(__file__).with_name('SOURCE_BINDINGS.json').read_text(encoding='utf-8-sig'))
        original=ast.parse(pathlib.Path(meta['original_source']).read_text(encoding='utf-8-sig'))
        copied=ast.parse(pathlib.Path(stage_binding.__file__).read_text(encoding='utf-8-sig'))
        for name in ('sha','ih','module','Baseline','load_stage'):
            a=next(n for n in original.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
            b=next(n for n in copied.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
            self.assertEqual(ast.dump(a),ast.dump(b))
        pt.verify_loader_binding()

    @contextlib.contextmanager
    def fake_stage(self):
        fixture=fixtures()
        def loader(config,x,q,names):
            return fixture['binding'],fixture['checkpoints'],fixture['sources'],fixture['coefficients']
        # Synthetic derivative design saves repeated 19-member JVP work in
        # selection-isolation contracts; real streamed derivatives tested above.
        def features(model,x,**kw):
            a=np.zeros((len(x),32));a[:,0]=np.asarray(x)[:,0]+1.;return a
        with patch.object(pt,'Baseline',FakeBaseline),patch.object(pt,'verify_loader_binding'),\
             patch.object(pt,'load_stage',loader),patch.object(pt.ParentTangentModel,'raw_features',features):
            yield

    def test_selection_labels_only_choose_zero_or_converged_solution(self):
        x=self.x;y=np.c_[np.ones(3)*5,np.array([11.,12.,13.])];q=np.array([[.3,.1],[.5,.4]])
        config=dict(arm='body',fit_idx=[0,1,2],query_idx=[3,4])
        solved=[]
        original=pt.solve_lad
        def spy(a,r,**kw):
            out=original(a,r,**kw);solved.append((a.copy(),r.copy(),out[0].copy()));return out
        with self.fake_stage(),patch.object(pt,'solve_lad',spy):
            first=pt.fit_predict(config,x,y,None,q,None,['a','b'],999,selection_y=np.c_[np.ones(2)*5,np.ones(2)*12])
            anchor=first['model'].anchor(q)[1]
            second=pt.fit_predict(config,x,y,None,q,None,['a','b'],123,selection_y=np.c_[np.ones(2)*5,anchor])
        self.assertEqual(len(solved),2)
        for p,q in zip(solved[0],solved[1]):np.testing.assert_array_equal(p,q)
        self.assertEqual(second['selected_settings']['stage'],0)
        self.assertEqual(first['selected_settings']['stage'],1)
        self.assertTrue(second['diagnostics']['solver_certificate']['converged'])
        self.assertEqual(len(first['curves']),2)
        np.testing.assert_allclose(first['diagnostics']['fit_mean_Time'],12.)

    def test_fixed_one_refit_rebuilds_fit_normalization(self):
        config=dict(arm='body',fit_idx=[0,1,2],query_idx=[3,4])
        fixed=dict(arm='body',stage=1,rank=32,direction_seed=pt.DIRECTION_SEED,lambda_l2=.003)
        x=self.x+.2;y=np.c_[np.full(3,5.),np.array([12.,13.,14.])]
        with self.fake_stage():
            out=pt.fit_predict(config,x,y,None,self.x[:2],None,['a','b'],0,selected_settings=fixed)
        self.assertEqual(out['selected_settings']['stage'],1)
        self.assertEqual(out['model'].mean_time,13.)
        self.assertAlmostEqual(out['model'].rms[0],float(np.sqrt(np.mean((x[:,0]+1)**2))))
        self.assertTrue(out['diagnostics']['solver_certificate']['converged'])

    def test_refit_fixed_zero_ignores_solver_and_selection_labels_absent(self):
        config=dict(arm='head',fit_idx=[0,1,2],query_idx=[3,4])
        fixed=dict(arm='head',stage=0,rank=32,direction_seed=pt.DIRECTION_SEED)
        with self.fake_stage(),patch.object(pt,'solve_lad',side_effect=AssertionError('must not solve')),\
            patch.object(pt.ParentTangentModel,'raw_features',side_effect=AssertionError('must not extract')):
            out=pt.fit_predict(config,self.x,np.c_[np.full(3,5.),np.full(3,12.)],None,
                self.x[:2],None,['a','b'],0,selected_settings=fixed)
        self.assertEqual(out['selected_settings']['stage'],0)
        np.testing.assert_array_equal(out['model'].beta,np.zeros(32))
        self.assertIsNone(out['diagnostics']['solver_certificate'])

    def test_nonpositive_serving_fails_closed(self):
        model=make_model()
        model.beta[:]=-1e6
        with self.assertRaises(FloatingPointError):
            model.prediction_from(np.ones(2),np.ones(2),np.ones((2,32)))

    def test_serialization_and_independent_cold_load(self):
        model=make_model('head');model.rms=np.arange(1,33,dtype=float)
        model.beta=np.linspace(0,.01,32);model.mean_time=12.
        expected=model.predict(self.x)
        with tempfile.TemporaryDirectory(dir=pathlib.Path(__file__).parent) as td:
            td=pathlib.Path(td);path=td/'synthetic.pt';model.save(path)
            with patch.object(pt,'Baseline',FakeBaseline):loaded=pt.ParentTangentModel.load(path)
            np.testing.assert_array_equal(expected,loaded.predict(self.x))
            proc=subprocess.run([sys.executable,__file__,'--cold',str(path),str(td/'cold.npy')],
                cwd=pathlib.Path(__file__).parent,capture_output=True,text=True,timeout=60)
            self.assertEqual(proc.returncode,0,proc.stderr)
            np.testing.assert_array_equal(expected,np.load(td/'cold.npy'))

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--cold':
        torch.set_num_threads(1)
        with patch.object(pt,'Baseline',FakeBaseline):cold=pt.ParentTangentModel.load(sys.argv[2])
        np.save(sys.argv[3],cold.predict(np.array([[-.2,.4],[.1,-.3],[.7,.2]])))
    else:
        suite=unittest.defaultTestLoader.loadTestsFromTestCase(Contracts)
        result=unittest.TextTestRunner(verbosity=2).run(suite)
        report=dict(status='SYNTHETIC_CONTRACTS_PASS' if result.wasSuccessful() else 'SYNTHETIC_CONTRACTS_FAIL',
            tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),real_model_loads=0,real_data_loads=0,
            torch_version=torch.__version__,numpy_version=np.__version__,evidence=EVIDENCE)
        pathlib.Path(__file__).with_name('TEST_REPORT.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        sys.exit(0 if result.wasSuccessful() else 1)
