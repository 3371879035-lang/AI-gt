"""Tiny tests, not competition validation. No result files are written."""
import importlib.util
from pathlib import Path
import pickle
import unittest
import numpy as np
from rfm_model import create


def fixture():
    rng=np.random.default_rng(802)
    x=rng.normal(size=(30,5))
    t=100+8*np.sin(x[:,0]+x[:,1])+3*x[:,2]*x[:,3]
    i=300+1.2*(t-100)+5*x[:,2]+2*x[:,0]*x[:,4]
    return x,np.column_stack([i,t])


class TestCrossfit(unittest.TestCase):
    def test_old_control_byte_exact(self):
        source=Path(__file__).resolve().parent.parent/"rfm_model.py"
        spec=importlib.util.spec_from_file_location("historical_rfm",source)
        old=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        x,y=fixture()
        for mode in ["fixed","diagonal","full","coupled"]:
            cfg={"mode":mode,"iterations":3,"kernel":"rbf"}
            a,b=old.create(cfg),create({**cfg,"crossfit":False})
            a.fit(x,y,selection=(x[:4],y[:4]),seed=7)
            b.fit(x,y,selection=(x[:4],y[:4]),seed=7)
            np.testing.assert_array_equal(a.predict(x),b.predict(x))
            np.testing.assert_array_equal(a.metric,b.metric)
            self.assertEqual(a.steps,b.steps)

    def test_teacher_support_and_held_labels_isolation(self):
        x,y=fixture()
        cfg={"crossfit":True,"mode":"full","iterations":3}
        a=create(cfg)
        a.fit(x,y,fixed=3,seed=2)
        for row in a.teacher_partitions:
            self.assertEqual(set(row["support"])&set(row["held"]),set())
            self.assertEqual(set(row["support"])|set(row["held"]),set(range(len(x))))
        held=a.teacher_partitions[0]["held"]
        perturbed=y.copy()
        perturbed[held]*=1.9
        b=create(cfg)
        b.fit(x,perturbed,fixed=3,seed=2)
        ta,tb=a._teachers[0][0],b._teachers[0][0]
        for attr in ["metric","alpha","beta","x_mean","x_scale","y_scale"]:
            np.testing.assert_array_equal(getattr(ta,attr),getattr(tb,attr))
        np.testing.assert_array_equal(ta.gradient_standardized(ta._standardize(x[held])),tb.gradient_standardized(tb._standardize(x[held])))

    def test_fixed_ignores_query_and_selection_trajectory_invariant(self):
        x,y=fixture()
        cfg={"crossfit":True,"mode":"diagonal","iterations":3}
        a,b=create(cfg),create(cfg)
        a.fit(x,y,fixed=3,selection=(x[:4],y[:4]))
        b.fit(x,y,fixed=3,selection={"garbage":None})
        np.testing.assert_array_equal(a.predict(x),b.predict(x))
        c,d=create(cfg),create(cfg)
        rc=c.fit(x[:24],y[:24],selection=(x[24:],y[24:]))
        rd=d.fit(x[:24],y[:24],selection=(x[24:]*1000,y[24:]*2))
        for u,v in zip(rc["curves"],rd["curves"]):
            self.assertEqual(u["eigenvalues"],v["eigenvalues"])
            self.assertEqual(u["train_score"],v["train_score"])
        self.assertEqual(c.steps,1+int(np.argmax([r["selection_score"] for r in rc["curves"]])))

    def test_gradient_psd_and_real_metric_change(self):
        x,y=fixture()
        for kernel in ["rbf","laplace"]:
            m=create({"crossfit":True,"mode":"full","kernel":kernel})
            result=m.fit(x,y,fixed=3)
            self.assertGreaterEqual(np.linalg.eigvalsh(m.metric).min(),0.03-1e-10)
            self.assertGreater(result["curves"][1]["metric_change"],1e-5)
            z=m._standardize(x[:2]+0.123)
            g=m.gradient_standardized(z)
            for feature in range(5):
                dz=np.zeros_like(z)
                dz[:,feature]=1e-5
                numerical=(m._latent(z+dz)-m._latent(z-dz))/(2e-5)
                np.testing.assert_allclose(g[:,:,feature],numerical,atol=2e-6,rtol=2e-5)

    def test_task_specific_masks_pickle_and_common_step(self):
        x,y=fixture()
        masks=[[0,2,4],[0,1,2,3]]
        cfg={"crossfit":True,"mode":"full","metric_scope":"per_target","field_masks":masks,"iterations":3}
        m=create(cfg)
        result=m.fit(x[:24],y[:24],selection=(x[24:],y[24:]))
        for head,model in enumerate(m.models):
            outside=sorted(set(range(5))-set(masks[head]))
            np.testing.assert_array_equal(model.beta[outside],0)
            np.testing.assert_array_equal(model.metric[outside],0)
            self.assertGreaterEqual(np.linalg.eigvalsh(model.metric).min(),-1e-10)
            self.assertEqual(model.steps,m.steps)
        best=1+int(np.argmax([r["selection_score"] for r in result["curves"]]))
        self.assertEqual(best,m.steps)
        restored=pickle.loads(pickle.dumps(m))
        np.testing.assert_array_equal(m.predict(x),restored.predict(x))
        fixed=create(cfg)
        fixed.fit(x[:24],y[:24],fixed=m.steps,selection={"bad":None})
        np.testing.assert_array_equal(m.predict(x),fixed.predict(x))
        self.assertTrue((m.predict(x)>0).all())

    def test_invalid_masks_and_iteration_budget(self):
        x,y=fixture()
        for fields in [[0,0],[0,5],[]]:
            m=create({"crossfit":True,"fields":fields})
            with self.assertRaises(ValueError):
                m.fit(x,y,fixed=2)
        m=create({"crossfit":True})
        with self.assertRaises(ValueError):
            m.fit(x,y,fixed=6)


if __name__=="__main__":
    unittest.main(verbosity=2)
