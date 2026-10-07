import tempfile,unittest
import numpy as np
import torch
import architecture,human_model
human_model.activate()
class Tests(unittest.TestCase):
    def test_independent_parameters_and_replay(self):
        rng=np.random.default_rng(904);x=rng.normal(size=(36,4));y=np.exp(4+.1*x[:,0]);ids=np.arange(36)
        g=dict(architecture.DEFAULT,trunk='product',context='library')
        m,t=architecture.fit(g,x[:24],y[:24],ids[:24],904,(x[24:],y[24:],ids[24:]),max_steps=4)
        self.assertEqual(len(m.net.experts),8)
        self.assertIsNot(m.net.experts[0][0].weight,m.net.experts[1][0].weight)
        with tempfile.TemporaryDirectory() as p:
            path=p+'/model.pkl';m.save(path);a=m.predict(x[24:],ids[24:]);b=architecture.Model.load(path).predict(x[24:],ids[24:])
            np.testing.assert_array_equal(a,b)
    def test_no_query_target_or_overlap(self):
        x=np.random.default_rng(904).normal(size=(24,4));y=np.exp(4+.1*x[:,0]);ids=np.arange(24)
        m=architecture.Model(dict(architecture.DEFAULT,context='library'),x,y,ids,904)
        with self.assertRaises(ValueError):m.predict(x[:3],ids[:3])
        with self.assertRaises(TypeError):m.predict(x[:3],query_y=y[:3])
if __name__=='__main__':unittest.main()
