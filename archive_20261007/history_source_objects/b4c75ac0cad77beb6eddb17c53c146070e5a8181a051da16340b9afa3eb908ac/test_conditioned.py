import unittest,pickle
import numpy as np
from conditioned_model import create
class ConditionedChecks(unittest.TestCase):
    def sample(self):
        rng=np.random.default_rng(420)
        raw=rng.normal(size=(25,22));base=np.column_stack((300.+5.*raw[:,0],100.+raw[:,1]))
        return np.column_stack((raw,base)),base*np.exp(.01*rng.normal(size=(25,2)))
    def test_coordinates_control_and_fixed(self):
        x,y=self.sample()
        for kind in ('raw','mean','factor'):
            cfg=dict(method='imq_function',conditioning=kind,max_steps=10)
            a=create(cfg);h=a.fit(x[:18],y[:18],selection=(x[18:],y[18:]),fixed=10,seed=1)
            b=create(cfg);b.fit(x[:18],y[:18],selection='malformed unused',fixed=10,seed=1)
            self.assertTrue(np.array_equal(a.predict(x[18:]),b.predict(x[18:])))
            self.assertTrue(np.array_equal(a.predict(x),pickle.loads(pickle.dumps(a)).predict(x)))
            self.assertEqual(a._conditioning(x).shape[1],22 if kind=='raw' else 24)
    def test_baseline_and_fit_coordinates(self):
        x,y=self.sample()
        m=create(dict(method='t2_control'));m.fit(x[:18],y[:18],fixed=0)
        self.assertTrue(np.array_equal(m.predict(x),x[:,-2:]))
        for kind in ('raw','mean','factor'):
            m=create(dict(method='imq_function',conditioning=kind));m.fit(x[:18],y[:18],fixed=0)
            before=m.center.copy();m.predict(x[18:]*np.tile(np.r_[np.ones(22)*100,1,1],(7,1)))
            self.assertTrue(np.array_equal(before,m.center))
