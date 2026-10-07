import tempfile,unittest
from pathlib import Path
import numpy as np
from paired_model import DEFAULT,PairedModel
from verification_worker import FIELDS,load_blind,frozen_refit

def fixture():
    r=np.random.default_rng(11);n=12;q=3;x=r.normal(size=(n,22));y=125+r.normal(size=n);p=y+r.normal(size=n)
    d={'fit_x':x,'fit_y':y,'fit_parent':p,'fit_parts':p[:,None]+r.normal(size=(n,8)),
       'fit_ids':np.arange(n).astype(str),'fit_sizes':np.full(n,8.),'query_x':r.normal(size=(q,22)),
       'query_parent':125+r.normal(size=q),'query_parts':125+r.normal(size=(q,8)),'query_ids':np.arange(50,50+q).astype(str)}
    for k in ('x','y','parent','parts','ids','sizes'):d['aug_'+k]=np.concatenate([d['fit_'+k]]*3)
    d['aug_sizes']=np.r_[np.full(n,8.),np.full(n,6.),np.full(n,9.)]
    d['fit_iron']=800+2*d['fit_y'];d['aug_iron']=np.tile(d['fit_iron'],3)
    return d

class VerificationChecks(unittest.TestCase):
    def test_reject_all_unexpected_query_targets(self):
        for field in ('query_y','outer_y','query_time','query_iron','outer_iron','answer'):
            d=fixture();d[field]=np.ones(3)
            with tempfile.TemporaryDirectory() as td:
                path=Path(td)/'data.npz';np.savez_compressed(path,**d)
                with self.assertRaises(ValueError):load_blind(path)
    def test_frozen_choice_deterministic_and_replay(self):
        d=fixture();g=dict(DEFAULT,head='finite_size',supervision='paired_consistency',family='attention',pc=False)
        m,a=frozen_refit(g,d,21,2,1.);_,b=frozen_refit(g,d,21,2,1.)
        np.testing.assert_array_equal(a,b)
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'model.pkl';m.save(path)
            np.testing.assert_array_equal(a,PairedModel.load(path).predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']))
    def test_outer_query_identity_rejected(self):
        d=fixture();d['query_ids'][0]=d['fit_ids'][0]
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'data.npz';np.savez_compressed(path,**d)
            with self.assertRaises(ValueError):load_blind(path)
    def test_no_query_labels_needed(self):
        d=fixture();self.assertEqual(set(d),FIELDS)
        _,a=frozen_refit(DEFAULT,d,22,2,0.)
        np.testing.assert_array_equal(a,d['query_parent'])

    def test_measurement_blind_refit_and_replay(self):
        from measurement_model import DEFAULT,MeasurementModel
        d=fixture();g=dict(DEFAULT,family='measurement_attention',input='observed_contrast')
        m,a=frozen_refit(g,d,22,2,1.);_,b=frozen_refit(g,d,22,2,1.)
        np.testing.assert_array_equal(a,b)
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'model.pkl';m.save(path)
            np.testing.assert_array_equal(a,MeasurementModel.load(path).predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']))

    def test_factor_blind_refit_and_replay(self):
        from factor_model import DEFAULT,FactorModel
        d=fixture();g=dict(DEFAULT,input='whitened',pc=True)
        m,a=frozen_refit(g,d,22,2,1.);_,b=frozen_refit(g,d,22,2,1.)
        np.testing.assert_array_equal(a,b)
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'model.pkl';m.save(path)
            np.testing.assert_array_equal(a,FactorModel.load(path).predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']))

    def test_drift_blind_refit_and_replay(self):
        from drift_model import DEFAULT,DriftModel
        d=fixture();g=dict(DEFAULT,pc=True)
        m,a=frozen_refit(g,d,22,2,1.);_,b=frozen_refit(g,d,22,2,1.)
        np.testing.assert_array_equal(a,b)
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'model.pkl';m.save(path)
            np.testing.assert_array_equal(a,DriftModel.load(path).predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']))

    def test_joint_blind_refit_and_replay(self):
        from joint_model import DEFAULT,JointModel
        d=fixture();g=dict(DEFAULT,family='joint_attention',target='coupled_rate')
        m,a=frozen_refit(g,d,22,2,1.);_,b=frozen_refit(g,d,22,2,1.)
        np.testing.assert_array_equal(a,b)
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'model.pkl';m.save(path)
            np.testing.assert_array_equal(a,JointModel.load(path).predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']))

    def test_official_auxiliary_labels_excluded_from_query(self):
        d=fixture();d['query_iron']=np.ones(3)
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'data.npz';np.savez_compressed(path,**d)
            with self.assertRaises(ValueError):load_blind(path)

if __name__=='__main__':unittest.main(verbosity=2)



