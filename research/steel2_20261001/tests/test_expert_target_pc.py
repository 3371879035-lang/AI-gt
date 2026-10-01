import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
import tempfile
import numpy as np
from expert_target_pc import fit_predict,ExpertTargetPC
from worker import feature_inputs,save,sha


class ExpertPCInputs(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42);self.x=rng.normal(size=(40,25));self.x[:,4]=np.arange(40)%2
        self.names=['a','b','c','d','spout_no']+[f'expert_{j:02d}_contrast' for j in range(19)]+['actual_baseline_contrast']
        self.p=np.tile([500.,120.],(40,1));self.y=self.p*(1+.03*self.x[:,5:7]);self.q=self.x[:7].copy();self.qp=self.p[:7]

    def test_representation_source_and_restore(self):
        c={'attention':True,'readout':'unrolled'};f={'epochs':5,**c}
        a=fit_predict(c,self.x,self.y,self.p,self.q,self.qp,self.names,4,selected_settings=f)
        changed=self.q.copy();changed[:,:4]+=100
        np.testing.assert_array_equal(a['prediction'],a['model'].predict(changed,self.qp))
        self.assertEqual(a['model'].groups[:20],[[j] for j in range(20)])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.pt';a['model'].save(p)
            np.testing.assert_array_equal(a['prediction'],ExpertTargetPC.load(p).predict(self.q,self.qp))
        b=fit_predict(c,self.x,self.y,self.p,-self.q,self.qp,self.names,4,selected_settings=f)
        np.testing.assert_array_equal(a['train_prediction'],b['train_prediction'])

    def test_feature_loader_rejects_wrong_rows_and_parent(self):
        a,b,tr,va=np.array([0,1]),np.array([2]),np.array([0,1,2]),np.array([3])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'f.npz';m=Path(d)/'m.json'
            content=dict(selection_train_idx=a,selection_valid_idx=b,train_idx=tr,valid_idx=va,
                selection_train_oof=np.zeros((2,20)),selection_valid=np.zeros((1,20)),outer_train_oof=np.zeros((3,20)),outer_valid=np.zeros((1,20)),names=np.asarray(self.names[5:]))
            np.savez_compressed(p,**content);save(m,{'feature_sha256':sha(p),'parent_prediction_sha256':'p','parent_recipe_hash':'r'})
            f=dict(feature_path=str(p),feature_hash=sha(p),feature_metadata_path=str(m),feature_metadata_hash=sha(m),parent_hash='p',parent_recipe_hash='r')
            result=feature_inputs(f,self.x[:,:5],self.names[:5],a,b,tr,va);self.assertEqual(result[0].shape,(2,25))
            with self.assertRaises(ValueError):feature_inputs(f,self.x[:,:5],self.names[:5],a[::-1],b,tr,va)
            f['parent_hash']='different'
            with self.assertRaises(ValueError):feature_inputs(f,self.x[:,:5],self.names[:5],a,b,tr,va)


if __name__=='__main__':unittest.main()
