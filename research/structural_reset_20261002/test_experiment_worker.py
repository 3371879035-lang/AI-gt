"""Meaningful orchestration contracts: outer labels never enter model fitting."""
import unittest
import numpy as np
import experiment_worker as worker

class FitSpy:
    def __init__(self):self.calls=[]
    def fit_predict(self,config,x,y,parent,qx,qp,names,seed,**kwargs):
        self.calls.append((x.copy(),y.copy(),qx.copy(),dict(kwargs)))
        fixed=kwargs.get('selected_settings',{'epochs':3})
        return dict(selected_settings=fixed,prediction=np.broadcast_to(y.mean(0),(len(qx),2)).copy())

class Contracts(unittest.TestCase):
    def setup_data(self):
        idx=dict(selection_train_idx=np.array([0,1]),selection_valid_idx=np.array([2,3]),train_idx=np.arange(4),valid_idx=np.array([4,5]))
        x=np.arange(12).reshape(6,2).astype(float);y=x+100
        parents=dict(selection_train_oof=y[:2],selection_valid_pred=y[2:4],train_oof=y[:4],valid_pred=y[4:])
        return idx,x,y,parents
    def test_outer_targets_never_passed_and_no_epoch_selection(self):
        idx,x,y,parents=self.setup_data();first=FitSpy();second=FitSpy()
        a,b=worker.learning_calls(first,{},x,y,parents,['a','b'],idx,1)
        changed=y.copy();changed[4:]+=1e8
        c,d=worker.learning_calls(second,{},x,changed,parents,['a','b'],idx,1)
        np.testing.assert_array_equal(a['prediction'],c['prediction']);np.testing.assert_array_equal(b['prediction'],d['prediction'])
        self.assertIn('selection_y',first.calls[0][3]);self.assertNotIn('selection_y',first.calls[1][3])
        self.assertEqual(first.calls[1][3]['selected_settings'],{'epochs':3})
    def test_stage_weights_must_match_exact_fit_rows(self):
        idx,x,y,parents=self.setup_data()
        manifest=dict(selection=dict(fit_idx=[0,2],query_idx=[2,3],entries=[]),refit=dict(fit_idx=[0,1,2,3],query_idx=[4,5],entries=[]))
        with self.assertRaisesRegex(ValueError,'Warm stage'):
            worker.learning_calls(FitSpy(),{},x,y,parents,['a','b'],idx,1,manifest)

if __name__=='__main__':unittest.main()
