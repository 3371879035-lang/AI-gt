"""Verify helper resolution and the fit/selection/query learning boundary."""
import json,pathlib,subprocess,sys,tempfile,unittest
import numpy as np
from experiment_worker_v2 import learning_calls
from runner import ROOT
from freeze import check_feedback_gate

class WorkerContracts(unittest.TestCase):
    def test_rejected_recipe_cannot_be_rescued_by_new_worker(self):
        old=json.loads((ROOT/'jobs/RESET_R1_ResidualFunction_dev0.json').read_text('utf-8'))
        candidate={k:old[k] for k in ('module','config','exact_control')}
        hashes={**old['source_files'],'experiment_worker.py':'unrelated-new-worker'}
        with self.assertRaisesRegex(ValueError,'Already rejected'):
            check_feedback_gate([candidate],hashes,dict(causal_change='Only change worker'))

    def test_valid_internal_negative_cannot_be_repeated_without_outer_job(self):
        events=json.loads((ROOT/'REVIEW_LEDGER.json').read_text('utf-8'))
        event=next(e for e in events if e.get('rejected_module_sha256'))
        candidate=dict(module='service_model_v2.py',config=dict(event['rejected_config'],seed=999,lambda_l2=.001),
                       exact_control='zero')
        with self.assertRaisesRegex(ValueError,'Already rejected'):
            check_feedback_gate([candidate],{'service_model_v2.py':event['rejected_module_sha256']},
                                dict(causal_change='Only new seed/lambda and worker'))

    def test_snapshot_helper_import_in_fresh_process(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'snapshots') as folder:
            p=pathlib.Path(folder)
            (p/'causal_helper.py').write_text('IDENTITY="frozen_helper"\n',encoding='utf-8')
            (p/'model.py').write_text('from causal_helper import IDENTITY\n',encoding='utf-8')
            code='from experiment_worker_v2 import load_frozen_model; import sys; print(load_frozen_model(sys.argv[1],"model.py").IDENTITY)'
            r=subprocess.run([sys.executable,'-X','utf8','-B','-c',code,str(p)],cwd=ROOT,capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr)
            self.assertEqual(r.stdout.strip(),'frozen_helper')

    def test_query_labels_never_enter_refit(self):
        calls=[]
        class Probe:
            @staticmethod
            def fit_predict(config,x,y,parent,query,query_parent,names,seed,**kwargs):
                calls.append(dict(y=y.copy(),kwargs=kwargs,query=query.copy()))
                return dict(selected_settings={'fixed':1})
        x=np.arange(10).reshape(5,2);y=np.arange(10,20).reshape(5,2)
        ix=dict(selection_train_idx=np.array([0,1]),selection_valid_idx=np.array([2]),
                train_idx=np.array([0,1,2]),valid_idx=np.array([3,4]))
        pp={k:None for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
        learning_calls(Probe,{},x,y,pp,['a','b'],ix,1)
        self.assertTrue(np.array_equal(calls[0]['kwargs']['selection_y'],y[[2]]))
        self.assertNotIn('selection_y',calls[1]['kwargs'])
        self.assertTrue(np.array_equal(calls[1]['y'],y[[0,1,2]]))
        self.assertTrue(np.array_equal(calls[1]['query'],x[[3,4]]))

if __name__=='__main__':unittest.main()
