"""Small synthetic checks for independent target learning and selection."""
import json
from pathlib import Path
import tempfile
import time
import unittest
import numpy as np
import target_separable_local_affine as child
from test_mechanisms import fixture,NAMES


class SeparableContracts(unittest.TestCase):
    def setUp(self):
        self.x,self.y = fixture()

    def fixed(self,y,iron_pair=True,epochs=(1,2)):
        return child.fit_predict(dict(prototypes=5,iron_pair_supervision=iron_pair),
            self.x[:40],y[:40],None,self.x[40:],None,NAMES,77,
            selected_settings=dict(target_epochs=list(epochs),epochs=max(epochs),
                                   independent_target_checkpoint_selection=True))

    def test_other_target_labels_cannot_change_Iron_fit(self):
        baseline = self.fixed(self.y)
        altered = self.y.copy()
        altered[:40,1] *= np.exp(np.linspace(-.4,.4,40))
        changed = self.fixed(altered)
        np.testing.assert_array_equal(baseline['prediction'][:,0],changed['prediction'][:,0])
        self.assertGreater(np.abs(baseline['prediction'][:,1]-changed['prediction'][:,1]).mean(),1e-4)

    def test_Iron_pair_supervision_cannot_change_Time_fit(self):
        paired = self.fixed(self.y,True)
        control = self.fixed(self.y,False)
        np.testing.assert_array_equal(paired['prediction'][:,1],control['prediction'][:,1])
        self.assertGreater(np.abs(paired['prediction'][:,0]-control['prediction'][:,0]).mean(),1e-7)

    def test_independent_epoch_budget_and_reload(self):
        result = self.fixed(self.y,epochs=(0,2))
        self.assertEqual(result['selected_settings']['target_epochs'],[0,2])
        self.assertEqual(result['selected_settings']['epochs'],2)
        counts = {target:sum(r.get('target')==target and r.get('epoch',0)>0 for r in result['curves'])
                  for target in ('Iron','Time')}
        self.assertEqual(counts,dict(Iron=0,Time=2))
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path = Path(folder)/'model.pt'
            result['model'].save(path)
            loaded = child.TargetSeparableModel.load(path)
            np.testing.assert_array_equal(loaded.predict(self.x[40:]),result['prediction'])

    def test_internal_target_checkpoint_selection_and_api_guard(self):
        result = child.fit_predict(dict(prototypes=5,max_epochs=2),self.x[:40],self.y[:40],
            None,self.x[40:],None,NAMES,77,selection_y=self.y[40:])
        for target,t in enumerate(('Iron','Time')):
            rows = [r for r in result['curves'] if r.get('target')==t and 'selection_target_WMAPE' in r]
            best = min(rows,key=lambda r:r['selection_target_WMAPE'])
            self.assertEqual(result['selected_settings']['target_epochs'][target],best['epoch'])
        with self.assertRaises(ValueError):
            child.fit_predict({},self.x,self.y,None,self.x,None,NAMES,77,
                selection_y=self.y,selected_settings=result['selected_settings'])

    def test_Time_selection_labels_cannot_choose_Iron_checkpoint(self):
        common = (dict(prototypes=5,max_epochs=2),self.x[:40],self.y[:40],None,
                  self.x[40:],None,NAMES,77)
        baseline = child.fit_predict(*common,selection_y=self.y[40:])
        changed_labels = self.y[40:].copy()
        changed_labels[:,1] *= 3.
        changed = child.fit_predict(*common,selection_y=changed_labels)
        self.assertEqual(baseline['selected_settings']['target_epochs'][0],
                         changed['selected_settings']['target_epochs'][0])
        np.testing.assert_array_equal(baseline['prediction'][:,0],changed['prediction'][:,0])


if __name__=='__main__':
    tick = time.monotonic()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SeparableContracts)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = dict(run=result.testsRun,passed=result.testsRun-len(result.errors)-len(result.failures),
        failures=len(result.failures),errors=len(result.errors),seconds=time.monotonic()-tick,
        synthetic_fixture_only=True,competition_training_started=False)
    Path(__file__).with_name('CHILD_TEST_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8')
    raise SystemExit(not result.wasSuccessful())
