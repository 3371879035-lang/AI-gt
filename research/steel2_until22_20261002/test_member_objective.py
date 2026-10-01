import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
import member_objective as joint

SOURCE = '''import torch
from torch import nn
def validate_recipe(p): return p
def _model(width,y,cols,p,seed):
    torch.manual_seed(seed)
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone=nn.Sequential(nn.Linear(width,4),nn.Tanh())
            self.median_head=nn.Linear(4,1)
        def forward(self,x): return torch.exp(self.median_head(self.backbone(x)))
    return Net()
'''


class JointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        source = self.root / 'source.py'
        source.write_text(SOURCE, encoding='utf-8')
        namespace = {}
        exec(SOURCE, namespace)
        self.entries = []
        for i in range(7):
            checkpoint = self.root / f'{i}.pt'
            recipe = {'input_features': ['a', 'b'], 'mode': 'median_mae'}
            net = namespace['_model'](2, None, None, recipe, i)
            torch.save({'recipe': recipe, 'cols': [1], 'seed': i, 'center': [0., 0.],
                        'scale': [1., 1.], 'state_dict': net.state_dict()}, checkpoint)
            metadata = self.root / f'{i}.json'
            metadata.write_text(json.dumps({'fit_idx': [10, 11, 12, 13], 'fit_labels_only': True}), encoding='utf-8')
            entry = {'coefficient': .25 if i == 0 else 1 / 12}
            for kind, path in [('checkpoint', checkpoint), ('metadata', metadata), ('source', source)]:
                entry[kind + '_path'] = str(path)
                entry[kind + '_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            self.entries.append(entry)
        self.config = {'warm_entries': self.entries, 'fit_idx': [10, 11, 12, 13],
                       'query_idx': [20, 21], 'max_epochs': 2, 'learning_rate': .01}
        self.x = np.array([[.2, .4], [.1, -.3], [1., .7], [-.2, .5]])
        self.qx = self.x[:2] + .1
        self.y = np.c_[np.full(4, 2.), np.full(4, 5.)]
        self.parent = np.c_[np.full(4, 2.), np.full(4, 1.)]
        self.qparent = self.parent[:2]

    def tearDown(self): self.temp.cleanup()

    def fit(self, config=None, epochs=2):
        return joint.fit_predict(config or self.config, self.x, self.y, self.parent,
            self.qx, self.qparent, ['a', 'b'], 17,
            selected_settings={'epochs': epochs, 'freeze_bodies': bool((config or self.config).get('freeze_bodies', False)), 'experts': 7, 'objective': (config or self.config).get('objective','pooled')})

    def test_body_update_and_frozen_control(self):
        trained = self.fit()['model']
        for expert, anchor in zip(trained.network.experts, trained.anchor_network.experts):
            self.assertTrue(any(not torch.equal(p, q) for p, q in zip(expert.backbone.parameters(), anchor.backbone.parameters())))
        frozen = self.fit({**self.config, 'freeze_bodies': True})['model']
        for expert, anchor in zip(frozen.network.experts, frozen.anchor_network.experts):
            self.assertTrue(all(torch.equal(p, q) for p, q in zip(expert.backbone.parameters(), anchor.backbone.parameters())))
            self.assertTrue(any(not torch.equal(p, q) for p, q in zip(expert.median_head.parameters(), anchor.median_head.parameters())))

    def test_initial_identity_and_composition(self):
        initial = self.fit(epochs=0)['model']
        np.testing.assert_array_equal(initial.predict(self.qx, self.qparent), self.qparent)
        model = self.fit()['model']
        inputs = model.network.inputs(self.qx)
        with torch.no_grad():
            values = model.network.values(inputs)
            anchors = model.anchor_network.values(inputs)
            expected = ((values.double() - anchors.double()) * model.network.coefficients).sum(1)
            expected += model.network.coupling(values / model.loss_scale).squeeze(1).double() * model.loss_scale
        np.testing.assert_array_equal(model.predict(self.qx, self.qparent)[:, 1], self.qparent[:, 1] + expected.numpy())
        np.testing.assert_array_equal(model.predict(self.qx, self.qparent)[:, 0], self.qparent[:, 0])

    def test_saved_prediction_bitwise(self):
        model = self.fit()['model']
        path = self.root / 'model.joblib'
        model.save(path)
        # Restored inference is self contained; original source/weights may move.
        for entry in self.entries:
            Path(entry['checkpoint_path']).unlink()
        Path(self.entries[0]['source_path']).unlink()
        loaded = joint.JointExperts.load(path)
        np.testing.assert_array_equal(model.predict(self.qx, self.qparent), loaded.predict(self.qx, self.qparent))

    def test_reject_query_and_wrong_fit_weights(self):
        with self.assertRaisesRegex(ValueError, 'query overlaps'):
            self.fit({**self.config, 'query_idx': [10, 20]})
        with self.assertRaisesRegex(ValueError, 'fit_idx mismatch'):
            self.fit({**self.config, 'fit_idx': [13, 12, 11, 10]})
        metadata = Path(self.entries[0]['metadata_path'])
        metadata.write_text(json.dumps({'fit_idx': [10, 11, 12, 13], 'fit_labels_only': True,
                                        'fitted_full_data_model_loaded': True}), encoding='utf-8')
        self.entries[0]['metadata_sha256'] = hashlib.sha256(metadata.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, 'contaminated'):
            self.fit()

    def test_epoch_selection_and_limit(self):
        out = joint.fit_predict(self.config, self.x, self.y, self.parent, self.qx,
             self.qparent, ['a', 'b'], 17, selection_y=self.y[:2])
        self.assertIn(out['selected_settings']['epochs'], [0, 1, 2])
        self.assertEqual(out['selected_settings']['epochs'],
                         min(out['curves'], key=lambda row: row['selection_time_mae'])['epoch'])
        with self.assertRaisesRegex(ValueError, '150'):
            self.fit(epochs=151)

    def test_actual_distribution_median_and_quantile_formats(self):
        # Read the copied, hashed current implementation; generate tiny fresh
        # test weights only, never fit a research dataset or load a deployment.
        manifest_path = Path(__file__).parent / 'data/warm_experts/dev0/manifest.json'
        manifest = json.loads(manifest_path.read_text('utf-8'))
        original_entry = manifest['selection']['entries'][0]
        source_bytes = Path(original_entry['source_path']).read_bytes()
        self.assertEqual(hashlib.sha256(source_bytes).hexdigest(), original_entry['source_sha256'])
        source = self.root / 'actual_distribution.py'
        source.write_bytes(source_bytes)
        namespace = {'__name__': '_actual_distribution_test'}
        exec(compile(source_bytes.decode('utf-8-sig'), str(source), 'exec'), namespace)
        for i, entry in enumerate(self.entries):
            mode = 'auxiliary_quantiles' if i == 6 else 'median_mae'
            recipe = namespace['validate_recipe']({'mode': mode, 'target_scope': 'time',
                      'backbone': 'additive', 'input_features': ['a', 'b'],
                      'width': 4, 'depth': 2})
            model = namespace['_model'](2, self.y, [1], recipe, i)
            # A nonzero original median head gives meaningful body gradients
            # immediately and resembles a previously fitted warm checkpoint.
            with torch.no_grad():
                model.median_head.weight.fill_(.1)
            checkpoint = Path(entry['checkpoint_path'])
            torch.save({'recipe': recipe, 'cols': [1], 'seed': i, 'center': [0., 0.],
                        'scale': [1., 1.], 'state_dict': model.state_dict()}, checkpoint)
            entry['checkpoint_sha256'] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            entry['source_path'] = str(source)
            entry['source_sha256'] = hashlib.sha256(source_bytes).hexdigest()
            metadata = Path(entry['metadata_path'])
            metadata.write_text(json.dumps({'fit_idx': self.config['fit_idx'],
                    'evaluation_labels_used': False, 'source_sha256': entry['source_sha256'],
                    'weights_sha256': entry['checkpoint_sha256']}), encoding='utf-8')
            entry['metadata_sha256'] = hashlib.sha256(metadata.read_bytes()).hexdigest()
        trained = self.fit()['model']
        inputs = trained.network.inputs(self.qx)
        with torch.no_grad():
            outputs = trained.network.values(inputs)
            quantile = trained.network.experts[-1](inputs[-1])
        self.assertEqual(tuple(quantile.shape), (2, 1, 3))
        torch.testing.assert_close(outputs[:, -1], quantile[:, 0, 1], rtol=0, atol=0)
        for expert, anchor in zip(trained.network.experts, trained.anchor_network.experts):
            self.assertTrue(any(not torch.equal(p, q) for p, q in zip(expert.backbone.parameters(), anchor.backbone.parameters())))
        for head_name in ('lower_gap_head', 'upper_gap_head'):
            self.assertTrue(all(not p.requires_grad for p in getattr(trained.network.experts[-1], head_name).parameters()))
        path = self.root / 'actual.joblib'
        trained.save(path)
        restored = joint.JointExperts.load(path)
        np.testing.assert_array_equal(trained.predict(self.qx, self.qparent), restored.predict(self.qx, self.qparent))

    def test_unknown_or_true_evaluation_provenance_rejected(self):
        metadata = Path(self.entries[0]['metadata_path'])
        for marker in (None, True):
            metadata.write_text(json.dumps({'fit_idx': self.config['fit_idx'],
                                            'evaluation_labels_used': marker}), encoding='utf-8')
            self.entries[0]['metadata_sha256'] = hashlib.sha256(metadata.read_bytes()).hexdigest()
            with self.assertRaises(ValueError):
                self.fit()


class ObjectiveTests(JointTests):
    def test_individual_supervision_updates_bodies_without_coupling(self):
        for objective in ('members','bootstrap_members'):
            model=self.fit({**self.config,'objective':objective})['model']
            for expert,anchor in zip(model.network.experts,model.anchor_network.experts):
                self.assertTrue(any(not torch.equal(p,q) for p,q in zip(expert.backbone.parameters(),anchor.backbone.parameters())))
            for p,q in zip(model.network.coupling.parameters(),model.anchor_network.coupling.parameters()):
                self.assertFalse(p.requires_grad)
                torch.testing.assert_close(p,q,rtol=0,atol=0)

    def test_masked_loss_gives_each_expert_own_error_gradient(self):
        values=torch.tensor([[1.,9.],[3.,7.]],dtype=torch.float64,requires_grad=True)
        truth=torch.tensor([2.,4.],dtype=torch.float64)
        mask=torch.tensor([[1.,0.],[1.,1.]],dtype=torch.float64)
        loss=joint.member_absolute_loss(values,truth,mask)
        self.assertAlmostEqual(loss.item(),2.)
        loss.backward()
        torch.testing.assert_close(values.grad,torch.tensor([[-.25,0.],[-.25,.5]],dtype=torch.float64))

    def test_zero_epoch_parent_is_real_selection_option(self):
        for objective in ('pooled','members','bootstrap_members'):
            out=joint.fit_predict({**self.config,'objective':objective},self.x,self.y,self.parent,self.qx,self.qparent,
                ['a','b'],17,selection_y=self.qparent.copy())
            self.assertEqual(out['selected_settings']['epochs'],0)
            np.testing.assert_array_equal(out['prediction'],self.qparent)

    def test_fixed_refit_rejects_changed_objective(self):
        with self.assertRaisesRegex(ValueError,'Refit mechanism'):
            joint.fit_predict({**self.config,'objective':'members'},self.x,self.y,self.parent,self.qx,self.qparent,
                ['a','b'],17,selected_settings={'epochs':2,'experts':7,'freeze_bodies':False,'objective':'pooled'})


# Share fixture methods but do not rerun inherited assertions twice.
for method_name in list(JointTests.__dict__):
    if method_name.startswith('test_'):
        setattr(ObjectiveTests,method_name,None)

if __name__=='__main__': unittest.main()



