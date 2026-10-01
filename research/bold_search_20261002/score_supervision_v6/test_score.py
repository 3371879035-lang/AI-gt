import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import sys
import unittest
import numpy as np
from score_model import create,recommended_configs,grow_score_tree


def fixture():
    rng=np.random.default_rng(509)
    features=rng.normal(size=(60,22))
    base=np.column_stack([300+5*features[:,0],100+2*features[:,11]])
    residual=np.column_stack([np.where(features[:,0]>0,9.,-9.),np.where(features[:,11]>0,3.,-3.)])
    y=base+residual+rng.normal(scale=[1.5,.5],size=(60,2))
    return np.column_stack([features,base]),y


class TestScorePartition(unittest.TestCase):
    def test_actual_magnitude_control_exact(self):
        old_path=Path(__file__).resolve().parent.parent/'honest_residual_v5'/'model.py'
        spec=importlib.util.spec_from_file_location('old_honest_control',old_path)
        old=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=old
        spec.loader.exec_module(old)
        x,y=fixture()
        cfg=dict(method='honest_forest',target_scope='time',max_steps=32)
        a,b=old.create(cfg),create(cfg)
        ra=a.fit(x[:48],y[:48],selection=(x[48:],y[48:]),seed=17)
        rb=b.fit(x[:48],y[:48],selection=(x[48:],y[48:]),seed=17)
        self.assertEqual(ra['steps'],rb['steps'])
        self.assertEqual(ra['curves'],rb['curves'])
        np.testing.assert_array_equal(a.predict(x),b.predict(x))
        a,b=old.create(cfg),create(cfg)
        a.fit(x,y,fixed=12,seed=17)
        b.fit(x,y,fixed=12,selection={'bad':None},seed=17)
        np.testing.assert_array_equal(a.predict(x),b.predict(x))

    def test_score_only_uses_partition_truth(self):
        # Conditional on frozen inputs/base: no OOF teacher is retrained here.
        # This does not establish end-to-end theoretical GRF honesty.
        x,y=fixture()
        z=x[:,:22]
        labels=(y[:,1]>x[:,23]).astype(int)
        a=grow_score_tree(z,labels,np.random.default_rng(13),3)
        altered=labels.copy()
        altered[a.estimation_indices]=1-altered[a.estimation_indices]
        b=grow_score_tree(z,altered,np.random.default_rng(13),3)
        self.assertEqual(set(a.partition_indices)&set(a.estimation_indices),set())
        for key in ['feature','threshold','value','children_left','children_right']:
            np.testing.assert_array_equal(getattr(a.tree.tree_,key),getattr(b.tree.tree_,key))
        for node,indices in a.samples_by_node.items():
            self.assertTrue(set(indices)<=set(a.estimation_indices))

    def test_joint_shared_structure_and_original_cdf(self):
        x,y=fixture()
        m=create({'method':'joint_sign','max_steps':8})
        result=m.fit(x,y,fixed=8,seed=0)
        self.assertTrue(result['shared_dual_partition'])
        self.assertTrue(result['empirical_median_decoder_unchanged'])
        for a,b in zip(m.forests[0],m.forests[1]):
            self.assertIs(a,b)
            self.assertEqual(set(a.partition_indices)&set(a.estimation_indices),set())
        target=1
        query=x[0:1]
        z=m._standard(query)
        weights=np.zeros(len(x))
        for entry in m.forests[target]:
            leaf=entry.effective_leaf[entry.tree.apply(z)[0]]
            support=entry.samples_by_node[leaf]
            weights[support]+=1./(len(m.forests[target])*len(support))
        order=m.residual_order[target]
        pos=np.searchsorted(np.cumsum(weights[order]),.5*weights.sum())
        expected=query[0,23]+m.residual[target][order[pos]]*m.units[target]
        self.assertAlmostEqual(float(m.predict(query)[0,1]),expected,places=11)

    def test_fixed_blindness_stepzero_and_save_load(self):
        x,y=fixture()
        for cfg in recommended_configs():
            a,b=create(cfg),create(cfg)
            a.fit(x,y,fixed=8,selection=(x[:3],y[:3]),seed=2)
            b.fit(x,y,fixed=8,selection={'malformed':None},seed=2)
            np.testing.assert_array_equal(a.predict(x),b.predict(x))
            restored=pickle.loads(pickle.dumps(a))
            np.testing.assert_array_equal(a.predict(x),restored.predict(x))
            zero=create(cfg)
            zero.fit(x,y,fixed=0,selection={'malformed':None},seed=2)
            np.testing.assert_array_equal(zero.predict(x),x[:,22:])

    def test_selection_trajectory_and_selected_count_refit(self):
        x,y=fixture()
        for method in ['time_sign','joint_sign']:
            cfg={'method':method,'max_steps':12}
            a,b=create(cfg),create(cfg)
            ra=a.fit(x[:48],y[:48],selection=(x[48:],y[48:]),seed=3)
            altered=x[48:].copy();altered[:,:22]*=300
            rb=b.fit(x[:48],y[:48],selection=(altered,1.1*y[48:]),seed=3)
            for u,v in zip(ra['curves'],rb['curves']):
                self.assertEqual(u['training'],v['training'])
                self.assertEqual(u['partition_training_class_accuracy'],v['partition_training_class_accuracy'])
                self.assertEqual(u['partition_leaf_impurity'],v['partition_leaf_impurity'])
            chosen=max(ra['curves'],key=lambda r:r['selection']['score'])['step']
            self.assertEqual(ra['steps'],chosen)
            fixed=create(cfg)
            fixed.fit(x[:48],y[:48],fixed=chosen,seed=3)
            np.testing.assert_array_equal(a.predict(x),fixed.predict(x))

    def test_shapes_positive_config_and_time_iron_unchanged(self):
        x,y=fixture()
        configs=recommended_configs()
        self.assertEqual(len(configs),4)
        self.assertEqual(json.loads(json.dumps(configs)),configs)
        m=create(configs[2]);m.fit(x,y,fixed=8,seed=4)
        p=m.predict(x)
        self.assertEqual(p.shape,y.shape)
        self.assertTrue(np.isfinite(p).all());self.assertTrue((p>0).all())
        np.testing.assert_array_equal(p[:,0],x[:,22])


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(TestScorePartition)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    root=Path(__file__).resolve().parent
    ready=dict(ready=result.wasSuccessful(),tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
               actual_large_training_run=False,mechanisms=recommended_configs(),
               source_sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ['model.py','test_model.py','METHOD.md']})
    (root/'READY.json').write_text(json.dumps(ready,indent=2),encoding='utf-8')
    raise SystemExit(0 if result.wasSuccessful() else 1)
