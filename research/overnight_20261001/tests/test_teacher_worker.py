"""Verify query-label isolation through the complete frozen-source worker."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

SOURCE=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('teacher_worker_under_test',SOURCE/'worker.py')
worker=importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class TeacherWorkerIntegration(unittest.TestCase):
    def test_outer_labels_cannot_change_phase_choice_or_fitted_predictions(self):
        self.check_label_isolation('teacher_energy')

    def test_reliable_worker_outer_label_isolation(self):
        self.check_label_isolation('reliable_energy')

    def test_rational_worker_outer_label_isolation(self):
        self.check_label_isolation('rational')

    def test_frozen_physical_worker_outer_label_isolation(self):
        self.check_label_isolation('frozen_energy')

    def check_label_isolation(self,family):
        rng=np.random.default_rng(413)
        x=rng.normal(size=(64,8))
        teacher=np.column_stack([800*np.exp(.10*x[:,0]),130*np.exp(.09*x[:,1])])
        y=teacher*np.exp(rng.normal(0,.02,(64,2)))
        a,b,tr,va=np.arange(32),np.arange(32,48),np.arange(48),np.arange(48,64)
        predictions=[];choices=[]
        with tempfile.TemporaryDirectory() as temp:
            for i,multiplier in enumerate((1.,4.)):
                root=Path(temp)/str(i)
                (root/'data').mkdir(parents=True)
                (root/'SETTINGS.json').write_text(json.dumps({'stop_at':'2099-01-01T00:00:00+00:00'}),'utf-8')
                labels=y.copy();labels[va]*=multiplier
                data=root/'data/dataset.npz';protocol=root/'data/protocol.json'
                np.savez_compressed(data,X=x,y=labels,names=np.array([f'f{k}' for k in range(8)]))
                protocol.write_text('{}','utf-8')
                parent=root/'parent.npz';meta=root/'metadata.json'
                np.savez_compressed(parent,selection_train_idx=a,selection_valid_idx=b,train_idx=tr,valid_idx=va,
                    selection_train_oof=teacher[a],selection_valid_pred=teacher[b],train_oof=teacher[tr],valid_pred=teacher[va])
                meta.write_text(json.dumps({'parent_recipe_hash':'synthetic_test_teacher',
                    'prediction_sha256':worker.sha(parent)}),'utf-8')
                job={'root':str(root),'job_id':'integration','experiment_id':'synthetic_protocol_check',
                    'config':{'family':family,'origin':'independent','task_weights':[1,1],'dim':8,'attention':True,'target_steps':3,
                        'max_distill_epochs':2,'max_energy_epochs':2,'max_epochs':2,'eval_every':1,'batch_size':64,
                        **({'physical_parameter_scope':'readout'} if family=='frozen_energy' else {})},
                    'source_dir':str(SOURCE),'source_files':{n:worker.sha(SOURCE/n) for n in ('worker.py','teacher_energy.py','joint_pc.py','reliable_energy.py','rational_models.py','density_models.py','frozen_energy.py')},
                    'dataset_hash':worker.sha(data),'protocol_hash':worker.sha(protocol),'parent_recipe_hash':'synthetic_test_teacher',
                    'seed':413,'created_at':'test','folds':[{'id':'dev0','parent_path':str(parent),'metadata_path':str(meta),
                        'parent_hash':worker.sha(parent),'metadata_hash':worker.sha(meta)}]}
                path=root/'job.json';path.write_text(json.dumps(job),'utf-8')
                worker.run(path)
                record=json.loads((root/'results/integration__dev0.json').read_text('utf-8'))
                choices.append(record['selected_settings'])
                self.assertEqual(record['selected_iterations'],sum(record['selected_settings'].get(k,0)
                    for k in ('distill_epochs','energy_epochs','epochs')))
                self.assertFalse(record['outer_labels_used_for_selection'])
                with np.load(record['predictions_path'],allow_pickle=False) as arr:
                    predictions.append(arr['pred'].copy())
        self.assertEqual(choices[0],choices[1])
        np.testing.assert_array_equal(predictions[0],predictions[1])


if __name__=='__main__':unittest.main()
