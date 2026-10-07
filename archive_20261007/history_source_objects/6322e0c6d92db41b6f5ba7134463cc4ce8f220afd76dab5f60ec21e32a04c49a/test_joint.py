import csv,itertools,json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from joint_model import DEFAULT,DOMAINS,critic,JointModel,project_auxiliary,optimize
from iron_join import join_fit_iron
from common import sha

def fixture():
    r=np.random.default_rng(12);n=18;q=4;x=r.normal(size=(n,22));y=125+r.normal(size=n);p=y+r.normal(size=n)
    d={'fit_x':x,'fit_y':y,'fit_parent':p,'fit_parts':p[:,None]+r.normal(size=(n,8)),
       'fit_ids':np.arange(n).astype(str),'fit_sizes':np.full(n,12.),'fit_iron':800+3*y+r.normal(size=n),
       'query_x':r.normal(size=(q,22)),'query_y':125+r.normal(size=q),'query_parent':125+r.normal(size=q),
       'query_parts':125+r.normal(size=(q,8)),'query_ids':np.arange(100,100+q).astype(str)}
    for k in ('x','y','parent','parts','ids','sizes','iron'):d['aug_'+k]=np.concatenate([d['fit_'+k]]*3)
    d['aug_sizes']=np.r_[np.full(n,12.),np.full(n,9.),np.full(n,14.)]
    return d

class JointChecks(unittest.TestCase):
    def test_projection_condition_and_aligned_gradient_preserved(self):
        p=[torch.tensor([1.,0.,2.])];a=[torch.tensor([-3.,1.,-.5])]
        b,dot,_=project_auxiliary(p,a);self.assertLess(dot,0);self.assertGreaterEqual(float((p[0]*b[0]).sum()),-1e-6)
        c=[torch.tensor([3.,1.,.5])];b,_,_=project_auxiliary(p,c);torch.testing.assert_close(b[0],c[0],rtol=0,atol=0)

    def test_query_perturbation_does_not_change_training(self):
        d=fixture();a=JointModel(DEFAULT,d,72);optimize(a,3,seed=72)
        d['query_y'][:]=1e9;d['query_x'][:]=-1e9;d['query_parent'][:]=2e9
        b=JointModel(DEFAULT,d,72);optimize(b,3,seed=72)
        np.testing.assert_array_equal(a.tx,b.tx);np.testing.assert_array_equal(a.ty,b.ty)
        for k,v in a.net.state_dict().items():torch.testing.assert_close(v,b.net.state_dict()[k],rtol=0,atol=0)

    def test_Iron_is_inactive_for_Time_only_but_used_by_auxiliary(self):
        d=fixture();g=dict(DEFAULT,target='time_only',update='sum');a=JointModel(g,d,72);optimize(a,3,seed=72)
        d['fit_iron']=2*d['fit_iron'];d['aug_iron']=np.tile(d['fit_iron'],3)
        b=JointModel(g,d,72);optimize(b,3,seed=72)
        for k,v in a.net.state_dict().items():torch.testing.assert_close(v,b.net.state_dict()[k],rtol=0,atol=0)
        self.assertNotEqual(JointModel(DEFAULT,fixture(),72).aux_center,JointModel(DEFAULT,d,72).aux_center)

    def test_twenty_legal_structures_train_and_replay(self):
        count=0
        for values in itertools.product(*DOMAINS.values()):
            g=dict(zip(DOMAINS,values))
            try:critic(g)
            except ValueError:continue
            count+=1;d=fixture();m=JointModel(g,d,73);optimize(m,3,seed=73);m.mix=1.
            a=m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']);self.assertTrue(np.isfinite(a).all())
            with tempfile.TemporaryDirectory() as td:
                path=Path(td)/'m.pkl';m.save(path)
                np.testing.assert_array_equal(a,JointModel.load(path).predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']))
        self.assertEqual(count,20)

    def test_query_Iron_and_inactive_duplicate_graph_rejected(self):
        d=fixture();d['query_iron']=np.ones(4)
        with self.assertRaises(ValueError):JointModel(DEFAULT,d,72)
        with self.assertRaises(ValueError):critic(dict(DEFAULT,target='time_only'))

    def test_identity_and_Iron_pairing_rejected(self):
        d=fixture();m=JointModel(DEFAULT,d,73)
        with self.assertRaises(ValueError):m.predict(d['query_x'][:1],d['query_parent'][:1],d['query_parts'][:1],d['fit_ids'][:1])
        d['aug_iron'][18]+=1
        with self.assertRaises(ValueError):JointModel(DEFAULT,d,73)

    def test_official_identity_join_does_not_parse_query_targets(self):
        d=fixture();names=['x'+str(i) for i in range(21)]+['spout_no'];d['fit_x'][:,-1]=2
        d['aug_x']=np.tile(d['fit_x'],(3,1))
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);samples=root/'train_samples.csv';features=root/'train_features.csv'
            with samples.open('w',newline='',encoding='utf-8') as f:
                w=csv.writer(f);w.writerow(['sample_id','spout_no','tap_iron','tap_time_len'])
                for i in range(len(d['fit_ids'])):w.writerow([d['fit_ids'][i],2,d['fit_iron'][i],d['fit_y'][i]])
                for q in d['query_ids']:w.writerow([q,2,'MUST_NOT_PARSE','MUST_NOT_PARSE'])
            with features.open('w',newline='',encoding='utf-8') as f:
                w=csv.writer(f);w.writerow(['sample_id']+names[:-1])
                for i in range(len(d['fit_ids'])):w.writerow([d['fit_ids'][i]]+d['fit_x'][i,:-1].tolist())
            protocol=root/'protocol.json';protocol.write_text(json.dumps({'source_data':str(root),'source_hashes':{f.name:sha(f) for f in [samples,features]},'target_names':['tap_iron','tap_time_len'],'feature_names':names}),'utf-8')
            expected=d['fit_iron'].copy();audit=join_fit_iron(d,protocol);np.testing.assert_array_equal(d['fit_iron'],expected)
            self.assertFalse(audit['query_Iron_truth_read_or_retained']);self.assertTrue(audit['query_Iron_field_absent'])
            samples.write_text(samples.read_text('utf-8')+'wrong\n','utf-8')
            with self.assertRaises(ValueError):join_fit_iron(d,protocol)

if __name__=='__main__':unittest.main(verbosity=2)
