import itertools,pickle
import numpy as np,torch
from models import elementary,create,Representation

def run():
    records=[]
    x=torch.randn(4,2,6,dtype=torch.float64,requires_grad=True)
    for order in (2,3,4):
        expected=sum(x[...,list(c)].prod(-1) for c in itertools.combinations(range(6),order))/np.sqrt(__import__('math').comb(6,order))
        torch.testing.assert_close(elementary(x,order),expected,rtol=1e-10,atol=1e-10)
    torch.autograd.gradcheck(lambda a:elementary(a,4),x)
    records.append('distinct-field order2/3/4 exact and gradient checked')
    rng=np.random.default_rng(88);a=rng.normal(size=(72,22));y=np.exp(rng.normal(scale=.1,size=(72,2)))*[500,125];q=rng.normal(size=(12,22))
    rep=Representation().fit(a,y);basis=rep.basis(q);_ =rep.basis(q*200)
    assert np.array_equal(basis,rep.basis(q));records.append('FIT preprocessing unaffected by query batch')
    for cfg in [dict(family='anova',order=3,max_steps=2),dict(family='attention_tensor',order=3,max_steps=2),dict(family='density',components=3,max_steps=2),dict(family='sparse_tensor',order=3)]:
        m=create(cfg);m.fit(a,y,fixed=2,seed=45);pred=m.predict(q);assert np.array_equal(pred,pickle.loads(pickle.dumps(m)).predict(q));assert np.isfinite(pred).all() and (pred>0).all()
        single=np.concatenate([m.predict(row[None,:]) for row in q]);np.testing.assert_allclose(pred,single,rtol=1e-5,atol=1e-3)
    records.append('all four families save/load exact and row-batch invariant within float32 tolerance')
    m=create(dict(family='anova',order=3,max_steps=2));m.fit(a,y,fixed=2,seed=45);p=m.predict(q)
    m2=create(dict(family='anova',order=3,max_steps=2));m2.fit(a,y,fixed=2,seed=45);assert np.array_equal(p,m2.predict(q))
    records.append('fixed-seed refit exact, inference accepts feature matrix only')
    return records
if __name__=='__main__':
    from common import write,ROOT
    records=run();write(ROOT/'TESTS.json',dict(passed=len(records),checks=records));print(records)
