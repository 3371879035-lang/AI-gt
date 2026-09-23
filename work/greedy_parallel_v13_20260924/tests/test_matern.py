import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import numpy as np
from matern_basis import Matern32JointBasis, combine_v13

def test_matern_joint_shape_and_finite():
    X=np.array([[0.,1.],[1.,2.],[2.,1.],[3.,0.],[4.,2.]])
    y=np.c_[np.log([10,11,12,13,14]),np.log([2,3,4,5,6])]
    m=Matern32JointBasis(gamma=.35,centers=5,alpha=.3).fit(X,y)
    p=m.predict(X[:2]);assert p.shape==(2,2);assert np.isfinite(p).all()

def test_combine_v13_only_changes_iron():
    v10=np.array([[100.,20.],[200.,30.]])
    q=np.array([[np.log(105.)-.35*np.log(20.),0.],[np.log(205.)-.35*np.log(30.),0.]])
    out=combine_v13(v10,q,c=.35,weight=.5)
    np.testing.assert_allclose(out[:,1],v10[:,1]);np.testing.assert_allclose(out[:,0],[102.5,202.5])
