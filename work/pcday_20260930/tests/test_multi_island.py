import numpy as np
from work.pcday_20260930.multi_island import seven_expert_time, choose_beta

def test_seven_expert_beta_zero_is_exact_parent():
    md=np.array([100.,110.]); experts=np.array([[90.,92.,94.,96.,98.,100.],[100.,102.,104.,106.,108.,110.]])
    parent=.5*md+.5*experts.mean(1)
    got=seven_expert_time(md,experts,experts.mean(1))
    assert np.array_equal(got,parent)

def test_choose_beta_can_fall_back_exactly():
    y=np.array([10.,20.,30.]); parent=np.array([10.,20.,30.]); delta=np.array([5.,-5.,2.])
    beta,score=choose_beta(y,parent,delta,[0.,.25,.5,1.])
    assert beta==0.0
