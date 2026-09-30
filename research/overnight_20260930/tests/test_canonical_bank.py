from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from alternative_worker import augment_bank

def test_expert_features_are_relative_predictions_without_target_input():
    raw=np.ones((2,3));bank=np.array([[10.,12.],[20.,18.]])
    parent=np.array([[100.,10.],[200.,20.]])
    out=augment_bank(raw,bank,parent)
    np.testing.assert_allclose(out[:,3:],[[0.,.2],[0.,-.1]])
    np.testing.assert_array_equal(out[:,:3],raw)

def test_bank_rejects_misalignment_and_nonfinite_input():
    with pytest.raises(ValueError):augment_bank(np.ones((2,3)),np.ones((3,4)),np.ones((2,2)))
    with pytest.raises(ValueError):augment_bank(np.ones((2,3)),np.full((2,4),np.nan),np.ones((2,2)))

def test_other_target_does_not_change_disagreement_features():
    raw=np.ones((2,3));bank=np.ones((2,9));parent=np.ones((2,2))
    a=augment_bank(raw,bank,parent);parent[:,0]=9999
    np.testing.assert_array_equal(a,augment_bank(raw,bank,parent))
