import unittest
import numpy as np
from test_verification import fixture
from verification_worker import frozen_refit

class BlindExpertChecks(unittest.TestCase):
    def test_expert_refit_without_query_answers(self):
        d=fixture();g={'family':'expert_gate','head':'bias_mixture','supervision':'relative_rank','pc':True}
        a,p=frozen_refit(g,d,81,2,.5);b,q=frozen_refit(g,d,81,2,.5)
        np.testing.assert_array_equal(p,q);self.assertFalse(hasattr(a,'query_y'))

if __name__=='__main__':unittest.main(verbosity=2)
