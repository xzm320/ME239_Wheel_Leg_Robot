"""Run: python -m unittest discover -s A3_Mode_Switching/code."""
import unittest
import numpy as np
from controllers import V2Sim, BalanceController, quintic, wrap


class ControllerTests(unittest.TestCase):
    def test_quintic_boundary_conditions(self):
        for t, expected in ((0, np.pi), (1, 0), (2, 0)):
            q, v, a = quintic(t, 1, np.pi, 0)
            np.testing.assert_allclose([q,v,a], [expected,0,0], atol=1e-12)

    def test_lqr_and_unsaturated_ellipsoid(self):
        sim = V2Sim()
        rng = np.random.default_rng(239)
        for hanging in (False, True):
            b = BalanceController(sim, 'compact', hanging)
            self.assertLess(np.linalg.eigvals(b.A-b.B@b.K[None,:]).real.max(), 0)
            self.assertGreater(np.linalg.eigvalsh(b.P).min(), 0)
            for _ in range(100):
                e = rng.normal(size=4)
                e *= np.sqrt(b.c/(e@b.P@e))
                self.assertLessEqual(abs(b.K@e), b.limit*(1+1e-10))

    def test_hanging_wrap(self):
        self.assertAlmostEqual(wrap(-np.pi-0.01-np.pi), -0.01)


if __name__ == '__main__':
    unittest.main()
