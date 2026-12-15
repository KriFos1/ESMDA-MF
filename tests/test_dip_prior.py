import numpy as np

from dip_prior import DipPrior, condition_fields


class FieldPrior:
    mean = np.array([1., 2.])
    std = np.array([.5, 1.])

    def color(self, values, transpose=False):
        values = np.asarray(values)
        return self.std[:, None] * values if values.ndim == 2 else self.std * values

    def whiten(self, values):
        values = np.asarray(values)
        return values / (self.std[:, None] if values.ndim == 2 else self.std)


def test_joint_dip_prior_factor_and_transpose():
    prior = DipPrior(FieldPrior(), .2, .3, np.array([2., -1.]))
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(3, 100)), rng.normal(size=(3, 100))
    np.testing.assert_allclose(prior.whiten(prior.color(x)), x, atol=1e-12)
    np.testing.assert_allclose(np.sum(prior.color(x) * y),
                               np.sum(x * prior.color(y, transpose=True)), atol=1e-10)
    sample = prior.mean[:, None] + prior.color(rng.normal(size=(3, 50000)))
    covariance = np.cov(sample)
    np.testing.assert_allclose(covariance[:2, -1], np.array([2., -1.]) * .3 ** 2, atol=.005)


def test_condition_fields_preserves_mean_and_removes_dip_regression():
    dip = np.array([-2., -1., 0., 1., 2.])
    fields = np.array([2. + 3. * dip, 1. - 2. * dip])
    residual, mean, std, slope = condition_fields(fields, dip)
    np.testing.assert_allclose(slope, [3., -2.])
    np.testing.assert_allclose(residual, np.array([[2.] * 5, [1.] * 5]), atol=1e-12)
    assert mean == 0. and std > 0.
