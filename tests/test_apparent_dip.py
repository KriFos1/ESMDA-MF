import numpy as np
import pytest

from apparent_dip import dip_derivative, latent_dip, physical_dip


def test_bounded_apparent_dip_round_trip_and_derivative():
    latent = np.array([-2., -.3, 0., .5, 2.])
    dip = physical_dip(latent, (-45., 45.))
    assert np.all((-45. < dip) & (dip < 45.))
    np.testing.assert_allclose(latent_dip(dip), latent)
    step = 1e-5
    numerical = (physical_dip(latent + step) - physical_dip(latent - step)) / (2 * step)
    np.testing.assert_allclose(dip_derivative(latent), numerical, rtol=1e-8)
    with pytest.raises(ValueError):
        latent_dip(45.)


def test_gate_problem_preserves_dip_ensemble_and_bounds(tmp_path):
    import chain_laplace

    path = tmp_path / 'problem.npz'
    latent = np.array([-.5, 0., .5])
    chain_laplace.export_problem(
        path, index=0, state=np.zeros((8, 3)), observations=np.ones(8), variance=np.ones(8),
        mask=np.ones(8, dtype=bool), shift={'x': 0, 'y': 0, 'z': 0}, movement=(0, 0),
        dims=(2, 1, 2), spacing=(5, 5, 5), tools=[('24kHz', '15.61ft')],
        anisotropy='probit', anisotropy_moments=(0., 1.), ranges=[[10, 10], [10, 10]],
        probe={'open': True}, well={'X': np.zeros((1, 1))}, dip_latent=latent)
    problem = chain_laplace.load_problem(path)
    np.testing.assert_array_equal(problem['dip_latent'], latent)
    np.testing.assert_array_equal(problem['dip_bounds'], [-45., 45.])


def test_1d_apparent_dip_uses_projected_layer_depths(monkeypatch):
    from types import SimpleNamespace
    import run_DA_sequential as sequential

    monkeypatch.setattr(sequential, 'UTA0D_sim', SimpleNamespace(tool={}), raising=False)
    monkeypatch.setattr(sequential, 'UTA1D_sim', SimpleNamespace(tool={}), raising=False)
    well = {key: np.array([[value]]) for key, value in
            {'X': 0., 'Y': 0., 'Z': 100., 'Distance': 100., 'Inclination': 85., 'Azimuth': 0.}.items()}
    monkeypatch.setattr(sequential, 'wellpath', well, raising=False)
    monkeypatch.setattr(sequential, 'dims', (3, 1, 4))
    monkeypatch.setattr(sequential, 'dZ', 5.)
    bit_tvd = 100. * sequential.meter_to_feet
    monkeypatch.setattr(sequential, 'current_shift', {'z': bit_tvd - 10.}, raising=False)
    sequential._set_logging_point_state(0, 30.)
    np.testing.assert_allclose(sequential.UTA1D_sim.tool['surface_depth'],
                               bit_tvd + np.array([-10., -5., 0., 5.]) * np.cos(np.deg2rad(30.)))
    np.testing.assert_array_equal(sequential.UTA1D_sim.tool['degform'][0], [30., 0.])


def test_2d_angle_difference_wraps_phases(monkeypatch):
    from esmda_remote2d import Remote2D, SimBackendConfig
    from types import SimpleNamespace

    adapter = object.__new__(Remote2D)
    adapter.tools = [('24kHz', '15.61ft')]
    adapter.config = SimBackendConfig(concurrency=3)
    monkeypatch.setattr(adapter, 'backend', lambda: SimpleNamespace(trusts_ad=lambda fidelity: True))
    center = np.array([179.9, 1., 0., 1., 0., 1., 0., 1.])
    monkeypatch.setattr(adapter, 'run_grad', lambda *args: (center, np.zeros((8, 1)), np.zeros((8, 1))))
    def prediction(*args):
        response = center.copy()
        response[0] = (179.9 + args[-1] * 2 + 180.) % 360. - 180.
        response[1] = 1. + args[-1] * 3.
        return response
    monkeypatch.setattr(adapter, 'run_pred', prediction)
    _, _, _, derivative = adapter.run_grad_with_dip({}, 0, {}, {}, 0., step_degrees=.1)
    np.testing.assert_allclose(derivative[:2], [2., 3.])


def test_dip_gradient_runs_one_adjoint_and_two_forward_only_evaluations_concurrently():
    from threading import Barrier, Lock
    from esmda_remote2d import Remote2D, SimBackendConfig

    barrier, lock, requests = Barrier(3, timeout=5), Lock(), []
    adapter = Remote2D(SimBackendConfig(concurrency=3, orientation='bedding'),
                       (2, 1, 2), 5., 5., 5., [('24kHz', '15.61ft')])

    class Backend:
        def trusts_ad(self, fidelity):
            return fidelity == '2D'

        def evaluate_batch(self, metadata, fields):
            with lock:
                requests.append(metadata.copy())
            barrier.wait()
            angle = metadata['apparent_dip_degrees']
            prediction = np.full((1, 8), angle)
            if metadata['jacobian']:
                return prediction, [np.zeros((8, 4))], [np.zeros((8, 8))]
            return prediction, [np.empty((0, 0))]

    adapter._backend = Backend()
    fields = {'rh': np.zeros(4), 'rv': np.zeros(4)}
    well = {name: np.zeros((1, 1)) for name in ('X', 'Y', 'Z', 'Distance', 'Inclination', 'Azimuth')}
    prediction, _, _, derivative = adapter.run_grad_with_dip(fields, 0, {'x': 0., 'y': 0., 'z': 0.}, well, 5.)
    np.testing.assert_allclose(prediction, 5.)
    np.testing.assert_allclose(derivative, 1.)
    modes = {(round(row['apparent_dip_degrees'], 1), row['jacobian'], row['full_jacobian']) for row in requests}
    assert modes == {(5., True, True), (5.1, False, False), (4.9, False, False)}


def test_dip_gradient_falls_back_to_a_one_sided_difference(monkeypatch):
    from esmda_remote2d import Remote2D, SimBackendConfig
    from types import SimpleNamespace

    adapter = object.__new__(Remote2D)
    adapter.tools = [('24kHz', '15.61ft')]
    adapter.config = SimBackendConfig(concurrency=3)
    monkeypatch.setattr(adapter, 'backend', lambda: SimpleNamespace(trusts_ad=lambda fidelity: True))
    center = np.arange(8.)
    monkeypatch.setattr(adapter, 'run_grad',
                        lambda *args: (center + 2. * args[-1], np.zeros((8, 1)), np.zeros((8, 1))))
    failing = {.1}
    def prediction(*args):
        if round(args[-1], 6) in failing:
            raise RuntimeError('solver failed')
        return center + 2. * args[-1]
    monkeypatch.setattr(adapter, 'run_pred', prediction)
    _, _, _, derivative = adapter.run_grad_with_dip({}, 0, {}, {}, 0., step_degrees=.1)
    np.testing.assert_allclose(derivative, 2.)
    assert adapter.one_sided_dip_differences == 1
    failing.add(-.1)
    with pytest.raises(RuntimeError, match='Both dip perturbations failed'):
        adapter.run_grad_with_dip({}, 0, {}, {}, 0., step_degrees=.1)


def test_dip_gradient_rejects_insufficient_concurrency():
    from esmda_remote2d import Remote2D, SimBackendConfig

    adapter = Remote2D(SimBackendConfig(concurrency=2), (2, 1, 2), 5., 5., 5., [('24kHz', '15.61ft')])
    with pytest.raises(ValueError, match='concurrency of at least 3'):
        adapter.run_grad_with_dip({}, 0, {}, {}, 0.)
