"""Bounded along-plane apparent dip and its Gaussian latent parameter."""

import numpy as np


def physical_dip(latent, bounds=(-45., 45.)):
    """Map an unconstrained latent to degrees inside the specified open interval."""
    lower, upper = np.asarray(bounds, dtype=float)
    if not np.isfinite([lower, upper]).all() or not -90 < lower < upper < 90:
        raise ValueError('Apparent dip bounds must be finite, increasing and inside (-90, 90) degrees')
    values = np.asarray(latent, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Apparent dip latent must be finite')
    return (lower + upper) / 2 + (upper - lower) / 2 * np.tanh(values)


def latent_dip(dip_degrees, bounds=(-45., 45.)):
    """Inverse transform for an angle strictly inside the dip bounds."""
    physical_dip(0., bounds)
    lower, upper = np.asarray(bounds, dtype=float)
    dip = np.asarray(dip_degrees, dtype=float)
    fraction = (dip - (lower + upper) / 2) / ((upper - lower) / 2)
    if not np.isfinite(fraction).all() or np.any(np.abs(fraction) >= 1):
        raise ValueError('Initial apparent dip must lie strictly inside the bounds')
    return np.arctanh(fraction)


def dip_derivative(latent, bounds=(-45., 45.)):
    """Degrees per unit latent, for a 2D finite-difference/adjoint chain rule."""
    angle = physical_dip(latent, bounds)
    lower, upper = np.asarray(bounds, dtype=float)
    mid, half = (lower + upper) / 2, (upper - lower) / 2
    return half * (1 - ((angle - mid) / half) ** 2)
