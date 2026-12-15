"""Read a field trajectory into an along-well vertical-plane coordinate system."""

from pathlib import Path

import numpy as np


FEET_PER_METER = 3.28084


def read_trajectory(path):
    """Read log point, TVD, MD, inclination, azimuth, east and north in feet/degrees."""
    values = np.loadtxt(Path(path), comments='%', encoding='latin1', ndmin=2)
    if values.shape[1] != 7 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('Trajectory must contain at least two finite seven-column rows')
    if not np.array_equal(values[:, 0], np.arange(1, len(values) + 1)):
        raise ValueError('Trajectory log points must be consecutive and one-based')
    if np.any(np.diff(values[:, 2]) <= 0):
        raise ValueError('Trajectory measured depth must strictly increase')
    if np.any((values[:, 3] < 0) | (values[:, 3] > 180)):
        raise ValueError('Trajectory inclination must lie in [0, 180] degrees')
    return values


def along_well_trajectory(values):
    """Return simulator well arrays in metres and the fixed plane's geographic direction.

    The input azimuth is clockwise from north; X and Y are east and north. The
    simulator's x axis is the horizontal start-to-end direction, with a
    right-handed perpendicular y axis. Its azimuth is measured from that x
    axis towards y. Inclination and measured depth are preserved.
    """
    values = np.asarray(values, dtype=float)
    delta = values[-1, 5:7] - values[0, 5:7]
    distance = np.linalg.norm(delta)
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError('Cannot define an along-well plane from coincident endpoints')
    axis = delta / distance
    cross = np.array([-axis[1], axis[0]])
    positions = values[:, 5:7] - values[0, 5:7]
    azimuth = np.deg2rad(values[:, 4])
    directions = np.column_stack([np.sin(azimuth), np.cos(azimuth)])
    relative = np.rad2deg(np.arctan2(directions @ cross, directions @ axis))
    result = {'X': (positions @ axis / FEET_PER_METER)[:, None],
              'Y': (positions @ cross / FEET_PER_METER)[:, None],
              'Z': (values[:, 1] / FEET_PER_METER)[:, None],
              'Distance': (values[:, 2] / FEET_PER_METER)[:, None],
              'Inclination': values[:, 3, None].copy(), 'Azimuth': relative[:, None]}
    metadata = {'origin_east_north_ft': values[0, 5:7].tolist(),
                'axis_east_north': axis.tolist(),
                'heading_deg_clockwise_from_north': float(np.rad2deg(np.arctan2(axis[0], axis[1])) % 360.),
                'max_cross_track_ft': float(np.max(np.abs(positions @ cross)))}
    return result, metadata
