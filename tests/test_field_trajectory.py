import numpy as np
import pytest

from field_trajectory import FEET_PER_METER, along_well_trajectory, read_trajectory


def test_trajectory_projects_positions_and_geographic_heading(tmp_path):
    path = tmp_path / 'trajectory.DAT'
    path.write_text('% logpt TVD MD Inc Azi East North\n'
                    '1 100 200 90 90 10 20\n'
                    '2 102 210 85 90 20 20\n'
                    '3 103 220 85 90 30 20\n')
    well, plane = along_well_trajectory(read_trajectory(path))
    np.testing.assert_allclose(well['X'][:, 0] * FEET_PER_METER, [0, 10, 20])
    np.testing.assert_allclose(well['Y'], 0)
    np.testing.assert_allclose(well['Azimuth'], 0, atol=1e-12)
    np.testing.assert_allclose(well['Distance'][:, 0] * FEET_PER_METER, [200, 210, 220])
    assert plane['heading_deg_clockwise_from_north'] == pytest.approx(90)


def test_trajectory_rejects_nonmonotonic_depth(tmp_path):
    path = tmp_path / 'trajectory.DAT'
    path.write_text('1 100 200 90 90 10 20\n2 100 200 90 90 20 20\n')
    with pytest.raises(ValueError, match='measured depth'):
        read_trajectory(path)
