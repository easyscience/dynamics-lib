# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest
import scipp as sc

from easydynamics.io.utils import apply_min_error
from easydynamics.io.utils import spectra_to_data_array


class TestSpectraToDataArray:
    @pytest.fixture
    def spectra(self):
        """Two spectra of X, Y, E rows."""
        return [
            np.array([[-1.0, 2.0, 0.1], [0.0, 3.0, 0.2], [1.0, 4.0, 0.3]]),
            np.array([[-1.0, 5.0, 0.4], [0.0, 6.0, 0.5], [1.0, 7.0, 0.6]]),
        ]

    def test_combines_spectra(self, spectra):
        # THEN
        data = spectra_to_data_array(spectra, Q=[0.5, 1.0], energy_unit='ueV')

        # EXPECT
        assert data.sizes == {'Q': 2, 'energy': 3}
        np.testing.assert_array_equal(data.values, [[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]])
        np.testing.assert_allclose(data.variances, [[0.01, 0.04, 0.09], [0.16, 0.25, 0.36]])
        assert sc.identical(
            data.coords['Q'], sc.array(dims=['Q'], values=[0.5, 1.0], unit='1/angstrom')
        )
        assert sc.identical(
            data.coords['energy'], sc.array(dims=['energy'], values=[-1.0, 0.0, 1.0], unit='ueV')
        )

    def test_Q_variable_is_converted(self, spectra):
        # WHEN
        Q = sc.array(dims=['Q'], values=[5.0, 10.0], unit='1/nm')

        # THEN
        data = spectra_to_data_array(spectra, Q=Q, energy_unit='meV')

        # EXPECT
        np.testing.assert_allclose(data.coords['Q'].values, [0.5, 1.0])

    def test_Q_bin_edges_are_kept(self, spectra):
        # THEN
        data = spectra_to_data_array(spectra, Q=[0.25, 0.75, 1.25], energy_unit='meV')

        # EXPECT
        np.testing.assert_array_equal(data.coords['Q'].values, [0.25, 0.75, 1.25])

    @pytest.mark.parametrize('Q', [[0.5], [[0.5, 1.0]]], ids=['length', 'ndim'])
    def test_Q_not_matching_the_spectra_raises(self, spectra, Q):
        # THEN EXPECT
        with pytest.raises(ValueError, match='one per spectrum'):
            spectra_to_data_array(spectra, Q=Q, energy_unit='meV')

    def test_different_x_raises(self, spectra):
        # WHEN
        spectra[1][0, 0] = -2.0

        # THEN EXPECT
        with pytest.raises(ValueError, match='same X values'):
            spectra_to_data_array(spectra, Q=[0.5, 1.0], energy_unit='meV')

    def test_different_length_raises(self, spectra):
        # THEN EXPECT
        with pytest.raises(ValueError, match='same X values'):
            spectra_to_data_array([spectra[0], spectra[1][:2]], Q=[0.5, 1.0], energy_unit='meV')


class TestApplyMinError:
    @pytest.fixture
    def data(self):
        return sc.DataArray(
            sc.array(
                dims=['energy'],
                values=[0.0, 1.0, 2.0],
                variances=[0.0, 0.01, 4.0],
            )
        )

    def test_none_leaves_data_alone(self, data):
        # WHEN
        original = data.copy()

        # THEN
        apply_min_error(data, None)

        # EXPECT
        assert sc.identical(data, original)

    def test_number_raises_errors_below_it(self, data):
        # THEN
        apply_min_error(data, 0.5)

        # EXPECT errors of 0 and 0.1 go up to 0.5, an error of 2 is untouched
        np.testing.assert_array_equal(data.variances, [0.25, 0.25, 4.0])
        np.testing.assert_array_equal(data.values, [0.0, 1.0, 2.0])
        assert dict(data.masks) == {}

    def test_integer_is_accepted(self, data):
        # THEN
        apply_min_error(data, 1)

        # EXPECT
        np.testing.assert_array_equal(data.variances, [1.0, 1.0, 4.0])

    def test_nan_masks_only_zero_error_bins(self, data):
        # THEN
        apply_min_error(data, np.nan)

        # EXPECT the small but non-zero error is kept, and the data itself is untouched
        np.testing.assert_array_equal(data.masks['zero_error'].values, [True, False, False])
        np.testing.assert_array_equal(data.values, [0.0, 1.0, 2.0])
        np.testing.assert_array_equal(data.variances, [0.0, 0.01, 4.0])

    @pytest.mark.parametrize('min_error', [0.0, -1.0, np.inf])
    def test_not_positive_and_finite_raises(self, data, min_error):
        # THEN EXPECT
        with pytest.raises(ValueError, match='positive and finite, or NaN'):
            apply_min_error(data, min_error)

    @pytest.mark.parametrize('min_error', ['1', True])
    def test_not_a_number_raises(self, data, min_error):
        # THEN EXPECT
        with pytest.raises(TypeError, match='min_error must be a number or None'):
            apply_min_error(data, min_error)
