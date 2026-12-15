# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""Helpers shared by the file loaders."""

import math
from numbers import Real

import numpy as np
import scipp as sc
from numpy.typing import ArrayLike


def spectra_to_data_array(
    spectra: list[np.ndarray], Q: sc.Variable | ArrayLike, energy_unit: str
) -> sc.DataArray:
    """
    Combine spectra read from a text file into one data array.

    Parameters
    ----------
    spectra : list[np.ndarray]
        One array of ``X, Y, E`` rows per spectrum, where X is energy transfer.
    Q : sc.Variable | ArrayLike
        Q of each spectrum, or Q bin edges, one more than there are spectra. A plain array is taken
        to be in 1/angstrom; a ``sc.Variable`` is converted to it.
    energy_unit : str
        Unit of the X column.

    Returns
    -------
    sc.DataArray
        Dims ``('Q', 'energy')``, with ``Q`` in 1/angstrom and variances from the errors.

    Raises
    ------
    ValueError
        If the spectra do not share their X values, or ``Q`` is not one-dimensional with one value
        per spectrum or one more.
    """
    energy = spectra[0][:, 0]
    for spectrum in spectra[1:]:
        if spectrum.shape != spectra[0].shape or not np.allclose(
            spectrum[:, 0], energy, equal_nan=True
        ):
            raise ValueError('Every spectrum must have the same X values')

    if isinstance(Q, sc.Variable):
        Q = sc.to_unit(Q, '1/angstrom').values
    Q = np.array(Q, dtype=float)
    if Q.ndim != 1 or Q.size not in (len(spectra), len(spectra) + 1):
        raise ValueError(
            f'Q must be one-dimensional with {len(spectra)} values, one per spectrum, or '
            f'{len(spectra) + 1} bin edges, not shape {Q.shape}'
        )

    rows = np.array(spectra)
    return sc.DataArray(
        data=sc.array(dims=['Q', 'energy'], values=rows[:, :, 1], variances=rows[:, :, 2] ** 2),
        coords={
            'Q': sc.array(dims=['Q'], values=Q, unit='1/angstrom'),
            'energy': sc.array(dims=['energy'], values=energy, unit=energy_unit),
        },
    )


def apply_min_error(data: sc.DataArray, min_error: float | None) -> None:
    """
    Deal with bins whose error is too small to weight a fit by.

    Reduced data often has bins with zero counts and therefore zero error, typically far from the
    elastic line. A fit weights each bin by one over its error, so these bins cannot be fitted as
    they are.

    Parameters
    ----------
    data : sc.DataArray
        The loaded data, with variances. Changed in place.
    min_error : float | None
        None leaves the data as it is. A positive number raises every error below it to it, in the
        same units as the intensity. NaN instead masks the bins whose error is zero with a
        ``'zero_error'`` mask, so fits and rebinning leave them out. Those bins are usually ones in
        which nothing was counted, so leaving them out raises the average intensity wherever they
        are common, as when rebinning low-count data; a floor keeps them, with a small weight, and
        is then the better choice.

    Raises
    ------
    TypeError
        If ``min_error`` is not a number or None.
    ValueError
        If ``min_error`` is not positive and finite, or NaN.
    """
    if min_error is None:
        return
    if not isinstance(min_error, Real) or isinstance(min_error, bool):
        raise TypeError(f'min_error must be a number or None, not {type(min_error).__name__}')

    if math.isnan(min_error):
        data.masks['zero_error'] = sc.array(dims=data.dims, values=data.variances == 0)
    elif min_error > 0 and math.isfinite(min_error):
        data.variances = np.maximum(data.variances, min_error**2)
    else:
        raise ValueError(f'min_error must be positive and finite, or NaN, not {min_error}')
