# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""Fit of the InstrumentModel scale through Analysis1d."""

import numpy as np
import pytest
import scipp as sc

from easydynamics.analysis.analysis1d import Analysis1d
from easydynamics.experiment import Experiment
from easydynamics.sample_model import InstrumentModel
from easydynamics.sample_model import SampleModel
from easydynamics.sample_model.components.gaussian import Gaussian


class TestFittingWithInstrumentScale:
    def test_fit_recovers_a_free_scale(self):
        # WHEN data that are 2.5 times a model whose parameters are all fixed
        Q = sc.array(dims=['Q'], values=[1.0], unit='1/angstrom')
        energy = sc.linspace('energy', -5.0, 5.0, num=41, unit='meV')
        values = 2.5 * Gaussian(area=1.0, width=1.0).evaluate(energy.values)[np.newaxis, :]
        data = sc.DataArray(
            data=sc.array(
                dims=['Q', 'energy'], values=values, variances=np.full(values.shape, 0.01)
            ),
            coords={'Q': Q, 'energy': energy},
        )
        sample_model = SampleModel(components=Gaussian(area=1.0, width=1.0))
        sample_model.fix_all_parameters()
        analysis = Analysis1d(
            experiment=Experiment(data=data),
            sample_model=sample_model,
            instrument_model=InstrumentModel(),
            Q_index=0,
        )
        analysis.fix_energy_offset()
        analysis.scale.fixed = False

        # THEN
        analysis.fit()

        # EXPECT
        assert analysis.scale.value == pytest.approx(2.5, rel=1e-3)
