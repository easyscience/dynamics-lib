# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""End-to-end ParameterAnalysis fits for the standard workflows on synthetic data."""

import numpy as np
import pytest
import scipp as sc

from easydynamics.analysis.fit_binding import FitBinding
from easydynamics.analysis.parameter_analysis import ParameterAnalysis
from easydynamics.sample_model.diffusion_model.brownian_translational_diffusion import (
    BrownianTranslationalDiffusion,
)
from easydynamics.sample_model.diffusion_model.chudley_elliott_jump_diffusion import (
    ChudleyElliottJumpDiffusion,
)
from easydynamics.sample_model.diffusion_model.delta_lorentz import DeltaLorentz
from easydynamics.sample_model.diffusion_model.jump_translational_diffusion import (
    JumpTranslationalDiffusion,
)


class TestFittingWithParameterAnalysis:
    @staticmethod
    def _dataset_from_targets(model, Q, unit_overrides=None):
        """Build a parameters Dataset from a model's own predictions (no noise)."""
        unit_overrides = unit_overrides or {}
        Q_coord = sc.array(dims=['Q'], values=Q, unit='1/angstrom')
        data = {}
        for target in model.get_fit_targets():
            values = target.function(Q)
            unit = unit_overrides.get(target.name, target.y_unit)
            factor = sc.to_unit(sc.scalar(1.0, unit=target.y_unit), unit).value
            data[target.dataset_key] = sc.DataArray(
                data=sc.array(
                    dims=['Q'],
                    values=values * factor,
                    variances=(0.01 * values * factor) ** 2,
                    unit=unit,
                ),
                coords={'Q': Q_coord},
            )
        return sc.Dataset(data)

    def test_delta_lorentz_three_target_simultaneous_fit(self):
        # WHEN: synthetic width, area, and delta area curves from a known DeltaLorentz
        Q = np.linspace(0.4, 2.0, 9)
        truth = DeltaLorentz(scale=2.0, mean_u_squared=0.3, A_0=0.6, lorentzian_width=0.12)
        dataset = self._dataset_from_targets(truth, Q)

        # THEN: fit a fresh DeltaLorentz to all three dataset keys simultaneously
        fit_model = DeltaLorentz(scale=1.5, mean_u_squared=0.2, A_0=0.5, lorentzian_width=0.1)
        pa = ParameterAnalysis(parameters=dataset, bindings=FitBinding(model=fit_model))
        pa.fit()

        # EXPECT: the shared parameters are recovered across all three curves
        assert fit_model.scale.value == pytest.approx(2.0, rel=1e-3)
        assert fit_model.mean_u_squared.value == pytest.approx(0.3, rel=1e-3)
        assert fit_model.A_0.value == pytest.approx(0.6, rel=1e-3)
        assert fit_model.lorentzian_width.value == pytest.approx(0.12, rel=1e-3)

    def test_jump_diffusion_width_only_fit(self):
        # WHEN: synthetic widths from a known jump diffusion model
        Q = np.linspace(0.4, 2.0, 9)
        truth = JumpTranslationalDiffusion(diffusion_coefficient=2.4e-9, relaxation_time=2.0)
        dataset = self._dataset_from_targets(truth, Q)

        # THEN: fit only the width prediction
        fit_model = JumpTranslationalDiffusion(diffusion_coefficient=1.0e-9, relaxation_time=1.0)
        fit_model.scale.fixed = True
        pa = ParameterAnalysis(
            parameters=dataset, bindings=FitBinding(model=fit_model, targets=['width'])
        )
        pa.fit()

        # EXPECT
        assert fit_model.diffusion_coefficient.value == pytest.approx(2.4e-9, rel=1e-3)
        assert fit_model.relaxation_time.value == pytest.approx(2.0, rel=1e-3)

    def test_diffusion_fit_converts_dataset_units(self):
        # WHEN: the dataset stores widths in ueV and Q in 1/nm, while the model works in meV
        # and 1/angstrom (regression: diffusion fits used to ignore units entirely, silently
        # misfitting scaled data)
        Q = np.linspace(0.4, 2.0, 9)
        truth = BrownianTranslationalDiffusion(diffusion_coefficient=2.4e-9)
        width_target = {t.name: t for t in truth.get_fit_targets()}['width']
        widths_mev = width_target.function(Q)

        Q_coord = sc.array(dims=['Q'], values=Q * 10, unit='1/nm')  # 1 1/angstrom = 10 1/nm
        dataset = sc.Dataset({
            width_target.dataset_key: sc.DataArray(
                data=sc.array(
                    dims=['Q'],
                    values=widths_mev * 1000,  # meV -> ueV
                    variances=(0.01 * widths_mev * 1000) ** 2,
                    unit='ueV',
                ),
                coords={'Q': Q_coord},
            )
        })

        # THEN
        fit_model = BrownianTranslationalDiffusion(diffusion_coefficient=1.0e-9)
        fit_model.scale.fixed = True
        pa = ParameterAnalysis(
            parameters=dataset, bindings=FitBinding(model=fit_model, targets=['width'])
        )
        pa.fit()

        # EXPECT: the diffusion coefficient is recovered despite the unit differences
        assert fit_model.diffusion_coefficient.value == pytest.approx(2.4e-9, rel=1e-3)

    def test_chudley_elliott_diffusion_width_only_fit(self):
        # WHEN: synthetic widths from a known chudley-elliott diffusion model
        Q = np.linspace(0.4, 2.0, 9)
        truth = ChudleyElliottJumpDiffusion(residence_time=2.0, jump_length=2.0)
        dataset = self._dataset_from_targets(truth, Q)

        # THEN: fit only the width prediction
        fit_model = ChudleyElliottJumpDiffusion(residence_time=1.0, jump_length=1.0)
        fit_model.scale.fixed = True
        pa = ParameterAnalysis(
            parameters=dataset, bindings=FitBinding(model=fit_model, targets=['width'])
        )
        pa.fit()

        # EXPECT
        assert fit_model.residence_time.value == pytest.approx(2.0, rel=1e-3)
        assert fit_model.jump_length.value == pytest.approx(2.0, rel=1e-3)
