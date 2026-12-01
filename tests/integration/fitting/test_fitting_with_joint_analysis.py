# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""Fits of several data sets together through JointAnalysis, recovering known parameters."""

import numpy as np
import pytest
import scipp as sc

from easydynamics.analysis.analysis import Analysis
from easydynamics.analysis.joint_analysis import JointAnalysis
from easydynamics.experiment import Experiment
from easydynamics.sample_model import BrownianTranslationalDiffusion
from easydynamics.sample_model import Gaussian
from easydynamics.sample_model import InstrumentModel
from easydynamics.sample_model import Lorentzian
from easydynamics.sample_model import ResolutionModel
from easydynamics.sample_model import SampleModel

Q_FIRST = [0.5, 1.0, 1.5]
Q_SECOND = [1.0, 1.5, 2.0]


def make_experiment(Q, energy, values):
    data = sc.DataArray(
        data=sc.array(dims=['Q', 'energy'], values=values, variances=np.full(values.shape, 0.1)),
        coords={
            'Q': sc.array(dims=['Q'], values=Q, unit='1/angstrom'),
            'energy': sc.array(dims=['energy'], values=energy, unit='meV'),
        },
    )
    return Experiment(data=data)


class TestFittingWithJointAnalysis:
    @staticmethod
    def l2_width(analysis, Q_index):
        return analysis.sample_model.get_component_collection(Q_index)['L2'].width

    def test_fit_recovers_shared_width_from_both_data_sets(self):
        # WHEN two data sets of the same Lorentzian at overlapping Q, with different resolutions
        rng = np.random.default_rng(0)
        energy = np.linspace(-3.0, 3.0, 61)
        true_width = 0.4

        def data(Q):
            # The resolution is narrow enough to be neglected when generating the truth.
            truth = np.array([Lorentzian(area=1.0, width=true_width).evaluate(energy) for _ in Q])
            noisy = truth + rng.normal(0.0, 0.02, truth.shape)
            return make_experiment(Q, energy=energy, values=noisy)

        def analysis(name, Q, resolution_width):
            result = Analysis(
                display_name=name,
                experiment=data(Q),
                sample_model=SampleModel(components=shared),
                instrument_model=InstrumentModel(
                    resolution_model=ResolutionModel(components=Gaussian(width=resolution_width))
                ),
            )
            result.instrument_model.resolution_model.fix_all_parameters()
            result.fix_energy_offset()
            return result

        shared = Lorentzian(name='L2', area=0.7, width=0.6)
        first = analysis('first', Q_FIRST, 0.01)
        second = analysis('second', Q_SECOND, 0.02)
        joint = JointAnalysis(analyses=[first, second])

        # THEN
        results = joint.fit()

        # EXPECT one width per common Q, close to the truth, reported by both analyses
        assert len(results) == 6
        assert results[0].success
        for Q_index in range(3):
            assert self.l2_width(first, Q_index).value == pytest.approx(true_width, rel=0.15)
        assert self.l2_width(second, 0).value == self.l2_width(first, 1).value
        assert self.l2_width(second, 1).value == self.l2_width(first, 2).value
        assert self.l2_width(second, 2).value == pytest.approx(true_width, rel=0.15)

    def test_fit_recovers_shared_diffusion_coefficient(self):
        # WHEN two data sets of Brownian diffusion at partly overlapping Q
        rng = np.random.default_rng(0)
        energy = np.linspace(-3.0, 3.0, 61)
        true_D = 2.0e-9

        def analysis(name, Q):
            truth_model = BrownianTranslationalDiffusion(diffusion_coefficient=true_D, Q=Q)
            truth = np.array([
                truth_model.get_component_collections(Q_index).evaluate(energy)
                for Q_index in range(len(Q))
            ])
            noisy = truth + rng.normal(0.0, 0.02, truth.shape)
            result = Analysis(
                display_name=name,
                experiment=make_experiment(Q, energy=energy, values=noisy),
                sample_model=SampleModel(diffusion_models=shared),
                instrument_model=InstrumentModel(
                    resolution_model=ResolutionModel(components=Gaussian(width=0.01))
                ),
            )
            result.instrument_model.resolution_model.fix_all_parameters()
            result.fix_energy_offset()
            return result

        shared = BrownianTranslationalDiffusion(diffusion_coefficient=1.0e-9)
        joint = JointAnalysis(analyses=[analysis('first', Q_FIRST), analysis('second', Q_SECOND)])

        # THEN
        results = joint.fit()

        # EXPECT one diffusion coefficient, close to the truth
        assert results[0].success
        assert shared.diffusion_coefficient.value == pytest.approx(true_D, rel=0.1)

    def test_fit_recovers_the_scale_of_the_second_data_set(self):
        # WHEN two data sets of the same Lorentzian, the second three times more intense
        energy = np.linspace(-3.0, 3.0, 61)
        truth = np.array([Lorentzian(area=1.0, width=0.4).evaluate(energy) for _ in Q_FIRST])
        shared = Lorentzian(name='L2', area=0.7, width=0.6)

        def analysis(name, values):
            result = Analysis(
                display_name=name,
                experiment=make_experiment(Q_FIRST, energy=energy, values=values),
                sample_model=SampleModel(components=shared),
                instrument_model=InstrumentModel(
                    resolution_model=ResolutionModel(components=Gaussian(width=0.01))
                ),
            )
            result.instrument_model.resolution_model.fix_all_parameters()
            result.fix_energy_offset()
            return result

        first = analysis('first', truth)
        second = analysis('second', 3.0 * truth)
        joint = JointAnalysis(analyses=[first, second])

        # THEN keeping the first as the reference and freeing the scale of the second
        joint.scales[1].fixed = False
        joint.fit()

        # EXPECT one set of parameters for both, and the factor between them in the scale
        assert second.scale.value == pytest.approx(3.0, rel=0.02)
        assert first.scale.value == pytest.approx(1.0)
        for Q_index in range(3):
            assert self.l2_width(first, Q_index).value == pytest.approx(0.4, rel=0.05)
