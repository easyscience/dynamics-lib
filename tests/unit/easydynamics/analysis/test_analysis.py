# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

from collections import Counter
from copy import copy
from unittest.mock import MagicMock
from unittest.mock import patch

import numpy as np
import pytest
import scipp as sc
from easyscience.fitting.minimizers import Minimizers
from easyscience.fitting.multi_fitter import MultiFitter

import easydynamics as edyn
import easydynamics.sample_model as sm
from easydynamics.analysis.analysis import Analysis
from easydynamics.experiment import Experiment
from easydynamics.sample_model import DeltaLorentz
from easydynamics.sample_model import InstrumentModel
from easydynamics.sample_model import SampleModel
from easydynamics.sample_model.components.gaussian import Gaussian
from easydynamics.settings.convolution_settings import ConvolutionSettings
from easydynamics.settings.detailed_balance_settings import DetailedBalanceSettings
from easydynamics.variable import Parameter

Q_VALUES = [0.5, 1.0, 1.5]


class TestAnalysis:
    @pytest.fixture
    def analysis(self):
        Q = sc.array(dims=['Q'], values=[1, 2, 3], unit='1/Angstrom')
        energy = sc.array(dims=['energy'], values=[10.0, 20.0, 30.0], unit='meV')
        data = sc.array(
            dims=['Q', 'energy'],
            values=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
            variances=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]],
        )

        data_array = sc.DataArray(data=data, coords={'Q': Q, 'energy': energy})

        experiment = Experiment(data=data_array)
        sample_model = SampleModel(
            components=Gaussian(name='GaussianName'), display_name='Gaussian'
        )
        instrument_model = InstrumentModel()

        return Analysis(
            display_name='TestAnalysis',
            experiment=experiment,
            sample_model=sample_model,
            instrument_model=instrument_model,
            extra_parameters=None,
        )

    @pytest.fixture
    def analysis_single_Q(self):
        Q = sc.array(dims=['Q'], values=[1, 2, 3], unit='1/Angstrom')
        energy = sc.array(dims=['energy'], values=[10.0, 20.0, 30.0], unit='meV')
        data = sc.array(
            dims=['Q', 'energy'],
            values=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
            variances=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]],
        )

        data_array = sc.DataArray(data=data, coords={'Q': Q, 'energy': energy})

        experiment = Experiment(data=data_array)
        experiment.rebin({'Q': 1})
        sample_model = SampleModel(
            components=Gaussian(name='GaussianName'), display_name='Gaussian'
        )
        instrument_model = InstrumentModel()

        return Analysis(
            display_name='TestAnalysis',
            experiment=experiment,
            sample_model=sample_model,
            instrument_model=instrument_model,
            extra_parameters=None,
        )

    @pytest.fixture
    def multi_q_analysis(self):
        # Three Q indices sharing one Gaussian, so the per-Q parameter copies collide by name.
        energy_values = np.linspace(-5.0, 5.0, 15)
        rows = [2.0 * np.exp(-0.5 * (energy_values / (0.8 + 0.4 * q**2)) ** 2) for q in Q_VALUES]
        observed = np.vstack(rows)
        experiment = Experiment(
            data=sc.DataArray(
                data=sc.array(
                    dims=['Q', 'energy'],
                    values=observed,
                    variances=np.full_like(observed, 0.01),
                ),
                coords={
                    'Q': sc.array(dims=['Q'], values=Q_VALUES, unit='1/Angstrom'),
                    'energy': sc.array(dims=['energy'], values=energy_values, unit='meV'),
                },
            )
        )

        return Analysis(
            display_name='TestMultiQ',
            experiment=experiment,
            sample_model=SampleModel(components=Gaussian(area=2.0, width=1.0)),
            instrument_model=InstrumentModel(),
        )

    def test_init(self, analysis):
        # WHEN THEN

        # EXPECT
        assert analysis.display_name == 'TestAnalysis'
        assert isinstance(analysis._experiment, Experiment)
        assert isinstance(analysis._sample_model, SampleModel)
        assert isinstance(analysis._instrument_model, InstrumentModel)
        assert analysis._extra_parameters == []
        assert np.array_equal(analysis.Q.values, [1, 2, 3])
        assert len(analysis.analysis_list) == 3

    def test_init_raises_with_invalid_experiment(self):
        # WHEN / THEN / EXPECT
        with pytest.raises(
            TypeError,
            match='experiment must be an instance of Experiment',
        ):
            Analysis(experiment='invalid_experiment')

    def test_analysis_list_contains_all_Q_indices(self, analysis):
        # WHEN THEN

        # EXPECT
        assert len(analysis.analysis_list) == 3
        for i in range(3):
            assert analysis.analysis_list[i].Q_index == i

    def test_analysis_list_shares_convolution_settings(self, analysis):
        # WHEN THEN EXPECT: every Analysis1d holds the same ConvolutionSettings object, so
        # user changes to analysis.convolution_settings reach all Q indices (regression:
        # per-Q copies silently detached the settings)
        for analysis1d in analysis.analysis_list:
            assert analysis1d.convolution_settings is analysis.convolution_settings

    def test_convolution_settings_changes_reach_all_Q(self, analysis):
        # WHEN: the analysis list has been built
        assert len(analysis.analysis_list) == 3

        # THEN: mutate the settings on the Analysis after the fact
        analysis.convolution_settings.upsample_factor = 20

        # EXPECT: the per-Q analyses see the new value
        for analysis1d in analysis.analysis_list:
            assert analysis1d.convolution_settings.upsample_factor == 20

    def test_analysis_list_setter_raises(self, analysis):
        # WHEN / THEN / EXPECT
        with pytest.raises(
            AttributeError,
            match='analysis_list is read-only',
        ):
            analysis.analysis_list = 'invalid_analysis_list'

    def test_calculate_with_Q_index(self, analysis):
        # WHEN
        analysis.analysis_list[1].calculate = MagicMock(return_value=np.array([4.0, 5.0, 6.0]))

        # THEN
        result = analysis.calculate(Q_index=1)

        # EXPECT
        analysis.analysis_list[1].calculate.assert_called_once()
        _, kwargs = analysis.analysis_list[1].calculate.call_args
        assert sc.identical(kwargs['energy'], analysis.energy)
        np.testing.assert_array_equal(result, np.array([4.0, 5.0, 6.0]))

    def test_calculate_with_Q_index_and_energy(self, analysis):
        # WHEN
        analysis.analysis_list[1].calculate = MagicMock(return_value=np.array([4.0, 5.0, 6.0]))
        energy = sc.array(dims=['energy'], values=[20.0, 30.0, 40.0], unit='meV')

        # THEN
        result = analysis.calculate(Q_index=1, energy=energy)

        # EXPECT
        analysis.analysis_list[1].calculate.assert_called_once()
        _, kwargs = analysis.analysis_list[1].calculate.call_args
        assert kwargs['energy'] is energy
        np.testing.assert_array_equal(result, np.array([4.0, 5.0, 6.0]))

    def test_calculate_without_Q_index(self, analysis):
        # WHEN
        for i in range(3):
            analysis.analysis_list[i].calculate = MagicMock(
                return_value=np.array([1.0, 2.0, 3.0]) + i
            )

        # THEN
        result = analysis.calculate()

        # EXPECT
        for i in range(3):
            analysis.analysis_list[i].calculate.assert_called_once()
            np.testing.assert_array_equal(result[i], np.array([1.0, 2.0, 3.0]) + i)

    def test_calculate_with_invalid_Q_index(self, analysis):
        # WHEN / THEN / EXPECT
        with pytest.raises(
            IndexError,
            match='Q_index 3 is out of bounds',
        ):
            analysis.calculate(Q_index=3)

    def test_fit_no_Q_values_raises(self, analysis):
        # WHEN
        analysis.experiment = Experiment()

        # THEN EXPECT
        with pytest.raises(
            ValueError,
            match='No Q values available for fitting',
        ):
            analysis.fit()

    def test_fit_fit_method_independent_with_Q_index(self, analysis):
        # WHEN
        analysis.analysis_list[1].fit = MagicMock(return_value='fit_result_Q1')

        # THEN
        result = analysis.fit(fit_method='independent', Q_index=1)

        # EXPECT
        analysis.analysis_list[1].fit.assert_called_once()
        assert result == 'fit_result_Q1'

    def test_fit_fit_method_independent_without_Q_index(self, analysis):
        # WHEN
        for i in range(3):
            analysis.analysis_list[i].fit = MagicMock(return_value=f'fit_result_Q{i}')

        # THEN
        result = analysis.fit(fit_method='independent')

        # EXPECT
        for i in range(3):
            analysis.analysis_list[i].fit.assert_called_once()
            assert result[i] == f'fit_result_Q{i}'

    def test_fit_fit_method_simultaneous(self, analysis):
        # WHEN
        analysis._fit_all_Q_simultaneously = MagicMock(return_value='simultaneous_fit_result')

        # THEN
        result = analysis.fit(fit_method='simultaneous')

        # EXPECT
        analysis._fit_all_Q_simultaneously.assert_called_once()
        assert result == 'simultaneous_fit_result'

    def test_fit_with_invalid_fit_method(self, analysis):
        # WHEN / THEN / EXPECT
        with pytest.raises(
            ValueError,
            match=r"Invalid fit method. Choose 'independent' or 'simultaneous'.",
        ):
            analysis.fit(fit_method='invalid_fit_method')

    def test_plot_data_and_model_not_in_notebook_raises(self, analysis):
        # WHEN / THEN / EXPECT
        with (
            patch('easydynamics.analysis.analysis._in_notebook', return_value=False),
            pytest.raises(
                RuntimeError,
                match=r'can only be used in a Jupyter notebook environment',
            ),
        ):
            analysis.plot_data_and_model()

    def test_plot_data_and_model_Q_index(self, analysis):

        # WHEN
        analysis.analysis_list[1].plot_data_and_model = MagicMock(return_value='plot_Q1')

        kwargs = {
            'marker': {'amplitude': 'x', 'width': 's'},
            'title': 'My Plot',
        }

        # THEN
        result = analysis.plot_data_and_model(
            Q_index=1, plot_components=True, add_background=True, **kwargs
        )

        # EXPECT
        analysis.analysis_list[1].plot_data_and_model.assert_called_once_with(
            plot_components=True,
            add_background=True,
            plot_residuals=False,
            energy=None,
            **kwargs,
        )
        assert result == 'plot_Q1'

    def test_plot_data_and_model_no_data_raises(self, analysis):
        # WHEN
        analysis.experiment = Experiment()

        # THEN EXPECT
        with pytest.raises(
            ValueError,
            match='No data to plot',
        ):
            analysis.plot_data_and_model()

    def test_plot_data_and_model_invalid_plot_components_raises(self, analysis):
        # WHEN / THEN / EXPECT

        with (
            patch('easydynamics.analysis.analysis._in_notebook', return_value=True),
            pytest.raises(
                TypeError,
                match='plot_components must be True or False',
            ),
        ):
            analysis.plot_data_and_model(plot_components='not_a_boolean')

    def test_plot_data_and_model_invalid_add_background_raises(self, analysis):
        # WHEN / THEN / EXPECT
        with (
            patch('easydynamics.analysis.analysis._in_notebook', return_value=True),
            pytest.raises(
                TypeError,
                match='add_background must be True or False',
            ),
        ):
            analysis.plot_data_and_model(add_background='not_a_boolean')

    def test_plot_data_and_model_invalid_plot_residuals_raises(self, analysis):
        # WHEN / THEN / EXPECT
        with (
            patch('easydynamics.analysis.analysis._in_notebook', return_value=True),
            pytest.raises(
                TypeError,
                match='plot_residuals must be True or False',
            ),
        ):
            analysis.plot_data_and_model(plot_residuals='not_a_boolean')

    @pytest.mark.parametrize(
        'plot_components, expect_components',
        [
            (False, False),
            (True, True),
        ],
        ids=[
            'No components',
            'With components',
        ],
    )
    def test_plot_data_and_model(
        self,
        analysis,
        plot_components,
        expect_components,
    ):
        # WHEN
        fake_widget = MagicMock()
        fake_widget.slider_toggler = MagicMock()

        fake_fig = MagicMock()
        fake_fig.bottom_bar = [MagicMock()]
        fake_fig.bottom_bar[0].controls = {'test': fake_widget}

        with (
            patch('plopp.slicer', return_value=fake_fig) as mock_slicer,
            patch('easydynamics.analysis.analysis._in_notebook', return_value=True),
        ):
            # THEN
            fig = analysis.plot_data_and_model(plot_components=plot_components)

        # EXPECT
        assert fig is fake_fig

        mock_slicer.assert_called_once()

        args, kwargs = mock_slicer.call_args

        datagroup = args[0]

        assert isinstance(datagroup, sc.DataGroup)

        assert 'Data' in datagroup
        assert 'Model' in datagroup

        component_keys = set(datagroup.keys()) - {'Data', 'Model'}

        if expect_components:
            assert len(component_keys) > 0

            for key in component_keys:
                assert kwargs['linestyle'][key] == '--'
                assert kwargs['marker'][key] is None
        else:
            assert component_keys == set()

        # Default plotting kwargs
        assert kwargs['title'] == analysis.display_name

        assert kwargs['linestyle']['Data'] == 'none'
        assert kwargs['linestyle']['Model'] == '-'

        assert kwargs['marker']['Data'] == 'o'
        assert kwargs['marker']['Model'] is None

        assert kwargs['color']['Data'] == 'black'
        assert kwargs['color']['Model'] == 'red'

        assert kwargs['markerfacecolor']['Data'] == 'none'
        assert kwargs['markerfacecolor']['Model'] == 'none'

        assert kwargs['keep'] == 'energy'

        # Widget toggler updated
        assert fake_widget.slider_toggler.value == '-o-'

    @pytest.mark.parametrize('plot_residuals', [False, True])
    def test_plot_data_and_model_relabels_the_components(self, analysis, plot_residuals):
        # WHEN
        fake_fig = MagicMock()
        fake_fig.bottom_bar = [MagicMock()]
        fake_fig.bottom_bar[0].controls = {}

        # THEN
        with (
            patch('plopp.slicer', return_value=fake_fig),
            patch(
                'easydynamics.analysis.analysis.slicerplot_with_residuals', return_value=fake_fig
            ),
            patch('easydynamics.analysis.analysis._in_notebook', return_value=True),
            patch.object(analysis, '_label_components_by_display_name') as relabel,
        ):
            analysis.plot_data_and_model(plot_residuals=plot_residuals)

        # EXPECT
        relabel.assert_called_once_with(fake_fig, Q_index=0)

    def test_plot_data_and_model_with_residuals(
        self,
        analysis,
    ):
        # WHEN
        fake_widget = MagicMock()
        fake_widget.slider_toggler = MagicMock()

        fake_fig = MagicMock()
        fake_fig.bottom_bar = [MagicMock()]
        fake_fig.bottom_bar[0].controls = {'test': fake_widget}

        with (
            patch(
                'easydynamics.analysis.analysis.slicerplot_with_residuals',
                return_value=fake_fig,
            ) as mock_residuals,
            patch('easydynamics.analysis.analysis._in_notebook', return_value=True),
        ):
            # THEN
            fig = analysis.plot_data_and_model(
                plot_components=True,
                plot_residuals=True,
            )

        # EXPECT
        assert fig is fake_fig
        mock_residuals.assert_called_once()

        args, kwargs = mock_residuals.call_args
        datagroup = args[0]

        assert isinstance(datagroup, sc.DataGroup)
        assert 'Data' in datagroup
        assert 'Model' in datagroup
        assert 'Residuals' in datagroup

        # residual styling
        assert kwargs['linestyle']['Residuals'] == 'none'
        assert kwargs['marker']['Residuals'] == 'o'
        assert kwargs['color']['Residuals'] == 'blue'
        assert kwargs['markerfacecolor']['Residuals'] == 'none'

        # still respects global metadata
        assert kwargs['title'] == analysis.display_name
        assert kwargs['keep'] == 'energy'

    @pytest.mark.parametrize('include_residuals', [True, False])
    def test_data_and_model_to_datagroup(self, analysis, include_residuals):
        # WHEN a custom energy grid is passed
        energy = sc.array(dims=['energy'], values=[20.0, 30.0, 40.0], unit='meV')

        # THEN residuals cannot be computed on a custom grid, so they are omitted with a warning
        if include_residuals:
            with pytest.warns(UserWarning, match='omitted'):
                datagroup = analysis.data_and_model_to_datagroup(
                    energy=energy, include_residuals=include_residuals
                )
        else:
            datagroup = analysis.data_and_model_to_datagroup(
                energy=energy, include_residuals=include_residuals
            )

        # EXPECT
        assert isinstance(datagroup, sc.DataGroup)
        assert 'Data' in datagroup
        assert 'Model' in datagroup
        assert sc.identical(datagroup['Data'], analysis.experiment.binned_data)
        assert sc.identical(datagroup['Model'], analysis._create_model_array(energy=energy))
        assert 'Residuals' not in datagroup

    def test_data_and_model_to_datagroup_residuals_on_experiment_grid(self, analysis):
        # WHEN no custom energy grid is given

        # THEN
        datagroup = analysis.data_and_model_to_datagroup(include_residuals=True)

        # EXPECT residuals present and consistent with the data and model on the same grid
        assert 'Residuals' in datagroup
        assert sc.identical(
            datagroup['Residuals'],
            analysis.experiment.binned_data - analysis._create_model_array(),
        )

    def test_data_and_model_to_datagroup_no_data_raises(self, analysis):
        # WHEN
        analysis.experiment._binned_data = None

        # THEN EXPECT
        with pytest.raises(
            ValueError,
            match='No data to include in DataGroup',
        ):
            analysis.data_and_model_to_datagroup()

    def test_data_and_model_to_datagroup_no_Q_raises(self, analysis):
        with (
            patch.object(type(analysis), 'Q', new=None),
            pytest.raises(
                ValueError,
                match='No Q values available for creating DataGroup',
            ),
        ):
            analysis.data_and_model_to_datagroup()

    def test_data_and_model_to_datagroup_add_background_not_bool_raises(self, analysis):
        # WHEN / THEN / EXPECT
        with pytest.raises(
            TypeError,
            match=r'add_background must be True or False',
        ):
            analysis.data_and_model_to_datagroup(add_background='not_a_boolean')

    def test_data_and_model_to_datagroup_include_components_not_bool_raises(self, analysis):
        # WHEN / THEN / EXPECT
        with pytest.raises(
            TypeError,
            match=r'include_components must be True or False',
        ):
            analysis.data_and_model_to_datagroup(include_components='not_a_boolean')

    def test_data_and_model_to_datagroup_include_residuals_not_bool_raises(self, analysis):
        # WHEN / THEN / EXPECT
        with pytest.raises(
            TypeError,
            match=r'include_residuals must be True or False',
        ):
            analysis.data_and_model_to_datagroup(include_residuals='not_a_boolean')

    def test_parameters_to_dataset(self, analysis):
        # WHEN
        analysis.sample_model.append_component(
            Gaussian(name='Gaussian2Name', display_name='Gaussian2', area=0.5)
        )
        # THEN
        parameters_dataset = analysis.parameters_to_dataset()

        # EXPECT
        assert isinstance(parameters_dataset, sc.Dataset)
        parameter_names = [
            'GaussianName area',
            'GaussianName center',
            'GaussianName width',
            'Gaussian2Name area',
            'Gaussian2Name center',
            'Gaussian2Name width',
            'energy_offset',
        ]
        for parameter_name in parameter_names:
            assert parameter_name in parameters_dataset
            assert 'Q' in parameters_dataset[parameter_name].dims

    def test_parameters_to_dataset_different_units(self, analysis):

        # WHEN
        analysis.sample_model.append_component(
            Gaussian(name='Gaussian2Name', display_name='Gaussian2', area=0.5)
        )

        # Convert the unit of a component to eV.
        analysis.sample_model.get_component_collection(Q_index=1)[0].convert_x_unit('eV')

        # THEN
        parameters_dataset = analysis.parameters_to_dataset()

        # EXPECT
        assert isinstance(parameters_dataset, sc.Dataset)
        parameter_names = [
            'GaussianName area',
            'GaussianName center',
            'GaussianName width',
            'Gaussian2Name area',
            'Gaussian2Name center',
            'Gaussian2Name width',
            'energy_offset',
        ]
        for parameter_name in parameter_names:
            assert parameter_name in parameters_dataset
            assert 'Q' in parameters_dataset[parameter_name].dims

    def test_parameters_to_dataset_raises_on_duplicate_names(self, analysis):
        # Add a second Gaussian with the same parameter names as the first. Appending and the
        # later per-Q copy both warn about the duplicate names; capture them so the test suite
        # stays warning-clean.
        with pytest.warns(UserWarning, match='Duplicate component names'):
            analysis.sample_model.append_component(
                Gaussian(name='GaussianName', display_name='Gaussian2', area=0.5)
            )

        with (
            pytest.warns(UserWarning, match='Duplicate component names'),
            pytest.raises(ValueError, match='Duplicate parameter names'),
        ):
            analysis.parameters_to_dataset()

    @pytest.mark.parametrize(
        'parameter_names',
        [
            123,  # not str or list
            ['parameter_name', 123],  # list contains non-string
            {'a': 1},  # completely wrong type
        ],
        ids=[
            'not_string_or_list',
            'list_contains_non_string',
            'wrong_container_type',
        ],
    )
    def test_plot_parameters_raises_with_invalid_parameter_names(self, analysis, parameter_names):

        with pytest.raises(
            TypeError,
            match='names must be a string or a list of strings',
        ):
            analysis.plot_parameters(names=parameter_names)

    def test_plot_parameters_raises_with_nonexistent_parameter_names(self, analysis):
        with pytest.raises(
            ValueError,
            match='not found in dataset',
        ):
            analysis.plot_parameters(names='nonexistent_parameter')

    def test_plot_parameters(self, analysis):

        # WHEN

        # Mock all the methods that are called.
        fake_fig = object()
        user_kwargs = {
            'title': 'My Plot',
            'marker': {'amplitude': 'x', 'width': 's'},
        }

        Q = sc.array(dims=['Q'], values=[0.5, 1.0], unit='1/angstrom')
        fake_dataset = sc.Dataset(
            data={
                'amplitude': sc.array(dims=['Q'], values=[1.0, 2.0]),
                'width': sc.array(dims=['Q'], values=[0.1, 0.2], unit='meV'),
            },
            coords={'Q': Q},
        )

        analysis.parameters_to_dataset = MagicMock(return_value=fake_dataset)

        with patch('plopp.plot', return_value=fake_fig) as mock_plot:
            # THEN
            result = analysis.plot_parameters(**user_kwargs)

        # EXPECT
        mock_plot.assert_called_once()

        # Inspect arguments
        args, kwargs = mock_plot.call_args

        dataset_passed = args[0]

        assert list(dataset_passed) == list(fake_dataset)
        for name, data_array in dataset_passed.items():
            assert sc.identical(data_array, fake_dataset[name])

        # Check default kwargs. No coords kwarg: plopp's coords= drops the names that the
        # per-line style dicts are keyed by.
        assert 'coords' not in kwargs

        assert 'linestyle' in kwargs
        assert kwargs['linestyle'] == {
            'amplitude': 'none',
            'width': 'none',
        }

        assert 'markerfacecolor' in kwargs
        assert kwargs['markerfacecolor'] == {
            'amplitude': 'none',
            'width': 'none',
        }

        # Check that user kwargs override defaults
        assert kwargs['marker'] == user_kwargs['marker']
        assert kwargs['title'] == 'My Plot'

        # and that we return the figure
        assert result is fake_fig

    def test_plot_parameters_against_Q_squared(self, analysis):
        # WHEN
        Q = sc.array(dims=['Q'], values=[0.5, 1.0], unit='1/angstrom')
        fake_dataset = sc.Dataset(
            data={'width': sc.array(dims=['Q'], values=[0.1, 0.2], unit='meV')},
            coords={'Q': Q},
        )
        analysis.parameters_to_dataset = MagicMock(return_value=fake_dataset)

        # THEN
        with patch('plopp.plot') as mock_plot:
            analysis.plot_parameters(x_axis='Q^2')

        # EXPECT the parameters are plotted against a Q^2 dimension
        args, kwargs = mock_plot.call_args
        assert 'coords' not in kwargs
        assert args[0]['width'].dims == ('Q^2',)
        assert sc.identical(args[0]['width'].coords['Q^2'], (Q**2).rename_dims(Q='Q^2'))

    @pytest.mark.parametrize('x_axis', ['Q', 'Q^2'])
    def test_plot_parameters_applies_styles(self, analysis, x_axis):
        # WHEN rendering for real, without mocking plopp
        Q = sc.array(dims=['Q'], values=[0.5, 1.0], unit='1/angstrom')
        fake_dataset = sc.Dataset(
            data={'width': sc.array(dims=['Q'], values=[0.1, 0.2], unit='meV')},
            coords={'Q': Q},
        )
        analysis.parameters_to_dataset = MagicMock(return_value=fake_dataset)

        # THEN
        fig = analysis.plot_parameters(x_axis=x_axis, marker={'width': 's'})

        # EXPECT the per-line styles reach the line, which is labelled by name
        lines = {line.get_label(): line for line in fig.ax.get_lines()}
        assert lines['width'].get_linestyle() == 'None'
        assert lines['width'].get_marker() == 's'
        assert lines['width'].get_markerfacecolor() == 'none'

    def test_fix_and_free_energy_offset(self, analysis):
        # EXPECT
        offsets = analysis.instrument_model.get_energy_offset()
        for offset in offsets:
            assert offset.fixed is False

        # THEN
        analysis.fix_energy_offset()

        # EXPECT
        for offset in offsets:
            assert offset.fixed is True

        # THEN
        analysis.free_energy_offset()

        # EXPECT
        for offset in offsets:
            assert offset.fixed is False

        # THEN
        analysis.fix_energy_offset(Q_index=1)

        # EXPECT
        for i, offset in enumerate(offsets):
            if i == 1:
                assert offset.fixed is True
            else:
                assert offset.fixed is False

        # THEN
        analysis.free_energy_offset(Q_index=1)

        # EXPECT
        for offset in offsets:
            assert offset.fixed is False

    def test_on_experiment_changed_similar_Q(self, analysis):
        # WHEN
        # Create a new experiment.
        Q = sc.array(dims=['Q'], values=[1, 2, 3], unit='1/Angstrom')
        energy = sc.array(dims=['energy'], values=[20.0, 30.0, 40.0], unit='meV')
        data = sc.array(
            dims=['Q', 'energy'],
            values=[[2.0, 3.0, 4.0], [5.0, 6.0, 7.0], [8.0, 9.0, 10.0]],
            variances=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]],
        )

        data_array = sc.DataArray(data=data, coords={'Q': Q, 'energy': energy})

        new_experiment = Experiment(data=data_array)

        # THEN (this calls _on_experiment_changed internally)
        analysis.experiment = new_experiment

        # EXPECT
        assert np.array_equal(analysis.Q.values, [1, 2, 3])
        assert len(analysis.analysis_list) == 3
        for analysis1d in analysis.analysis_list:
            assert analysis1d.experiment is new_experiment

    def test_on_experiment_changed_different_Q_raises(self, analysis):
        # WHEN
        # Create a new experiment with different Q values.
        Q = sc.array(dims=['Q'], values=[4, 5, 6], unit='1/Angstrom')
        energy = sc.array(dims=['energy'], values=[20.0, 30.0, 40.0], unit='meV')
        data = sc.array(
            dims=['Q', 'energy'],
            values=[[2.0, 3.0, 4.0], [5.0, 6.0, 7.0], [8.0, 9.0, 10.0]],
            variances=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]],
        )

        data_array = sc.DataArray(data=data, coords={'Q': Q, 'energy': energy})

        new_experiment = Experiment(data=data_array)

        # THEN / EXPECT
        with pytest.raises(
            ValueError,
            match='New Q values are not similar to the old ones',
        ):
            analysis.experiment = new_experiment

    @pytest.mark.parametrize(
        'Q_difference, Q_tolerance',
        [(5e-5, None), (0.005, 0.01)],
        ids=['default_tolerance', 'larger_tolerance'],
    )
    def test_resolution_model_with_slightly_different_Q_is_accepted(
        self, analysis, Q_difference, Q_tolerance
    ):
        "A resolution fitted to one data set is used with another at nearly the same Q"
        # WHEN a new InstrumentModel with a resolution model that already has Q values
        resolution_model = sm.ResolutionModel(
            components=Gaussian(name='Resolution'), Q=analysis.Q.values + Q_difference
        )
        instrument_model = InstrumentModel(resolution_model=resolution_model)
        if Q_tolerance is not None:
            instrument_model.Q_tolerance = Q_tolerance
        resolution_parameters = resolution_model.get_all_variables()

        # THEN
        analysis.instrument_model = instrument_model

        # EXPECT the per-Q resolution parameters are kept, and the model can be evaluated
        assert resolution_model.get_all_variables() == resolution_parameters
        assert len(analysis.calculate()) == 3

    def test_on_sample_model_changed(self, analysis):
        # WHEN
        # Create a new sample model.
        new_sample_model = SampleModel()

        # THEN (this call _on_sample_model_changed internally)
        analysis.sample_model = new_sample_model

        # EXPECT
        assert analysis.sample_model is new_sample_model
        for analysis1d in analysis.analysis_list:
            assert analysis1d.sample_model is new_sample_model

    def test_on_instrument_model_changed(self, analysis):
        # WHEN
        # Create a new instrument model.
        new_instrument_model = InstrumentModel()

        # THEN (this call _on_instrument_model_changed internally)
        analysis.instrument_model = new_instrument_model

        # EXPECT
        assert analysis.instrument_model is new_instrument_model
        for analysis1d in analysis.analysis_list:
            assert analysis1d.instrument_model is new_instrument_model

    def test_on_convolution_settings_changed(self, analysis):
        # WHEN
        new_convolution_settings = ConvolutionSettings(upsample_factor=7, extension_factor=0.3)

        # THEN (this calls _on_convolution_settings_changed internally)
        analysis.convolution_settings = new_convolution_settings

        # EXPECT: the parent holds the new settings object
        assert analysis.convolution_settings is new_convolution_settings
        # Each Analysis1d gets its own copy of the settings (so plan_is_valid is
        # tracked independently per Q), but all values are propagated from the parent.
        for analysis1d in analysis.analysis_list:
            assert analysis1d.convolution_settings.upsample_factor == 7
            assert analysis1d.convolution_settings.extension_factor == pytest.approx(0.3)

    def test_on_detailed_balance_settings_changed(self, analysis):
        # WHEN the analysis list has been built with the old settings
        _ = analysis.analysis_list
        assert analysis._analysis_list_is_dirty is False
        new_settings = DetailedBalanceSettings(
            use_detailed_balance=False, normalize_detailed_balance=False
        )

        # THEN (this calls _on_detailed_balance_settings_changed internally)
        analysis.detailed_balance_settings = new_settings

        # EXPECT the parent holds the new settings object and the per-Q analyses are rebuilt
        # around it, so the change actually reaches every Q index
        assert analysis.detailed_balance_settings is new_settings
        assert analysis._analysis_list_is_dirty is True
        for analysis1d in analysis.analysis_list:
            assert analysis1d.detailed_balance_settings is new_settings

    def test_detailed_balance_settings_change_invalidates_the_fitter(self, analysis):
        # WHEN
        original = analysis.fitter

        # THEN
        analysis.detailed_balance_settings = DetailedBalanceSettings(use_detailed_balance=False)

        # EXPECT
        assert analysis.fitter is not original

    def test_rebin_invalidates_the_fitter_and_the_sampler(self, analysis):
        # WHEN the fitter and sampler exist from before the rebin
        original_fitter = analysis.fitter
        sampler = analysis.bayesian

        # THEN - energy rebin leaves Q unchanged, so no confirm required
        with (
            patch.object(analysis.experiment, 'rebin'),
            patch.object(sampler, 'invalidate') as mock_invalidate,
        ):
            analysis.rebin({'energy': 2})

        # EXPECT neither keeps referencing the pre-rebin Analysis1d objects and data
        assert analysis.fitter is not original_fitter
        mock_invalidate.assert_called_once()

    def test_simultaneous_fit_uses_the_configured_fitter(self, analysis):
        # WHEN the cached fitter has been configured (e.g. its minimizer switched)
        fake_fitter = MagicMock()
        fake_fitter.fit.return_value = 'simultaneous_result'
        analysis._fitter = fake_fitter
        analysis._fitter_is_dirty = False
        analysis._fitter_Q_indices = (0, 1, 2)

        # THEN
        result = analysis.fit(fit_method='simultaneous')

        # EXPECT the configured fitter object performed the fit, not a throwaway MultiFitter
        fake_fitter.fit.assert_called_once()
        assert result == 'simultaneous_result'

    def test_uses_a_multifitter(self, multi_q_analysis):
        # EXPECT
        assert isinstance(multi_q_analysis.fitter, MultiFitter)
        assert len(multi_q_analysis.fitter.fit_object) == len(Q_VALUES)

    def test_get_all_variables(self, analysis):
        # WHEN
        extra_par = Parameter(value=1.0)
        analysis._extra_parameters = [extra_par]

        # THEN
        variables = analysis.get_all_variables()

        # EXPECT variables across every Q index plus the extra parameters
        expected = analysis.sample_model.get_all_variables()
        expected.extend(analysis.instrument_model.get_all_variables())
        expected.append(extra_par)
        assert Counter(variables) == Counter(expected)

    def test_get_all_variables_on_an_empty_analysis(self):
        # WHEN
        analysis = Analysis(display_name='Empty')

        # THEN EXPECT no failure and no variables
        assert analysis.get_all_variables() == []
        assert analysis.get_parameters_near_bounds() == []

    def test_get_parameters_near_bounds_builds_no_fitter_or_sampler(self, analysis):
        # WHEN neither the fitter nor the sampler exists yet
        assert analysis._fitter is None
        assert analysis._bayesian is None

        # THEN
        analysis.get_parameters_near_bounds()

        # EXPECT listing parameters did not build them as side effects
        assert analysis._fitter is None
        assert analysis._bayesian is None

    def test_rebin_gives_a_diffusion_model_the_new_Q_grid_only(self):
        # WHEN an analysis with a Q-varying DeltaLorentz, and a rebin along Q
        Q = sc.array(dims=['Q'], values=np.linspace(0.5, 2.0, 7), unit='1/angstrom')
        energy = sc.array(dims=['energy'], values=np.linspace(-2.0, 2.0, 21), unit='meV')
        values = np.ones((7, 21))
        data = sc.DataArray(
            data=sc.array(dims=['Q', 'energy'], values=values, variances=values * 0.1),
            coords={'Q': Q, 'energy': energy},
        )
        diffusion_model = DeltaLorentz(name='DL', allow_Q_variation={'A_0': True})
        analysis = Analysis(
            experiment=Experiment(data=data),
            sample_model=SampleModel(diffusion_models=diffusion_model),
        )
        assert len(diffusion_model.Q) == 7

        # THEN rebinning and using the analysis again, which applies the new Q to the models
        analysis.rebin({'Q': 3}, confirm=True)
        _ = analysis.analysis_list

        # EXPECT the diffusion model's grid is the new Q grid only, with one A_0 per new Q
        np.testing.assert_allclose(diffusion_model.Q.values, analysis.Q.values)
        assert len(diffusion_model.get_independent_variables()) == 2 * 3

    #############
    # The bayesian sampler (the Analysis side of the contract)
    #############

    def test_bayesian_returns_the_cached_sampler(self, analysis):
        # THEN
        sampler = analysis.bayesian

        # EXPECT the same object on second access
        assert sampler is analysis.bayesian

    def test_bayesian_is_invalidated_when_the_experiment_changes(self, analysis):
        # WHEN
        sampler = analysis.bayesian
        new_experiment = Experiment(data=analysis.experiment.data.copy(deep=True))

        # THEN
        with patch.object(sampler, 'invalidate') as mock_invalidate:
            analysis.experiment = new_experiment

        # EXPECT
        mock_invalidate.assert_called_once()

    def test_bayesian_is_invalidated_when_the_experiment_is_masked(self, analysis):
        # WHEN the data is masked on the experiment itself, after the sampler was built
        sampler = analysis.bayesian
        analysis._prepare_for_sampling()
        analysis.experiment.mask('bad_Q', sc.array(dims=['Q'], values=[False, True, False]))

        # THEN
        with patch.object(sampler, 'invalidate') as mock_invalidate:
            analysis._prepare_for_sampling()

        # EXPECT
        mock_invalidate.assert_called_once()

    def test_fit_independently_skips_a_fully_masked_Q(self, analysis):
        # WHEN
        analysis.experiment.mask('bad_Q', sc.array(dims=['Q'], values=[False, True, False]))
        for analysis1d in analysis.analysis_list:
            analysis1d.fit = MagicMock(return_value=f'result_Q{analysis1d.Q_index}')

        # THEN
        with pytest.warns(UserWarning, match=r'Q_index \[1\] has no data to fit'):
            results = analysis.fit()

        # EXPECT
        assert results == ['result_Q0', None, 'result_Q2']
        analysis.analysis_list[1].fit.assert_not_called()

    def test_fit_simultaneously_skips_a_fully_masked_Q(self, analysis):
        # WHEN
        analysis.experiment.mask('bad_Q', sc.array(dims=['Q'], values=[False, True, False]))
        fake_fitter = MagicMock()
        fake_fitter.fit.return_value = ['result_Q0', 'result_Q2']

        # THEN
        with (
            patch('easydynamics.analysis.analysis.MultiFitter', return_value=fake_fitter) as mock,
            pytest.warns(UserWarning, match=r'Q_index \[1\] has no data to fit'),
        ):
            results = analysis.fit(fit_method='simultaneous')

        # EXPECT the fitter covers only the Q with data, and the results line up with Q again
        assert mock.call_args.kwargs['fit_objects'] == [
            analysis.analysis_list[0],
            analysis.analysis_list[2],
        ]
        assert len(fake_fitter.fit.call_args.kwargs['x']) == 2
        assert results == ['result_Q0', None, 'result_Q2']

    @pytest.mark.parametrize('fit_method', ['independent', 'simultaneous'])
    def test_fit_with_every_Q_masked_raises(self, analysis, fit_method):
        # WHEN
        analysis.experiment.mask('everything', sc.array(dims=['Q'], values=[True] * 3))

        # THEN EXPECT
        with pytest.raises(ValueError, match='No Q index has data to fit'):
            analysis.fit(fit_method=fit_method)

    def test_sampling_data_with_every_Q_masked_raises(self, analysis):
        # WHEN
        analysis.experiment.mask('everything', sc.array(dims=['Q'], values=[True] * 3))

        # THEN EXPECT the reason, rather than a complaint that every parameter is fixed
        with pytest.raises(ValueError, match='No Q index has data to sample'):
            analysis._sampling_data()

    def test_skip_warning_points_at_the_callers_line(self, analysis):
        # WHEN
        analysis.experiment.mask('bad_Q', sc.array(dims=['Q'], values=[False, True, False]))
        for analysis1d in analysis.analysis_list:
            analysis1d.fit = MagicMock()

        # THEN
        with pytest.warns(UserWarning, match='has no data to fit') as record:
            analysis.fit()

        # EXPECT
        assert record[0].filename == __file__

    def test_fitter_keeps_its_settings_when_the_Q_with_data_change(self, analysis):
        # WHEN
        analysis.fitter.switch_minimizer(Minimizers.Bumps)
        analysis.fitter.tolerance = 1e-3
        analysis.fitter.max_evaluations = 123

        # THEN
        analysis.experiment.mask('bad_Q', sc.array(dims=['Q'], values=[False, True, False]))
        fitter = analysis.fitter

        # EXPECT
        assert len(fitter.fit_object) == 2
        assert fitter.minimizer.enum == Minimizers.Bumps
        assert fitter.tolerance == pytest.approx(1e-3)
        assert fitter.max_evaluations == 123

    def test_fitter_is_rebuilt_only_when_the_Q_with_data_change(self, analysis):
        # WHEN
        fitter = analysis.fitter
        energy = analysis.experiment.data.coords['energy']

        # THEN a mask that leaves every Q with data keeps the fitter, and its settings
        analysis.experiment.mask('high', energy > sc.scalar(25.0, unit='meV'))
        kept = analysis.fitter
        analysis.experiment.mask('bad_Q', sc.array(dims=['Q'], values=[False, True, False]))
        rebuilt = analysis.fitter

        # EXPECT
        assert kept is fitter
        assert rebuilt is not fitter
        assert len(rebuilt.fit_object) == 2

    def test_sampling_data_skips_a_fully_masked_Q(self, analysis):
        # WHEN
        analysis.experiment.mask('bad_Q', sc.array(dims=['Q'], values=[False, True, False]))

        # THEN
        with pytest.warns(UserWarning, match=r'Q_index \[1\] has no data to sample'):
            xs, ys, ws = analysis._sampling_data()

        # EXPECT
        assert len(xs) == len(ys) == len(ws) == 2

    def test_chain_parameters_leave_out_a_fully_masked_Q(self, analysis):
        # WHEN
        per_Q = len(analysis.analysis_list[0].get_free_parameters())
        analysis.experiment.mask('bad_Q', sc.array(dims=['Q'], values=[False, True, False]))

        # THEN
        chain_parameters = analysis._chain_parameters()

        # EXPECT the chain matches the MultiFitter the Sampler is built from
        assert len(chain_parameters) == 2 * per_Q
        masked_names = {p.unique_name for p in analysis.analysis_list[1].get_free_parameters()}
        assert not masked_names & {p.unique_name for p in chain_parameters}

    def test_parameters_to_dataset_is_nan_for_a_fully_masked_Q(self, analysis):
        # WHEN
        analysis.experiment.mask('bad_Q', sc.array(dims=['Q'], values=[False, True, False]))

        # THEN
        dataset = analysis.parameters_to_dataset()

        # EXPECT a Q that was never fitted shows none of its own values, but keeps the scale,
        # which is one parameter for every Q and was fitted at the others
        for name in dataset:
            values = dataset[name].values
            assert np.isfinite(values[[0, 2]]).all()
            assert np.isfinite(values[1]) == (name == 'instrument_scale')

    def test_bayesian_is_invalidated_when_the_sample_model_changes(self, analysis):
        # WHEN
        sampler = analysis.bayesian

        # THEN
        with patch.object(sampler, 'invalidate') as mock_invalidate:
            analysis.sample_model = SampleModel(components=Gaussian())

        # EXPECT
        mock_invalidate.assert_called_once()

    def test_fit_single_Q_valid(self, analysis):
        # WHEN
        analysis.analysis_list[1].fit = MagicMock(return_value='fit_result_Q1')

        # THEN
        result = analysis._fit_single_Q(Q_index=1)

        # EXPECT
        analysis.analysis_list[1].fit.assert_called_once()
        assert result == 'fit_result_Q1'

    def test_fit_single_Q_invalid_Q_index(self, analysis):
        # WHEN / THEN / EXPECT
        with pytest.raises(
            IndexError,
            match='Q_index 3 is out of bounds',
        ):
            analysis.fit(Q_index=3)

    def test_fit_all_Q_independently_with_a_free_scale_raises(self, analysis):
        # WHEN the scale, which is one parameter for all Q, is free
        analysis.scale.fixed = False

        # THEN EXPECT
        with pytest.raises(ValueError, match='cannot be fitted independently at each Q'):
            analysis.fit(fit_method='independent')

    def test_fit_all_Q_independently(self, analysis):
        # WHEN
        for i in range(3):
            analysis.analysis_list[i].fit = MagicMock(return_value=f'fit_result_Q{i}')

        # THEN
        result = analysis._fit_all_Q_independently()

        # EXPECT
        for i in range(3):
            analysis.analysis_list[i].fit.assert_called_once()
            assert result[i] == f'fit_result_Q{i}'

    def test_fit_all_Q_simultaneously(self, analysis):
        # WHEN
        # Mock the MultiFitter and its fit method

        fake_fit_result = object()

        fake_fitter_instance = MagicMock()
        fake_fitter_instance.fit.return_value = fake_fit_result

        # Also mock the get_fit_functions method to return a list of fit
        # functions for each Q index
        analysis.get_fit_functions = MagicMock(
            return_value=['fit_function_Q0', 'fit_function_Q1', 'fit_function_Q2']
        )
        with patch(
            'easydynamics.analysis.analysis.MultiFitter',
            return_value=fake_fitter_instance,
        ) as mock_fitter:
            result = analysis._fit_all_Q_simultaneously()

        # EXPECT
        # Check that the correct objects are passed to the MultiFitter
        expected_fit_objects = analysis.analysis_list
        expected_fit_functions = analysis.get_fit_functions()
        mock_fitter.assert_called_once()
        _, kwargs = mock_fitter.call_args
        assert kwargs['fit_objects'] == expected_fit_objects
        assert kwargs['fit_functions'] == expected_fit_functions

        # And check that the correct x, y, and weights arrays are passed
        # to the fit method of the MultiFitter
        expected_xs = []
        expected_ys = []
        expected_ws = []
        for analysis1d in analysis.analysis_list:
            data = analysis1d.experiment.data['Q', analysis1d.Q_index]

            expected_xs.append(data.coords['energy'].values)
            expected_ys.append(data.values)
            expected_ws.append(1.0 / np.sqrt(data.variances))
        fake_fitter_instance.fit.assert_called_once()

        _, kwargs = fake_fitter_instance.fit.call_args
        np.testing.assert_array_equal(kwargs['x'], expected_xs)
        np.testing.assert_array_equal(kwargs['y'], expected_ys)
        np.testing.assert_array_equal(kwargs['weights'], expected_ws)

        # And that the result from the fit method is returned
        assert result == fake_fit_result

    def test_fit_all_Q_simultaneously_with_nan_data(self):
        # Regression test: scipp treats numpy booleans as integer indices, which gave 3 energies
        # with wrong values instead of the 2 finite points.

        # WHEN: data with a NaN at index 1; finite energies are -1.0 and 1.0
        Q = sc.array(dims=['Q'], values=[1.0], unit='1/Angstrom')
        energy = sc.array(dims=['energy'], values=[-1.0, 0.0, 1.0], unit='meV')
        values = np.array([[1.0, np.nan, 2.0]])
        variances = np.array([[0.1, 0.1, 0.1]])
        data = sc.array(dims=['Q', 'energy'], values=values, variances=variances)
        data_array = sc.DataArray(data=data, coords={'Q': Q, 'energy': energy})
        experiment = Experiment(data=data_array)

        # Set up a sample model and analysis
        sample_model = SampleModel(components=Gaussian(name='G'))
        analysis = Analysis(experiment=experiment, sample_model=sample_model)

        analysis.get_fit_functions = MagicMock(return_value=['fit_fn'])

        fake_fitter_instance = MagicMock()
        fake_fitter_instance.fit.return_value = object()

        # THEN
        with patch(
            'easydynamics.analysis.analysis.MultiFitter',
            return_value=fake_fitter_instance,
        ):
            analysis._fit_all_Q_simultaneously()

        # EXPECT only the 2 finite energy points are fitted, and the convolver uses the same ones
        fitted_energy = fake_fitter_instance.fit.call_args.kwargs['x'][0]
        np.testing.assert_array_equal(fitted_energy, [-1.0, 1.0])
        np.testing.assert_array_equal(analysis.analysis_list[0]._masked_energy.values, [-1.0, 1.0])

    def test_get_fit_functions(self, analysis):
        # WHEN

        # THEN
        fit_functions = analysis.get_fit_functions()

        # EXPECT
        assert isinstance(fit_functions, list)
        assert len(fit_functions) == len(analysis.analysis_list)
        for fit_function in fit_functions:
            assert callable(fit_function)

    def test_create_model_array(self, analysis):
        # WHEN
        analysis.calculate = MagicMock(
            return_value=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
        )

        # THEN
        model_array = analysis._create_model_array()

        # EXPECT
        analysis.calculate.assert_called_once()
        assert isinstance(model_array, sc.DataArray)
        assert 'Q' in model_array.dims
        assert 'energy' in model_array.dims
        assert sc.identical(model_array.coords['Q'], analysis.Q)
        assert sc.identical(
            model_array.coords['energy'], analysis.experiment.data.coords['energy']
        )
        np.testing.assert_array_equal(
            model_array.values,
            np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]),
        )

    def test_create_model_array_and_residuals_with_counts_data(self):
        "Regression: model arrays must carry the sample model y_unit so counts data works"
        # WHEN
        Q = sc.array(dims=['Q'], values=[1.0, 2.0], unit='1/Angstrom')
        energy = sc.linspace('energy', -5.0, 5.0, num=20, unit='meV')
        values = np.ones((2, 20))
        data_array = sc.DataArray(
            data=sc.array(dims=['Q', 'energy'], values=values, variances=values, unit='counts'),
            coords={'Q': Q, 'energy': energy},
        )
        analysis = Analysis(
            experiment=Experiment(data=data_array),
            sample_model=SampleModel(y_unit='counts', components=Gaussian(y_unit='counts')),
            instrument_model=InstrumentModel(),
        )

        # THEN
        model_array = analysis._create_model_array()
        residuals = analysis._create_residuals_array()

        # EXPECT
        assert model_array.unit == sc.Unit('counts')
        assert residuals.unit == sc.Unit('counts')

    def test_create_residuals_array(self, analysis):
        # WHEN
        # Mock the _create_model_array method to return a specific model array
        model = analysis.experiment.binned_data.copy(deep=True)
        model.values *= 0.5

        with patch.object(
            analysis,
            '_create_model_array',
            return_value=model,
        ):
            # THEN
            residuals = analysis._create_residuals_array()

        # EXPECT
        expected = analysis.experiment.binned_data - model
        assert sc.identical(residuals, expected)

    def test_create_components_dataset_raises(self, analysis):
        # WHEN / THEN / EXPECT
        with pytest.raises(
            TypeError,
            match='add_background must be True or False',
        ):
            analysis._create_components_dataset(add_background='123')

    def test_create_components_dataset(self, analysis):
        # WHEN
        # Add another component so that there are two components
        analysis.sample_model.append_component(Gaussian(name='Gaussian2', area=0.5))

        # THEN
        components_dataset = analysis._create_components_dataset(add_background=True)

        # THEN EXPECT
        assert isinstance(components_dataset, sc.Dataset)
        component_names = [comp.name for comp in analysis.sample_model.components]
        for component_name in component_names:
            assert component_name in components_dataset
            assert 'Q' in components_dataset[component_name].dims
            assert 'energy' in components_dataset[component_name].dims
        assert components_dataset.sizes['Q'] == analysis.Q.sizes['Q']

    def test_create_components_dataset_single_Q(self, analysis_single_Q):
        # WHEN

        # Add another component so that there are two components
        analysis_single_Q.sample_model.append_component(Gaussian(name='Gaussian2', area=0.5))

        # THEN
        components_dataset = analysis_single_Q._create_components_dataset(add_background=True)

        # THEN EXPECT
        assert isinstance(components_dataset, sc.Dataset)
        component_names = [comp.name for comp in analysis_single_Q.sample_model.components]
        for component_name in component_names:
            assert component_name in components_dataset
            assert 'Q' in components_dataset[component_name].dims
            assert 'energy' in components_dataset[component_name].dims

        assert components_dataset.coords['Q'].dims == ('Q',)
        assert components_dataset.sizes['Q'] == 1
        assert components_dataset.coords['Q'].ndim == 1

    def test_ensure_analysis_list_current_stays_dirty_when_Q_is_none(self):
        # When Q is None, _ensure_analysis_list_current should NOT clear the dirty flag —
        # it must stay dirty so the list is rebuilt as soon as Q becomes available.

        # WHEN
        analysis = Analysis(display_name='NoQ')
        assert analysis._analysis_list_is_dirty is True
        assert analysis.Q is None

        # THEN
        result = analysis.analysis_list

        # EXPECT - dirty flag preserved, list stays empty
        assert analysis._analysis_list_is_dirty is True
        assert result == []

    def test_zero_variance_blocks_only_the_fit_of_its_own_Q(self, analysis):
        # WHEN one point at the first Q has zero variance, so it cannot be weighted
        data = analysis.experiment.data.copy()
        data.variances[0, 1] = 0.0
        analysis.experiment = Experiment(data=data)

        # THEN
        model = analysis.calculate()
        result = analysis.fit(Q_index=1)

        # EXPECT evaluating the model needs no weights
        assert len(model) == 3
        assert result is not None
        with pytest.raises(ValueError, match='variances are zero'):
            analysis.fit(Q_index=0)

    def test_rebin_marks_analysis_list_dirty(self, analysis):
        # WHEN - force build of analysis_list so it is no longer dirty
        _ = analysis.analysis_list
        assert analysis._analysis_list_is_dirty is False

        # THEN - energy rebin leaves Q unchanged, so no confirm required
        with patch.object(analysis.experiment, 'rebin'):
            analysis.rebin({'energy': 2})

        # EXPECT
        assert analysis._analysis_list_is_dirty is True

    def test_rebin_rebuilds_analysis_list(self, analysis):
        # WHEN - 3 Q values → 3 Analysis1d objects; rebin to 1 Q value (confirm required)
        assert len(analysis.analysis_list) == 3
        analysis.rebin({'Q': 1}, confirm=True)

        # THEN
        result = analysis.analysis_list

        # EXPECT - list rebuilt with 1 Analysis1d for the single remaining Q
        assert len(result) == 1
        assert result[0].Q_index == 0

    def test_rebin_raises_without_confirm_when_Q_count_changes(self, analysis):
        # WHEN - rebin Q from 3 to 1 (count changes) without confirm
        # THEN / EXPECT
        with pytest.raises(ValueError, match='confirm=True'):
            analysis.rebin({'Q': 1})

    def test_rebin_raises_without_confirm_when_Q_values_change_same_count(self, analysis):
        # WHEN - simulate a rebin that keeps count but shifts Q values
        # (e.g. Q=[1,2,3] → Q=[2,3,4] via non-uniform binning)
        old_Q = analysis.Q
        new_Q = sc.array(dims=['Q'], values=[2.0, 3.0, 4.0], unit='1/Angstrom')

        def fake_rebin(_dims: dict) -> None:
            analysis.experiment._binned_data = analysis.experiment._binned_data.assign_coords(
                Q=new_Q
            )

        # THEN / EXPECT - raises without confirm and rolls back
        with (
            patch.object(analysis.experiment, 'rebin', side_effect=fake_rebin),
            pytest.raises(ValueError, match='confirm=True'),
        ):
            analysis.rebin({'Q': 3})

        # EXPECT - experiment Q was rolled back to original
        assert sc.allclose(analysis.Q, old_Q)

    def test_rebin_rolls_back_experiment_on_failed_confirm(self, analysis):
        # WHEN - rebin Q without confirm (would change count)
        old_Q = analysis.Q

        with pytest.raises(ValueError, match='confirm=True'):
            analysis.rebin({'Q': 1})

        # EXPECT - experiment Q was rolled back; analysis is unchanged
        assert sc.allclose(analysis.Q, old_Q)
        assert len(analysis.analysis_list) == 3

    def test_rebin_rolls_back_the_remembered_rebin_on_failed_confirm(self, analysis):
        # WHEN
        analysis.rebin({'energy': 3})

        with pytest.raises(ValueError, match='confirm=True'):
            analysis.rebin({'Q': 1})

        # THEN a mask redoes the last rebin
        analysis.experiment.mask('bad_Q', sc.array(dims=['Q'], values=[True, False, False]))

        # EXPECT it is the kept rebin that is redone, not the refused one
        assert analysis.experiment.binned_data.sizes['Q'] == 3

    def test_rebin_without_Q_change_does_not_require_confirm(self, analysis):
        # WHEN - energy rebin leaves Q unchanged, so no confirm required
        # THEN / EXPECT - no error raised
        with patch.object(analysis.experiment, 'rebin'):
            analysis.rebin({'energy': 2})

    def test_rebin_clears_Q_from_models_when_Q_count_changes(self, analysis):
        # WHEN
        assert analysis.sample_model.Q is not None
        assert analysis.instrument_model.Q is not None

        # THEN
        analysis.rebin({'Q': 1}, confirm=True)

        # EXPECT - Q has been propagated back to models with the new single-Q dimension
        # (cleared then repopulated when analysis_list is rebuilt)
        # At this point (before accessing analysis_list), models have Q=None
        assert analysis.sample_model.Q is None
        assert analysis.instrument_model.Q is None

        # After rebuild, models get the new Q
        _ = analysis.analysis_list
        assert len(analysis.sample_model.Q) == 1
        assert len(analysis.instrument_model.Q) == 1

    def test_direct_experiment_rebin_does_not_update_analysis_list(self, analysis):
        # This test documents a known limitation: calling experiment.rebin() directly bypasses
        # Analysis and leaves the analysis list stale. Always use Analysis.rebin() instead.

        # WHEN - force build so the list is clean
        _ = analysis.analysis_list
        assert analysis._analysis_list_is_dirty is False

        # THEN - rebinning via experiment directly (bypasses Analysis)
        analysis.experiment.rebin({'Q': 1})

        # EXPECT - analysis_list is NOT marked dirty (callers must use Analysis.rebin())
        assert analysis._analysis_list_is_dirty is False

    def test_repr(self, analysis):
        repr_str = repr(analysis)
        assert 'Analysis' in repr_str
        assert 'display_name=' in repr_str
        assert 'n_analyses=' in repr_str

    def test_repr_reports_a_current_analysis_count(self, analysis):
        # WHEN the analysis list has not been built yet
        assert analysis._analysis_list == []

        # THEN EXPECT repr ensures the list is current instead of reporting a stale count
        assert 'n_analyses=3' in repr(analysis)

    #############
    # Chain parameters and labels
    #############

    def test_union_covers_every_q_index(self, multi_q_analysis):
        # THEN
        parameters = multi_q_analysis._chain_parameters()

        # EXPECT one copy of each per-Q parameter, with no duplicates
        assert len(parameters) == sum(
            len(a.get_free_parameters()) for a in multi_q_analysis.analysis_list
        )
        assert len({p.unique_name for p in parameters}) == len(parameters)

    def test_labels_are_qualified_by_q_index(self, multi_q_analysis):
        # THEN
        labels = [
            multi_q_analysis._parameter_labels().label(p)
            for p in multi_q_analysis._chain_parameters()
        ]

        # EXPECT every per-Q copy is distinguishable, which the bare name would not be
        assert len(set(labels)) == len(labels)
        assert 'Gaussian width (Q_index=0)' in labels
        assert 'Gaussian width (Q_index=2)' in labels

    def test_bare_names_would_collide(self, multi_q_analysis):
        # THEN
        names = [p.name for p in multi_q_analysis._chain_parameters()]

        # EXPECT the collision the Q-qualified label exists to solve
        assert len(set(names)) < len(names)

    #############
    # Parameter label edge cases
    #############

    def test_single_q_analysis_keeps_plain_names(self):
        # WHEN there is only one Q index, nothing needs disambiguating
        energy_values = np.linspace(-5.0, 5.0, 15)
        intensity = 2.0 * np.exp(-0.5 * (energy_values / 1.2) ** 2)
        experiment = edyn.Experiment(
            data=sc.DataArray(
                data=sc.array(
                    dims=['Q', 'energy'],
                    values=intensity[None, :],
                    variances=np.full_like(intensity, 0.01)[None, :],
                ),
                coords={
                    'Q': sc.array(dims=['Q'], values=[1.0], unit='1/Angstrom'),
                    'energy': sc.array(dims=['energy'], values=energy_values, unit='meV'),
                },
            )
        )
        analysis = edyn.Analysis(
            display_name='SingleQ',
            experiment=experiment,
            sample_model=sm.SampleModel(components=sm.Gaussian(area=2.0, width=1.0)),
            instrument_model=sm.InstrumentModel(),
        )

        # THEN
        labels = [analysis._parameter_labels().label(p) for p in analysis._chain_parameters()]

        # EXPECT the short form, not 'Gaussian width (Q_index=0)'
        assert 'Gaussian width' in labels
        assert not any('Q_index=' in label for label in labels)

    def test_parameter_from_outside_the_analysis_keeps_its_name(self, multi_q_analysis):
        # WHEN a parameter belongs to no Q index of this analysis
        stranger = Parameter(value=1.0, name='Gaussian width')

        # EXPECT it is returned unqualified rather than mislabelled
        assert multi_q_analysis._parameter_labels().label(stranger) == 'Gaussian width'

    def test_a_parameter_shared_across_q_is_not_tied_to_one_index(self):
        # WHEN a diffusion model contributes global parameters, the same objects appear at every Q
        energy_values = np.linspace(-5.0, 5.0, 15)
        rows = [2.0 * np.exp(-0.5 * (energy_values / 1.2) ** 2) for _ in Q_VALUES]
        observed = np.vstack(rows)
        experiment = edyn.Experiment(
            data=sc.DataArray(
                data=sc.array(
                    dims=['Q', 'energy'],
                    values=observed,
                    variances=np.full_like(observed, 0.01),
                ),
                coords={
                    'Q': sc.array(dims=['Q'], values=Q_VALUES, unit='1/Angstrom'),
                    'energy': sc.array(dims=['energy'], values=energy_values, unit='meV'),
                },
            )
        )
        analysis = edyn.Analysis(
            display_name='Shared',
            experiment=experiment,
            sample_model=sm.SampleModel(
                components=sm.ComponentCollection(components=[sm.DeltaFunction(area=0.2)]),
                diffusion_models=sm.BrownianTranslationalDiffusion(
                    name='Brownian', diffusion_coefficient=2.4e-9, scale=0.5
                ),
            ),
            instrument_model=sm.InstrumentModel(),
        )

        # THEN
        owners = analysis._parameter_owner_index()
        shared = [p for p in analysis._chain_parameters() if p.unique_name not in owners]

        # EXPECT the shared parameters are left out of the owner map, since no single Q owns them,
        # and so keep their plain names rather than being labelled with an arbitrary Q
        assert shared, 'expected the diffusion model to contribute parameters shared across Q'
        for parameter in shared:
            assert analysis._parameter_labels().label(parameter) == parameter.name

    #############
    # Copying
    #############

    def test_copy(self, analysis):
        # WHEN THEN
        analysis_copy = copy(analysis)

        # EXPECT an independent analysis with models of its own, which calculates the same
        assert analysis_copy.sample_model is not analysis.sample_model
        assert analysis_copy.instrument_model is not analysis.instrument_model
        for copied, original in zip(analysis_copy.calculate(), analysis.calculate(), strict=True):
            np.testing.assert_allclose(copied, original)
