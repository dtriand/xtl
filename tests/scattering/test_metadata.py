from datetime import datetime

import numpy as np
import pytest

from xtl_core.options.exceptions import OptionsValidationError
from xtl.datasets.scattering import AngleQInverseNanometerDtype, IntensityArbitraryDtype
from xtl.scattering.metadata import AtsasDatScatteringProfileMetadata, ScatteringProfileMetadata
from xtl.scattering.profiles import ScatteringProfile


class TestAtsasDatScatteringProfileMetadata:
    class TestFromText:
        def test_fields_by_alias(self):
            metadata = AtsasDatScatteringProfileMetadata.from_text(
                'Energy [eV]: 10000.4\n'
                'Concentration [mg/ml]: 1.82\n'
                'Code: BSA_HEPES\n'
                'Timestamp (end): 2025-04-08 10:41:23.127\n'
            )
            assert metadata.energy == 10000.4
            assert metadata.concentration == 1.82
            assert metadata.sample_code == 'BSA_HEPES'
            assert metadata.time_end == datetime(2025, 4, 8, 10, 41, 23, 127000)
            assert metadata.extra == []

        def test_values_are_stripped(self):
            metadata = AtsasDatScatteringProfileMetadata.from_text('PETRA Current:  1.00338E+02  \n')
            assert metadata.petra_current == pytest.approx(100.338)

        def test_value_with_colons(self):
            metadata = AtsasDatScatteringProfileMetadata.from_text('working-directory: C:\\data\\saxs\n')
            assert metadata.working_directory == 'C:\\data\\saxs'

        def test_empty_value_leaves_field_unset(self):
            metadata = AtsasDatScatteringProfileMetadata.from_text('Sample description: \nConcentration [mg/ml]:\n')
            assert metadata.description is None
            assert metadata.concentration is None
            assert metadata.extra == []

        def test_lines_without_colon_are_ignored(self):
            metadata = AtsasDatScatteringProfileMetadata.from_text('no key here\n\nCode: BSA\n')
            assert metadata.sample_code == 'BSA'
            assert metadata.extra == []

        def test_unknown_keys_go_to_extra_in_order(self):
            metadata = AtsasDatScatteringProfileMetadata.from_text(
                'SC Target Temperature: 20.0\nCode: BSA\ndatop-operation: a.dat SUB b.dat\ndatabsolute-first: 100\n'
            )
            assert metadata.extra == [
                ('SC Target Temperature', '20.0'),
                ('datop-operation', 'a.dat SUB b.dat'),
                ('databsolute-first', '100'),
            ]

        def test_repeated_key_goes_to_extra(self):
            metadata = AtsasDatScatteringProfileMetadata.from_text('Code: BSA\nCode: lysozyme\n')
            assert metadata.sample_code == 'BSA'
            assert metadata.extra == [('Code', 'lysozyme')]

        @pytest.mark.parametrize(
            'value',
            ['c= 1.8200 mg/ml  Code: BSA_HEPES', 'c= .0000 mg/ml  Code: water', 'c=1.0 MG/ML Code: x'],
            ids=['sample', 'buffer', 'compact'],
        )
        def test_sample_line_from_concentration_and_code_is_skipped(self, value):
            metadata = AtsasDatScatteringProfileMetadata.from_text(f'Sample: {value}\n')
            assert metadata.extra == []

        def test_other_sample_line_goes_to_extra(self):
            metadata = AtsasDatScatteringProfileMetadata.from_text(
                'Sample:   c= 1.8200 mg/ml  Code: BSA_HEPES\nSample: BSA\n'
            )
            assert metadata.extra == [('Sample', 'BSA')]

        def test_parents_from_parents_line(self):
            metadata = AtsasDatScatteringProfileMetadata.from_text('Parent(s): a.dat  b.dat \n')
            assert metadata.parents == ['a.dat', 'b.dat']

        def test_parents_from_parent_lines_keep_spaces(self):
            metadata = AtsasDatScatteringProfileMetadata.from_text(
                'Parent(s): /my data/a.dat /my data/b.dat\n'
                'parent: /my data/a.dat\n'
                'parent: /my data/b.dat\n'
                'parent: \n'
                'parent: \n'
            )
            assert metadata.parents == ['/my data/a.dat', '/my data/b.dat']
            assert metadata.extra == []

        def test_only_empty_parent_lines(self):
            metadata = AtsasDatScatteringProfileMetadata.from_text('Parent(s): a.dat b.dat\nparent: \n')
            assert metadata.parents == ['a.dat', 'b.dat']

        def test_no_parents(self):
            metadata = AtsasDatScatteringProfileMetadata.from_text('Code: BSA\n')
            assert metadata.parents == []

        @pytest.mark.parametrize(
            'value, expected, type_',
            [('7', 7, int), ('6.97297E+00', 6.97297, float)],
            ids=['run', 'average-of-runs'],
        )
        def test_run_number(self, value, expected, type_):
            metadata = AtsasDatScatteringProfileMetadata.from_text(f'Run Number: {value}\n')
            assert metadata.run_no == pytest.approx(expected)
            assert type(metadata.run_no) is type_

        def test_value_that_does_not_fit_raises(self):
            with pytest.raises(OptionsValidationError):
                AtsasDatScatteringProfileMetadata.from_text('Energy [eV]: high\n')

        def test_wavelength_in_angstroms(self):
            metadata = AtsasDatScatteringProfileMetadata.from_text('Wavelength [nm]: 0.123979\n')
            assert metadata.wavelength == pytest.approx(1.23979)

        def test_wavelength_that_does_not_fit_raises(self):
            with pytest.raises(OptionsValidationError):
                AtsasDatScatteringProfileMetadata.from_text('Wavelength [nm]: short\n')

    class TestToText:
        def test_empty(self):
            top, bottom = AtsasDatScatteringProfileMetadata().to_text()
            assert top == 'Sample description: \nSample:   c= 0.0000 mg/ml  Code: \nParent(s): \n'
            assert bottom == '\n'

        def test_order(self):
            metadata = AtsasDatScatteringProfileMetadata(
                creator='dataver',
                energy=10000.4,
                parents=['a.dat', 'b.dat'],
                extra=[('Sample', 'BSA')],
                working_directory='/data',
            )
            top, bottom = metadata.to_text()
            assert top.splitlines()[2] == 'Parent(s): a.dat b.dat'
            assert bottom.splitlines() == [
                'working-directory: /data',
                'Energy [eV]: 10000.4',
                'Sample: BSA',
                'parent: a.dat',
                'parent: b.dat',
                'creator: dataver',
            ]

        @pytest.mark.parametrize(
            'field, value, line',
            [
                ('wavelength', 1.23979, 'Wavelength [nm]: 0.123979'),
                ('petra_current', 100.338, 'PETRA Current: 100.338'),
                ('run_no', 7, 'Run Number: 7'),
                ('time_end', datetime(2025, 4, 8, 10, 41, 23, 127000), 'Timestamp (end): 2025-04-08 10:41:23.127'),
                ('time_end', datetime(2025, 4, 8, 10, 41, 23, 127500), 'Timestamp (end): 2025-04-08 10:41:23.127500'),
            ],
            ids=['wavelength-nm', 'float', 'int', 'milliseconds', 'microseconds'],
        )
        def test_values(self, field, value, line):
            _, bottom = AtsasDatScatteringProfileMetadata(**{field: value}).to_text()
            assert line in bottom.splitlines()

        def test_round_trip(self):
            metadata = AtsasDatScatteringProfileMetadata(
                wavelength=1.23979 * 1.000001,
                time_end=datetime(2025, 4, 8, 10, 41, 23, 127500),
                parents=['/my data/a.dat'],
                extra=[('Code', 'lysozyme'), ('empty', '')],
                sample_code='BSA',
            )
            top, bottom = metadata.to_text()
            result = AtsasDatScatteringProfileMetadata.from_text(top + bottom)
            assert result.wavelength == pytest.approx(metadata.wavelength, rel=1e-14)
            assert result.time_end == metadata.time_end
            assert result.parents == metadata.parents
            assert result.extra == metadata.extra

    class TestFromProfile:
        @staticmethod
        def profile(metadata=None, wavelength=None):
            q = np.linspace(0.1, 1.0, 5)
            return ScatteringProfile(
                {'q': q, 'I': np.ones_like(q)},
                dtypes={'q': AngleQInverseNanometerDtype(), 'I': IntensityArbitraryDtype()},
                radial_col='q',
                metadata=metadata,
                wavelength=wavelength,
            )

        def test_without_metadata(self):
            metadata = AtsasDatScatteringProfileMetadata.from_profile(self.profile(wavelength=1.5))
            assert metadata.wavelength == 1.5
            assert metadata.angular_unit == 'nanometer'
            assert metadata.extra == []

        def test_profile_metadata_kept(self):
            own = AtsasDatScatteringProfileMetadata(sample_code='BSA', extra=[('key', 'value')])
            metadata = AtsasDatScatteringProfileMetadata.from_profile(self.profile(own))
            assert metadata.sample_code == 'BSA'
            assert metadata.extra == [('key', 'value')]

        def test_from_another_format_shared_fields_only(self):
            own = ScatteringProfileMetadata(name='bsa', wavelength=1.5)
            metadata = AtsasDatScatteringProfileMetadata.from_profile(self.profile(own))
            assert metadata.name == 'bsa'
            assert metadata.wavelength == 1.5

        def test_mapping_on_top(self):
            own = AtsasDatScatteringProfileMetadata(sample_code='BSA', buffer='HEPES')
            metadata = AtsasDatScatteringProfileMetadata.from_profile(
                self.profile(own), {'Code': 'BSA_2', 'creator': 'crystallix'}
            )
            assert metadata.sample_code == 'BSA_2'
            assert metadata.creator == 'crystallix'
            assert metadata.buffer == 'HEPES'

        def test_instance_replaces(self):
            own = AtsasDatScatteringProfileMetadata(sample_code='BSA', buffer='HEPES')
            new = AtsasDatScatteringProfileMetadata(sample_code='BSA_2')
            metadata = AtsasDatScatteringProfileMetadata.from_profile(self.profile(own), new)
            assert metadata.sample_code == 'BSA_2'
            assert metadata.buffer is None

        def test_profile_wins_with_a_warning(self, caplog):
            own = AtsasDatScatteringProfileMetadata(wavelength=1.0, angular_unit='angstrom')
            metadata = AtsasDatScatteringProfileMetadata.from_profile(self.profile(own, wavelength=1.5))
            assert metadata.wavelength == 1.5
            assert metadata.angular_unit == 'nanometer'
            assert 'wavelength' in caplog.text
            assert 'angular_unit' in caplog.text

        def test_no_warning_when_equal(self, caplog):
            own = AtsasDatScatteringProfileMetadata(wavelength=1.5, angular_unit='nanometer')
            AtsasDatScatteringProfileMetadata.from_profile(self.profile(own, wavelength=1.5))
            assert caplog.text == ''
