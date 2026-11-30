from datetime import datetime

import pytest

from xtl_core.options.exceptions import OptionsValidationError
from xtl.scattering.metadata import AtsasDatScatteringProfileMetadata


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
