import pytest

from tests.cli.helpers import invoke, Run
from xtl.cli.math import app


class TestSpacing:
    @staticmethod
    def spacing(*args: object) -> Run:
        return invoke(app, 'spacing', *args)

    def test_all_units(self):
        exit_code, output = self.spacing(8, 'd_a', '-w', 1)
        lines = [line.split() for line in output.splitlines()]
        assert exit_code == 0
        assert lines[0] == ['2\u03b8', 'd', 'q', 's']
        # The value that was given is in italics, which aren't seen here, but neither is their markup
        assert lines[1][:3] == ['7.166643\u00b0', '8.000000', '\u00c5']
        assert lines[2][:4] == ['0.125082', 'rad', '0.800000', 'nm']
        assert lines[3] == ['Assuming', '\u03bb=1.000000', '\u00c5']

    @pytest.mark.parametrize('args', [(8, 'd_a', '-w', 1), (12000, 'd_a', '-w', 1), (170, '2th', '-w', 1)])
    def test_aligned(self, args):
        """The decimal points of each column are below each other."""
        first, second = self.spacing(*args).output.splitlines()[1:3]
        points = [[i for i, character in enumerate(line) if character == '.'] for line in (first, second)]
        assert len(points[0]) == 4 and points[0] == points[1]

    @pytest.mark.parametrize(
        'value, units, expected',
        [
            (0, 'q_a', ['0.000000\u00b0', '-', '0.000000', '1/\u00c5', '0.000000', '1/\u00c5']),
            (0, 'd_a', ['-', '0.000000', '\u00c5', '-', '-']),
            # Too small for an angle with this wavelength
            (0.4, 'd_a', ['-', '0.400000', '\u00c5', '15.707963', '1/\u00c5', '2.500000', '1/\u00c5']),
        ],
    )
    def test_no_value(self, value, units, expected):
        exit_code, output = self.spacing(value, units, '-w', 1)
        lines = [line.split() for line in output.splitlines()]
        # Without warnings of Python
        assert (exit_code, len(lines), lines[1]) == (0, 4, expected)

    def test_one_unit(self):
        assert self.spacing(8, 'd_a', '-t', '2theta', '-w', 1) == (0, 'd=8.000000 \u00c5 is 2\u03b8=7.166643\u00b0\n')

    def test_energy(self):
        args = (8, 'd_a', '-t', '2theta', '-e', 12)
        result = 'd=8.000000 \u00c5 is 2\u03b8=7.404917\u00b0\n'
        assert self.spacing(*args) == (0, result)
        assert self.spacing(*args, '-v') == (0, f'Converted 12.000000 keV to 1.033202 \u00c5\n{result}')

    def test_identifiers(self):
        """Printed without the arguments that the command needs."""
        exit_code, output = self.spacing('--ids')
        assert exit_code == 0
        assert 'Radial units' in output
        assert 'd, d_a, a, angstrom' in output

    @pytest.mark.parametrize(
        'args, message',
        [
            (['nope'], "Unknown identifier 'nope'"),
            (['d_a', '-t', 'nope'], "Unknown identifier --to='nope'"),
            (['d_a'], 'Wavelength required'),
            (['d_a', '-w', 1, '-e', 1], 'Please specify either wavelength or energy'),
        ],
    )
    def test_mistakes(self, args, message):
        exit_code, output = self.spacing(8, *args)
        assert exit_code == 2
        assert output.startswith(message)

    def test_help(self):
        output = self.spacing('--help').output
        assert '--verbose' in output
        assert '--debug' in output
