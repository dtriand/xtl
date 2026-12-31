import os
import subprocess
import sys

import pytest

from xtl_core.utils.encoding import get_error_handler, replace_character

TEXT = '2θ = 30°, d ≤ 1.54 Å, 5 μm, q in Å⁻¹, Göttingen, ◆ 🛠️ 日'


@pytest.mark.parametrize(
    'encoding, expected',
    [
        ('utf-8', TEXT),
        ('cp1252', '2theta = 30°, d <= 1.54 Å, 5 µm, q in Å^-1, Göttingen, * ? ?'),
        ('cp1253', '2θ = 30°, d <= 1.54 A, 5 μm, q in A^-1, Gottingen, * ? ?'),
        ('ascii', '2theta = 30deg, d <= 1.54 A, 5 um, q in A^-1, Gottingen, * ? ?'),
    ],
)
def test_text(encoding, expected):
    assert TEXT.encode(encoding, get_error_handler(encoding)).decode(encoding) == expected


@pytest.mark.parametrize(
    'text, encoding, expected',
    [
        ('10⁵ ph/s', 'cp1252', '10^5 ph/s'),
        ('10⁻¹² s', 'cp1252', '10^-12 s'),
        ('10¹² ph/s', 'cp1252', '10¹² ph/s'),
        ('10¹² ph/s', 'ascii', '10^12 ph/s'),
        ('10¹⁵ ph/s', 'cp1252', '10¹5 ph/s'),  # the first digit is printed already
        ('Ca²⁺', 'cp1252', 'Ca²+'),
        ('⁵', 'ascii', '^5'),
        ('H₂O', 'cp1252', 'H2O'),
        ('k₋₁, xₙ₊₁', 'cp1252', 'k-1, xn+1'),
        ('½', 'cp1252', '½'),
        ('½', 'ascii', '1/2'),
        ('2½ and ⅓', 'ascii', '2 1/2 and 1/3'),
        ('2⅓', 'cp1252', '2 1/3'),
    ],
)
def test_numbers_keep_their_value(text, encoding, expected):
    assert text.encode(encoding, get_error_handler(encoding)).decode(encoding) == expected


@pytest.mark.parametrize('character', ['\u212b', '\u00c5'])
def test_both_angstroms(character):
    # The unit and the letter look the same, but only the letter is in cp1252
    assert replace_character(character, 'cp1252') == '\u00c5'


def test_output():
    code = (
        'import sys; from xtl_core.utils.encoding import replace_missing_characters; replace_missing_characters(); '
        'print("2\\u03b8"); print("\\u2264", file=sys.stderr); sys.stdout = None; replace_missing_characters()'
    )
    # NB: On Windows, Python 3.10 doesn't start without some of the system's variables
    env = {**os.environ, 'PYTHONIOENCODING': 'cp1252'}
    done = subprocess.run([sys.executable, '-X', 'utf8=0', '-c', code], env=env, capture_output=True)
    assert (done.returncode, done.stdout.split(), done.stderr.split()) == (0, [b'2theta'], [b'<='])
