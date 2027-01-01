"""
Printing where the encoding doesn't have all characters, *e.g.* on Windows, if the output goes to a file or to another
program.

Python encodes all text that it prints. A terminal usually gets UTF-8, which has every character, but a pipe or a file on
Windows often gets an older encoding such as cp1252, with 256 characters at most and no ``θ``. By default, Python then
ends with a ``UnicodeEncodeError``. The functions here replace what is missing by something similar instead:

- :func:`replace_missing_characters` turns this on for the output of the process, and is all that a program has to call
- :func:`get_error_handler` is what connects it to Python: an error handler, which Python only calls for characters that
  it can't encode. All others stay as they are, and so does all text in UTF-8
- :func:`replace_character` chooses the replacement of a single character
"""

import codecs
import contextlib
import io
import sys
import unicodedata

# What means the same, in ASCII, so that every encoding has it. Not always as long, since a table that isn't aligned is
#  better than a wrong value. Characters that are only a variant of another one don't have to be here, e.g. `ö`, `…` or
#  `₂`: Unicode itself knows what they are made of (see `replace_character`)
_REPLACEMENTS = {
    # Greek: the names of the letters, as they are usually written in code
    'α': 'alpha',
    'β': 'beta',
    'γ': 'gamma',
    'δ': 'delta',
    'ε': 'epsilon',
    'θ': 'theta',
    'κ': 'kappa',
    'λ': 'lambda',
    'μ': 'u',  # mostly the prefix of a unit, as in `um`
    'π': 'pi',
    'ρ': 'rho',
    'σ': 'sigma',
    'τ': 'tau',
    'φ': 'phi',
    'χ': 'chi',
    'ψ': 'psi',
    'ω': 'omega',
    'Δ': 'Delta',
    'Σ': 'Sigma',
    'Φ': 'Phi',
    'Ω': 'Omega',
    # Math and units
    '°': 'deg',
    '×': 'x',
    '·': '*',
    '±': '+/-',
    '−': '-',  # the minus sign, which isn't the hyphen of the keyboard
    '₋': '-',  # other subscripts don't have to be here, but Unicode makes this one the minus sign above, not a hyphen
    '≤': '<=',
    '≥': '>=',
    '≠': '!=',
    '≈': '~',
    '∞': 'inf',
    '⟨': '<',
    '⟩': '>',
    # Punctuation and symbols
    '–': '-',  # en dash
    '—': '-',  # em dash
    '‘': "'",
    '’': "'",
    '“': '"',
    '”': '"',
    '→': '->',
    '←': '<-',
    '•': '*',
    '●': '*',
    '◆': '*',
    '✓': '+',
    '✔': '+',
    '✗': 'x',
    '✘': 'x',
    # Frames of tables and panels, and progress bars. These are as long as before, so that frames stay aligned
    '─': '-',
    '━': '-',
    '│': '|',
    '┃': '|',
    '┌': '+',
    '┐': '+',
    '└': '+',
    '┘': '+',
    '├': '+',
    '┤': '+',
    '┬': '+',
    '┴': '+',
    '┼': '+',
    '╭': '+',
    '╮': '+',
    '╰': '+',
    '╯': '+',
    '▌': '|',
}

# Superscripts, and what they are on the line. They need a `^` before them: without it, 10⁵ would be 105
_SUPERSCRIPTS = dict(zip('⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ', '0123456789+-=()ni'))


def replace_character(character: str, encoding: str) -> str:
    """
    What to print for a character that an encoding doesn't have: the same one from another place in Unicode, one that
    means the same, or that without its accent. ``?`` if there is nothing like it.

    :param character: The character.
    :param encoding: The encoding.
    """
    # Marks (`Mn`: "mark, nonspacing") only change the character before them, e.g. add an accent, or choose the style of
    #  an emoji. That character is printed or replaced on its own, so nothing is missing without the mark
    if unicodedata.category(character) == 'Mn':
        return ''

    # Some characters are in Unicode twice, and look the same. The encoding may have the other one: normalizing (NFC)
    #  turns the sign for angstrom (U+212B) into the letter (U+00C5), which is in cp1252
    same = unicodedata.normalize('NFC', character)
    # The Greek letter (U+03BC) and the sign for micro (U+00B5) are the other way around: the sign is in cp1252, but
    #  normalizing doesn't lead to it
    if character == 'μ':
        same = 'µ'
    with contextlib.suppress(UnicodeEncodeError):
        same.encode(encoding)  # only to see whether it works
        return same

    if character in _REPLACEMENTS:
        return _REPLACEMENTS[character]
    if character in _SUPERSCRIPTS:
        return f'^{_SUPERSCRIPTS[character]}'

    # What the character is made of (NFKD): `ö` is an `o` and a mark, `…` is three dots, and `½` is a 1, a fraction slash
    #  and a 2. That slash isn't the one in ASCII, and has to be replaced, or else ½ would be 12
    parts = unicodedata.normalize('NFKD', character).replace('\N{FRACTION SLASH}', '/')
    # Of these, only what is in ASCII is kept. Nothing is left of e.g. an emoji or a Chinese character
    return parts.encode('ascii', 'ignore').decode() or '?'


def _replace_part(text: str, start: int, end: int, encoding: str) -> tuple[str, int]:
    """
    Replace a part of a text that an encoding doesn't have. Superscripts and fractions depend on what is next to them, so
    this needs the whole text.

    :param text: The whole text.
    :param start: Where the part starts.
    :param end: Where it ends. None of the characters in between can be encoded.
    :param encoding: The encoding.
    :return: The replacement, and where the text goes on after it. This can be after the end of the part.
    """
    replaced = []
    position = start
    while position < end:
        character = text[position]
        before = text[position - 1] if position else ''

        if character in _SUPERSCRIPTS:
            # All superscripts in a row are one exponent, with a single `^`. The encoding may have some of them, e.g.
            #  cp1252 has `¹`, `²` and `³`, but not the minus of `Å⁻¹`. These are replaced too, for `Å^-1`
            stop = position
            while stop < len(text) and text[stop] in _SUPERSCRIPTS:
                stop += 1
            # If the exponent started with some that the encoding has, those are printed already, and can't be changed
            #  anymore. The rest follows without another `^`: `Ca²⁺` is `Ca²+` in cp1252
            if before not in _SUPERSCRIPTS:
                replaced.append('^')
            replaced += [_SUPERSCRIPTS[superscript] for superscript in text[position:stop]]
            position = stop
            continue

        # A fraction after a number needs a space, or else 2½ would be 21/2
        if before.isdecimal() and unicodedata.decomposition(character).startswith('<fraction>'):
            replaced.append(' ')
        replaced.append(replace_character(character, encoding))
        position += 1
    return ''.join(replaced), position


def get_error_handler(encoding: str) -> str:
    """
    The name of an error handler that replaces missing characters (see :func:`replace_character`), for ``str.encode()``
    or ``open()``. Exponents and fractions stay readable as numbers, *e.g.* ``10^5`` and ``2 1/2``.

    :param encoding: The encoding that it is for. The error itself has only ``charmap`` for many of them.
    :raises LookupError: Python doesn't know the encoding.
    """

    def replace(error: UnicodeError) -> tuple[str, int]:
        # Python calls this with the error that it would raise otherwise. It has the whole text, and which part of it
        #  can't be encoded. Python encodes the text that is returned instead, and goes on at the position next to it
        if not isinstance(error, UnicodeEncodeError):
            raise error  # from reading, where nothing can be replaced
        return _replace_part(error.object, error.start, error.end, encoding)

    # Handlers are known to Python by name, for the whole process. There is one for each encoding, since the handler
    #  can't get it from the error. `lookup()` gives the same name for all spellings, e.g. `UTF8` and `utf-8`, and
    #  registering a name again only replaces its handler with an equal one
    name = f'xtl.replace.{codecs.lookup(encoding).name}'
    codecs.register_error(name, replace)
    return name


def replace_missing_characters() -> None:
    """
    Print something similar for characters that the encoding of the output doesn't have, for the rest of the process.
    Otherwise Python ends with a ``UnicodeEncodeError``.
    """
    for stream in (sys.stdout, sys.stderr):  # each can have another encoding, e.g. if only one of them is a pipe
        # Others can't be changed, e.g. those of tests, or None in a program without a console
        if isinstance(stream, io.TextIOWrapper):
            # It is better to print without this than not at all, so a stream that is closed (ValueError) or has an
            #  encoding that Python doesn't know (LookupError) stays as it is
            with contextlib.suppress(ValueError, LookupError):
                # Only changes what happens with missing characters, not the encoding: whoever reads the output expects
                #  that one
                stream.reconfigure(errors=get_error_handler(stream.encoding))
