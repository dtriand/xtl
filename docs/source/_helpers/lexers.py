"""
Colors for ``.. code-block:: csv``: one for each column.
"""

from pygments.lexer import RegexLexer, bygroups
from pygments.token import Keyword, Literal, Name, Operator, Punctuation

# After the last one, they start again
COLUMNS = (
    Operator,
    Name.Constant,
    Keyword.Declaration,
    Literal.Number,
    Literal.String.Single,
    Name.Constant,
    Keyword.Namespace,
    Literal.Number,
    Literal.String.Single,
    Keyword.Type,
)


class CsvLexer(RegexLexer):
    """
    A lexer for values separated by commas.
    """

    # From https://stackoverflow.com/a/25508711/298171

    name = 'Csv'
    aliases = ['csv', 'comma-separated', 'comma-separated-values']
    filenames = ['*.csv']

    # Each line starts at the root, and each value leads to the next column
    tokens = {
        'root': [(r'^[^,\n]*', COLUMNS[0], 'column-1')],
        **{
            f'column-{i}': [
                (r'(,)([^,\n]*)', bygroups(Punctuation, token), f'column-{(i + 1) % len(COLUMNS)}'),
            ]
            for i, token in enumerate(COLUMNS)
        },
    }


def setup(app):
    app.add_lexer('csv', CsvLexer)
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
