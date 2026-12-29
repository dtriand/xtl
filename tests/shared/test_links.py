from pathlib import Path
import re

import pytest
from rich.text import Text

from xtl.config.settings import DependenciesSettings
from xtl.shared.links import LINKS, Link


class TestLink:
    link = Link('a[b] & `c`', 'https://example.com/?a=1&b=2')

    def test_text(self):
        assert str(self.link) == 'a[b] & `c` (https://example.com/?a=1&b=2)'

    def test_rich(self):
        text = Text.from_markup(self.link.to_rich())
        assert text.plain == 'a[b] & `c`'
        assert [span.style for span in text.spans] == ['link https://example.com/?a=1&b=2']
        assert Text.from_markup(self.link.to_rich('here')).plain == 'here'

    def test_html(self):
        assert self.link.to_html() == '<a href="https://example.com/?a=1&amp;b=2">a[b] &amp; `c`</a>'
        assert self.link.to_html('here') == '<a href="https://example.com/?a=1&amp;b=2">here</a>'

    def test_rst(self):
        assert self.link.to_rst() == r'`a[b] & \`c\` <https://example.com/?a=1&b=2>`__'
        assert self.link.to_rst('here') == '`here <https://example.com/?a=1&b=2>`__'


def test_every_program_has_a_link():
    names = set()
    for name, dependency in DependenciesSettings().items():
        names |= {name, *(f'{name}:{program}' for program in dependency.provides)}
    assert names <= LINKS.keys()


def test_names_in_the_docs():
    """The role `:ext:` only has names of links, in docstrings and on the pages of the docs."""
    root = Path(__file__).parents[2]
    files = [*(root / 'src/xtl').rglob('*.py'), *(root / 'docs/source').rglob('*.rst')]
    # Not the names that code fills in, as in ':ext:`{name}`'
    used = {name for file in files for name in re.findall(r':ext:`(?:[^`<]*<)?([^`>{]+)[`>]', file.read_text('utf-8'))}
    assert 'autoproc:installation' in used
    assert used <= LINKS.keys()


@pytest.mark.parametrize('name', LINKS)
def test_addresses(name):
    # The names must also fit in the braces of a help text
    assert re.fullmatch(r'[\w:.-]+', name)
    assert re.fullmatch(r'https://[^\s\[\]<>]+', LINKS[name].url)
