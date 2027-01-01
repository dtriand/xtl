"""
Links to the documentation of the external programs that xtl runs or writes files for, each written once in
:data:`LINKS`.

The descriptions of commands name them in braces, *e.g.* ``{atsas:datcmp}``, which their
:class:`~xtl.cli.utilities.scripts.Script` replaces. Docstrings and the docs use the role ``:ext:``.

Every command imports this module, so it must not import anything that takes long to load.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Link:
    """
    A link, for different kinds of text. As a string, it is plain text: ``datcmp (https://...)``.
    """

    text: str
    """What is shown, as plain text"""

    url: str
    """The address"""

    def __str__(self) -> str:
        return f'{self.text} ({self.url})'

    def to_rich(self, text: str | None = None) -> str:
        """
        The link in rich's markup, for the terminal.

        :param text: What to show instead of the link's own text, *e.g.* ``here``.
        """
        from rich.markup import escape

        return f'[link={self.url}]{escape(text or self.text)}[/link]'

    def to_html(self, text: str | None = None) -> str:
        """
        The link in HTML.

        :param text: What to show instead of the link's own text, *e.g.* ``here``.
        """
        from html import escape

        return f'<a href="{escape(self.url)}">{escape(text or self.text)}</a>'

    def to_rst(self, text: str | None = None) -> str:
        """
        The link in reStructuredText, for the docs.

        :param text: What to show instead of the link's own text, *e.g.* ``here``.
        """
        text = text or self.text
        for char in '\\`<':
            text = text.replace(char, f'\\{char}')
        # With two underscores, other links can have the same text
        return f'`{text} <{self.url}>`__'


LINKS: dict[str, Link] = {
    'atsas': Link('ATSAS', 'https://biosaxs.com/software.html'),
    'atsas:datcmp': Link('datcmp', 'https://biosaxs-com.github.io/atsas/latest/manuals/datcmp.html'),
    'atsas:dataver': Link('dataver', 'https://biosaxs-com.github.io/atsas/latest/manuals/dataver.html'),
    'atsas:datop': Link('datop', 'https://biosaxs-com.github.io/atsas/latest/manuals/datop.html'),
    'autoproc': Link('autoPROC', 'https://www.globalphasing.com/autoproc/'),
    'autoproc:process': Link('process', 'https://www.globalphasing.com/autoproc/'),
    'autoproc:aP_wf_process': Link('aP_wf_process', 'https://www.globalphasing.com/autoproc/'),
    'autoproc:parameters': Link('autoPROC parameters', 'https://www.globalphasing.com/autoproc/manual/appendix1.html'),
    'autoproc:installation': Link(
        'autoPROC installation', 'https://www.globalphasing.com/autoproc/manual/installation/'
    ),
    'autoproc:multi-sweep': Link(
        'Multi-sweep dataset processing', 'https://www.globalphasing.com/autoproc/manual/autoPROC7.html#step5'
    ),
    'easybragg': Link('easyBragg', 'https://github.com/pixel-modelers/easyBragg'),
    'easybragg:easyBragg.python': Link('easyBragg.python', 'https://github.com/pixel-modelers/easyBragg'),
    'modules': Link('Environment Modules', 'https://modules.readthedocs.io/en/latest/'),
    'slurm': Link('SLURM', 'https://slurm.schedmd.com/'),
}
"""
The links by name: a dependency, *e.g.* ``atsas``, or one of its programs, *e.g.* ``atsas:datcmp``, as commands and jobs
require them. Other pages have names of the same form.

:meta hide-value:
"""
