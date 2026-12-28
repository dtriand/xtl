"""
Sphinx role for links to the documentation of external programs, by their names in :data:`xtl.shared.links.LINKS`, so
that each address is written once. A name that isn't there is a warning::

    Compared with :ext:`atsas:datcmp`; its parameters are listed :ext:`here <autoproc:parameters>`.
"""

from docutils import nodes
from sphinx.util import logging
from sphinx.util.docutils import ReferenceRole

from xtl.shared.links import LINKS

logger = logging.getLogger(__name__)


class ExternalLinkRole(ReferenceRole):
    """
    A link from :data:`xtl.shared.links.LINKS`, with its own text or another one.
    """

    def run(self) -> tuple[list[nodes.Node], list[nodes.system_message]]:
        link = LINKS.get(self.target)
        if link is None:
            logger.warning('No link to an external program: %s', self.target, location=self.get_location())
            return [nodes.literal(self.rawtext, self.title)], []
        text = self.title if self.has_explicit_title else link.text
        return [nodes.reference(self.rawtext, text, refuri=link.url, internal=False)], []


def setup(app):
    app.add_role('ext', ExternalLinkRole())
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
