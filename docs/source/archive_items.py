"""
A Sphinx directive for the archive items the fields of the deposition models are written to, so that the docs follow
the code: a row per field that has an item, by model, with a column per archive format::

    .. archive-items:: xtl.deposition.models
"""

import importlib

from docutils import nodes
from docutils.statemachine import StringList
from sphinx.util.docutils import SphinxDirective

# The role that links an item of each archive format; an archive without one shows the item as code
_ROLES = {'mmcif': 'mmcif'}
_TITLES = {'mmcif': 'PDBx/mmCIF'}


class ArchiveItemsDirective(SphinxDirective):
    """The fields of a package's models that have archive items, with the items."""

    required_arguments = 1  # the package, e.g. xtl.deposition.models

    def run(self) -> list[nodes.Node]:
        from xtl.deposition.models.fields import ARCHIVES, field_items
        from xtl_core.options import Options

        package = importlib.import_module(self.arguments[0])
        models = [
            getattr(package, name)
            for name in getattr(package, '__all__', [])
            if isinstance(getattr(package, name), type) and issubclass(getattr(package, name), Options)
        ]
        lines = ['.. list-table::', '   :header-rows: 1', '', '   * - Model', '     - Field']
        lines += [f'     - {_TITLES.get(archive, archive)}' for archive in ARCHIVES]
        for model in models:
            items = {archive: field_items(model, archive) for archive in ARCHIVES}
            fields = [name for name in model.model_fields if any(name in items[a] for a in ARCHIVES)]
            for name in fields:
                lines += [f'   * - :class:`~{model.__module__}.{model.__name__}`', f'     - ``{name}``']
                for archive in ARCHIVES:
                    item = items[archive].get(name)
                    role = _ROLES.get(archive)
                    cell = '' if item is None else (f':{role}:`{item}`' if role else f'``{item}``')
                    lines.append(f'     - {cell}')
        container = nodes.container()
        self.state.nested_parse(StringList(lines, source=self.get_source_info()[0]), self.content_offset, container)
        return container.children


def setup(app):
    app.add_directive('archive-items', ArchiveItemsDirective)
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
