"""
Links from builtin types in annotations, *e.g.* ``tuple``, to Python's docs. Sphinx otherwise looks for them among our
objects too, and finds members of the same name, *e.g.* ``FilePermissions.tuple``.
"""

import builtins

from sphinx import addnodes

BUILTIN_TYPES = {name for name, obj in vars(builtins).items() if isinstance(obj, type)}


def link_to_python(app, doctree):
    """
    Remove from the references to builtin types what makes Sphinx look for them in our modules and classes.
    """
    for node in doctree.findall(addnodes.pending_xref):
        if node.get('refdomain') == 'py' and node.get('reftype') == 'class' and node['reftarget'] in BUILTIN_TYPES:
            for attribute in ('refspecific', 'py:module', 'py:class'):
                node.attributes.pop(attribute, None)


def setup(app):
    app.connect('doctree-read', link_to_python)
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
