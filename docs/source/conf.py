# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html
import atexit
import builtins
import os
from pathlib import Path
import shutil
import sys
import tempfile

from sphinx import addnodes

sys.path.insert(0, os.path.abspath('.'))  # for `_helpers`
sys.path.insert(0, os.path.abspath('../../src'))  # for xtl

# Autodoc imports modules that load `xtl.settings`, which would read or create a config
#  file. Point XTL_CONFIG to an empty temporary file instead, so that no config is
#  created and the docs always show the default settings.
_config_dir = tempfile.mkdtemp(prefix='xtl-docs-')
atexit.register(shutil.rmtree, _config_dir, ignore_errors=True)
(Path(_config_dir) / 'xtl.toml').touch()
os.environ['XTL_CONFIG'] = str(Path(_config_dir) / 'xtl.toml')

from _helpers import source_links  # noqa: E402 (after adding it to the path)

import xtl  # noqa: E402 (after setting XTL_CONFIG)

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'xtl'
copyright = '2020-%Y, Dimitris P. Triandafillidis'
author = 'Dimitris P. Triandafillidis'
version = xtl.version.string_safe
release = xtl.version.string

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.intersphinx',  # Links to third party packages documentation
    'sphinx.ext.linkcode',  # Source code links
    'sphinx_favicon',  # HTML favicon
    'sphinxcontrib.autodoc_pydantic',  # Pydantic models autodoc
    'sphinx_design',  # Tabs, cards, ...
    '_helpers.shell_tabs',  # Shell-specific commands as tabs
    '_helpers.settings_tables',  # Tables generated from the settings
    '_helpers.external_links',  # Links to external programs by name
    '_helpers.cli_help',  # Help of the commands, as in a terminal
    '_helpers.lexers',  # Colors for CSV files
]

templates_path = ['_templates']

# Autodoc options
autodoc_default_options = {'members': True, 'undoc-members': True}
autodoc_typehints = 'description'  # API type hints are shown in the description
autodoc_class_signature = 'separated'  # Only show class name, not the full signature

# Pydantic autodoc options
autodoc_pydantic_model_show_json = False

# Source code links
linkcode_resolve = source_links.find_link

# Documentation for third party packages
intersphinx_mapping = {
    'numpy': ('https://numpy.org/doc/stable/', None),
    'pandas': ('https://pandas.pydata.org/pandas-docs/stable/', None),
    'pydantic': ('https://docs.pydantic.dev/latest/', None),
    'python': ('https://docs.python.org/3', None),
    'rich': ('https://rich.readthedocs.io/en/stable/', None),
}

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'sphinx_book_theme'
html_theme_options = {
    'show_toc_level': 2,
    'logo': {
        'image_light': '_static/icon.png',
        'image_dark': '_static/icon.png',
    },
    'repository_url': source_links.REPOSITORY,
    'use_repository_button': True,
    'use_issues_button': True,
    'use_fullscreen_button': False,
    'use_download_button': False,
    'extra_footer': f'XTL v{xtl.version.string} ({xtl.version.date.strftime("%b %d, %Y")})',
}

html_static_path = ['_static']
favicons = [
    'favicon-32x32.png',
    'favicon-16x16.png',
]

# Add custom JavaScript and CSS to all pages
html_js_files = [
    'js/version-selector.js',
    'js/checklist.js',
]
html_css_files = [
    'css/checklist.css',
]


_BUILTIN_TYPES = {name for name, obj in vars(builtins).items() if isinstance(obj, type)}


def _link_builtins_to_python(app, doctree):
    """
    Link builtin types in annotations (e.g. ``tuple``) to Python's docs. Sphinx otherwise
    looks for them among our objects too, and finds members of the same name (e.g.
    ``FilePermissions.tuple``).
    """
    for node in doctree.findall(addnodes.pending_xref):
        if node.get('refdomain') == 'py' and node.get('reftype') == 'class' and node['reftarget'] in _BUILTIN_TYPES:
            for attribute in ('refspecific', 'py:module', 'py:class'):
                node.attributes.pop(attribute, None)


def setup(sphinx):
    """
    Link builtin types to Python's docs
    """
    sphinx.connect('doctree-read', _link_builtins_to_python)
