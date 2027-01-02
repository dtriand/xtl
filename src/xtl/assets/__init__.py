"""
The files of xtl that aren't code:

- ``art``: what pictures are drawn from, *e.g.* logos and simplified shapes of molecules
- ``data``: scientific data for calculations, *e.g.* the scattering of water
- ``fonts``: fonts for web pages, with their licenses
- ``web``: what web pages are made from, *e.g.* the reports of recorded runs. ``web/icons`` is made by
  ``just assets`` from the drawings in the directory ``assets`` of the repository, so don't edit it
"""

from pathlib import Path

__all__ = ['ASSETS']

ASSETS = Path(__file__).parent
"""The directory that they are in"""
