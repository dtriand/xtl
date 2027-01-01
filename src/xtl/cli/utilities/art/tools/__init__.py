"""
Scripts for working on the pictures. No program uses them, and nothing is downloaded when a picture is drawn.

To see all variants of a picture, by default the electron density of all amino acids:

.. code-block:: shell

    python -m xtl.cli.utilities.art.tools.gallery

To make the files in ``assets/art/molecules`` again from entries of the PDB, which is only needed to change what can be
drawn:

.. code-block:: shell

    python -m xtl.cli.utilities.art.tools.amino_acids
    python -m xtl.cli.utilities.art.tools.proteins
"""

from pathlib import Path
from tempfile import gettempdir
from urllib.request import urlopen

CACHE = Path(gettempdir()) / 'xtl-art'
"""Where downloaded files are kept"""


def download(path: str) -> str:
    """
    The text of a file from https://files.rcsb.org, which is only downloaded once.

    :param path: Its path on the server, *e.g.* ``download/1LYZ.pdb``.
    """
    file = CACHE / Path(path).name
    if not file.exists():
        with urlopen(f'https://files.rcsb.org/{path}', timeout=60) as response:
            content = response.read()
        CACHE.mkdir(exist_ok=True)
        file.write_bytes(content)
    return file.read_text(encoding='utf-8')
