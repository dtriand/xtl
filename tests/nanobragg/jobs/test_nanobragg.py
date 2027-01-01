"""
Tests for the jobs of nanoBragg that don't need easyBragg.
"""

import numpy as np
import pytest

from xtl.jobs.shells import Shell
from xtl.nanobragg.config import AmorphousMaterials
from xtl.nanobragg.jobs.nanobragg import NanoBraggBatchJobConfig


@pytest.fixture
def config(tmp_path) -> NanoBraggBatchJobConfig:
    return NanoBraggBatchJobConfig(input=tmp_path / 'options.json', job_directory=tmp_path)


@pytest.mark.parametrize('material', AmorphousMaterials)
def test_scattering_of_materials(config, material):
    """The script gets the directory with a file for each material that has a name."""
    data = np.loadtxt(config.get_context()['NANOBRAGG_STOL_DIR'] / f'{material.value}.txt')
    assert data.ndim == 2 and data.shape[1] == 2


@pytest.mark.parametrize('shell', [Shell.BASH, Shell.CMD])
def test_directory_is_given_to_the_script(config, shell):
    assert ' --stol-dir=__NANOBRAGG_STOL_DIR__ ' in config.templates[shell]
    assert config.get_context()['NANOBRAGG_SCRIPT'].is_file()
