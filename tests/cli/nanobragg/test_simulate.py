"""
Tests for ``xtl.nanobragg simulate`` that don't need easyBragg.
"""

import json
from pathlib import Path

import pytest

from tests.cli.helpers import invoke
from xtl import settings
from xtl.cli.nanobragg import app
from xtl.cli.nanobragg.simulate import IMAGES_DIRECTORY, OPTIONS_FILE
from xtl.jobs.shells import Shell
from xtl.nanobragg.jobs.nanobragg import NanoBraggBatchJob, NanoBraggBatchJobConfig
from xtl.shared.cli import ExitCode

INPUTS = ['notes.txt', 'options.json', 'r.mtz']


@pytest.fixture
def directory(tmp_path, monkeypatch) -> Path:
    """The current directory, with the input of a simulation. The simulation only writes an empty image."""
    templates = {
        Shell.BASH: 'touch "__NANOBRAGG_OUTPUT_DIR__/image_1.png"',
        Shell.CMD: 'type nul > "__NANOBRAGG_OUTPUT_DIR__\\image_1.png"',
    }
    monkeypatch.setattr(NanoBraggBatchJobConfig.model_fields['templates'], 'default_factory', lambda: templates)
    NanoBraggBatchJobConfig.model_rebuild(force=True)
    monkeypatch.setattr(NanoBraggBatchJob, '_dependencies', frozenset())
    monkeypatch.setattr(settings.dependencies, 'check', False)
    monkeypatch.chdir(tmp_path)
    for name in INPUTS:
        (tmp_path / name).touch()
    options = {
        'structure': {'reflections': 'r.mtz'},
        'detector': {'type': 'simple', 'distance': 100, 'nx': 10, 'ny': 10, 'pixel_size': 0.1},
        'beam': {},
    }
    (tmp_path / 'options.json').write_text(json.dumps(options), encoding='utf-8')
    yield tmp_path
    monkeypatch.undo()
    NanoBraggBatchJobConfig.model_rebuild(force=True)


def get_names(directory: Path) -> set[str]:
    return {path.name for path in directory.iterdir()}


def test_in_the_current_directory(directory):
    run = invoke(app, 'simulate', 'options.json')
    assert run.exit_code == 0
    assert f'Simulation completed, its images are in: {directory / IMAGES_DIRECTORY}' in run.output
    assert {*INPUTS, OPTIONS_FILE} <= get_names(directory)
    assert 'image_1.png' in get_names(directory / IMAGES_DIRECTORY)


def test_again_in_the_same_directory(directory):
    assert invoke(app, 'simulate', 'options.json', '-o', 'a/b').exit_code == 0
    images = directory / 'a/b' / IMAGES_DIRECTORY
    # From a longer simulation, and files that aren't from one
    (images / 'image_2.png').touch()
    others = {'image_a.png', 'image_1.cbf', 'nanobragg.py'}
    for name in others:
        (images / name).touch()
    (directory / 'a/b/image_1.png').touch()

    before = get_names(images)
    run = invoke(app, 'simulate', 'options.json', '-o', 'a/b')
    assert run.exit_code == ExitCode.OUTPUT
    assert run.output.startswith('Error: Results of an earlier simulation are in: ')
    assert get_names(images) == before

    # Also with the options that the first one has saved, which are replaced too
    run = invoke(app, 'simulate', f'a/b/{OPTIONS_FILE}', '-o', 'a/b', '--force')
    assert run.exit_code == 0
    assert 'Warning: Replacing ' in run.output and 'Simulation completed' in run.output
    assert get_names(images) == before - {'image_2.png'}
    assert (directory / 'a/b' / OPTIONS_FILE).stat().st_size > 0
    assert (directory / 'a/b/image_1.png').exists()
    assert set(INPUTS) <= get_names(directory)


def test_directory_that_cannot_be_written(directory, monkeypatch):
    def fails(self, *args, **kwargs):
        raise PermissionError('read-only')

    monkeypatch.setattr('xtl.nanobragg.config.NanoBraggOptions.to_json', fails)
    run = invoke(app, 'simulate', 'options.json')
    assert run == (ExitCode.OUTPUT, 'Error: Could not write to the output directory: read-only\n')
