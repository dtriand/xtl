import os
from pathlib import Path

import pytest

from xtl.config.editing import ConfigChangedError, ConfigFile

TEXT = '# My settings\n[units]\ntemperature = "C"  # not K\n'
NEW = TEXT.replace('"C"', '"K"')


@pytest.fixture
def path(tmp_path) -> Path:
    path = tmp_path / 'xtl.toml'
    path.write_bytes(TEXT.encode())
    return path


def test_save(path):
    file = ConfigFile(path)
    assert file.diff(TEXT) == []
    assert file.diff(NEW)[-2:] == ['-temperature = "C"  # not K', '+temperature = "K"  # not K']
    backup = file.save(NEW)
    assert (path.read_text(), backup.read_text()) == (NEW, TEXT)

    # And once more: the first backup stays
    second = file.save(TEXT)
    assert (path.read_text(), backup.read_text(), second.read_text()) == (TEXT, TEXT, NEW)
    assert {p.name for p in path.parent.iterdir()} == {'xtl.toml', 'xtl.toml.bak', 'xtl.toml.bak.1'}


def test_line_endings_stay(path):
    path.write_bytes(TEXT.replace('\n', '\r\n').encode())
    file = ConfigFile(path)
    file.save(file.text.replace('"C"', '"K"'))
    assert path.read_bytes() == NEW.replace('\n', '\r\n').encode()


@pytest.mark.parametrize('text', ['[units', NEW.replace('"K"', '"X"')], ids=['toml', 'value'])
def test_only_valid_text_is_saved(path, text):
    with pytest.raises(ValueError):
        ConfigFile(path).save(text)
    assert [p.name for p in path.parent.iterdir()] == ['xtl.toml']
    assert path.read_text() == TEXT


@pytest.mark.parametrize('is_deleted', [False, True])
def test_changed_by_something_else(path, is_deleted):
    file = ConfigFile(path)
    if is_deleted:
        path.unlink()
    else:
        path.write_text('')
    with pytest.raises(ConfigChangedError):
        file.save(NEW)
    assert [p.name for p in path.parent.iterdir()] == ([] if is_deleted else ['xtl.toml'])


def test_nothing_is_left_after_a_failure(path, monkeypatch):
    def fails(*args):
        raise PermissionError('denied')

    file = ConfigFile(path)
    monkeypatch.setattr(os, 'replace', fails)
    with pytest.raises(PermissionError):
        file.save(NEW)
    assert [p.name for p in path.parent.iterdir()] == ['xtl.toml']
    assert path.read_text() == TEXT


def test_link(path, tmp_path):
    link = tmp_path / 'link.toml'
    try:
        link.symlink_to(path)
    except OSError:
        pytest.skip('Links need permission on Windows')
    ConfigFile(link).save(NEW)
    assert link.is_symlink() and path.read_text() == NEW


def test_upgrade():
    old = f'version = "0.1.0"\n{TEXT}'
    upgraded = ConfigFile.upgrade(old)
    assert upgraded != old and upgraded.endswith(TEXT)
    # Current, newer, without a version, or with errors
    for text in (upgraded, f'version = "99.0.0"\n{TEXT}', TEXT, '[units', old.replace('"C"', '"X"')):
        assert ConfigFile.upgrade(text) == text
