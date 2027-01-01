from pathlib import Path

import pytest


@pytest.fixture
def source(tmp_path) -> Path:
    path = tmp_path / 'source.txt'
    path.write_text('some text', encoding='utf-8')
    return path
