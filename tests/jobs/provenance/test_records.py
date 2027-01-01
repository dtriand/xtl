"""
Tests for the record of a run, and for writing it to its file and reading it back.
"""

from datetime import datetime, timezone
from enum import Enum
import json
from pathlib import Path
import re

import numpy as np
import pytest

from xtl.jobs.provenance import RECORD_NAME, ErrorInfo, RunRecord, artifact, read_record
from xtl.jobs.provenance.records import new_run_id, now, write_record


class Color(Enum):
    RED = 'red'


def make_record(**kwargs) -> RunRecord:
    return RunRecord(**{'run_id': new_run_id(), 'slug': 'Job', 'status': 'succeeded', 'started': now()} | kwargs)


class TestRunRecord:
    def test_run_ids(self):
        first, second = new_run_id(), new_run_id()
        assert re.fullmatch(r'\d{8}T\d{6}-[0-9a-f]{6}', first)
        assert first != second

    def test_error(self):
        error = ErrorInfo.from_exception(json.JSONDecodeError('not JSON', '', 0))
        assert error.type == 'json.decoder.JSONDecodeError'
        assert error.message.startswith('not JSON')


class TestFile:
    def test_round_trip(self, tmp_path, source):
        record = make_record(
            outputs=[artifact(source, 'text')], metrics={'bytes': 9}, error=ErrorInfo(type='a.B', message='ünïcode')
        )
        path = write_record(record, tmp_path)
        assert path == tmp_path / RECORD_NAME
        # By its directory, or its path
        assert read_record(tmp_path) == read_record(path) == record

    def test_written_over_the_last_one(self, tmp_path):
        write_record(make_record(status='running'), tmp_path)
        write_record(make_record(), tmp_path)
        assert read_record(tmp_path).status == 'succeeded'
        assert [path.name for path in tmp_path.iterdir()] == [RECORD_NAME]

    def test_missing(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            read_record(tmp_path)

    @pytest.mark.parametrize(
        'value, written',
        [
            (Path('a.txt'), 'a.txt'),
            (datetime(2026, 12, 3, tzinfo=timezone.utc), '2026-12-03T00:00:00+00:00'),
            (Color.RED, 'red'),
            ({1}, [1]),
            (np.array([1.5, 2]), [1.5, 2.0]),
            (np.float32(0.5), 0.5),
            (1j, '1j'),
        ],
        ids=['path', 'datetime', 'enum', 'set', 'array', 'scalar', 'other'],
    )
    def test_values_that_json_cannot_hold(self, tmp_path, value, written):
        path = write_record(make_record(metrics={'value': value}), tmp_path)
        assert json.loads(path.read_text(encoding='utf-8'))['metrics'] == {'value': written}
