"""
The previous layout of autoPROC's results, ``xtl_autoPROC.json``. It is written for what still
reads it: ``xtl.autoproc v1 summarize``, and scripts of users.
"""

from datetime import date
import json
from pathlib import Path
from typing import Any

from xtl.diffraction.crystals import compact_sg
from xtl.diffraction.files.xds import CorrectLpData
from xtl.diffraction.jobs.gphl.autoproc.logs import AutoPROCLogs, ImgInfoData, TruncateXmlData
from xtl.files.logfiles import LogFileData

LEGACY_NAME = 'xtl_autoPROC.json'
"""File name of the results in the previous layout, in the run directory."""


def to_legacy_json(logs: AutoPROCLogs, datasets: list[dict[str, Any]]) -> str:
    """
    The contents of ``xtl_autoPROC.json``. Every key is always there, with ``null`` for the
    values that couldn't be read.

    :param logs: The log files of the run.
    :param datasets: What to write about the sweeps, in the order of their IDs.
    """
    if len(datasets) != len(logs.imginfo):
        raise ValueError(f'Expected {len(logs.imginfo)} datasets, one for each sweep, not {len(datasets)}')

    def by_sweep(sweeps: dict[str, Any]) -> dict[str, Any]:
        parts = {id_: _part(data) for id_, data in sweeps.items()}
        return parts if len(parts) > 1 else next(iter(parts.values()))

    content = {
        'success': (logs.directory / 'staraniso_alldata-unique.mtz').exists(),
        'all_logs_processed': all(data.status == 'complete' for data in logs.all),
        'datasets': datasets,
        'autoproc.imginfo': by_sweep(logs.imginfo),
        'autoproc.truncate': _part(logs.truncate),
        'autoproc.staraniso': _part(logs.staraniso),
        'xds.correct': by_sweep(logs.correct),
    }
    return json.dumps(content, indent=4, default=_to_json, allow_nan=False)


def _part(data: LogFileData) -> dict[str, Any]:
    values = data.values()
    if isinstance(data, ImgInfoData) and data.detector_distance is not None:
        values['detector_distance'] = data.detector_distance / 1000  # in m here, unlike in the other files
    if isinstance(data, TruncateXmlData):
        del values['autoproc_version']
        values['space_group'] = compact_sg(data.space_group) if data.space_group else None
        values['unit_cell'] = values['unit_cell'] or [None] * 6
    if isinstance(data, CorrectLpData):
        del values['xds']['release']
        for name, params in (('input_params', data.input_params), ('refined_params', data.refined_params)):
            values[name]['unit_cell'] = values[name]['unit_cell'] or [None] * 6
            values[name]['space_group'] = params.space_group.number if params.space_group else None
            # The number has a name of its own, in the same place
            values[name] = {
                'space_group_number' if key == 'space_group' else key: value for key, value in values[name].items()
            }
    return {
        '_file': data.file,
        '_file_exists': data.status != 'missing',
        '_is_parsed': data.is_read,
        '_is_processed': data.status == 'complete',
        **values,
    }


def _to_json(value: Any) -> str:
    if isinstance(value, date):  # or a datetime
        return value.isoformat()
    if isinstance(value, Path):
        return value.as_uri()
    raise TypeError(f'Cannot write a {type(value).__name__} to JSON: {value!r}')
