"""
From the datasets that a user lists to runs of autoPROC: a CSV file, images, or the namelist files
of workflows. Nothing here prints, asks or writes anything.

The rows come from :func:`read_csv`, :func:`from_images` or :func:`from_nml_files`, and
:func:`group_rows` turns them into runs. Each :class:`AutoPROCRun` tells which sweeps to find, and
then gives the configuration of its job.
"""

from collections.abc import Iterable, Mapping
from functools import cached_property
from pathlib import Path, PurePosixPath
import re
from typing import Any

from pydantic import field_validator
from pydantic.fields import FieldInfo

from xtl.diffraction.images.sweeps import ImageSweep
from xtl.diffraction.jobs.gphl.autoproc.jobs import AutoPROCProcessJobConfig, AutoPROCProcessWFJobConfig
from xtl.diffraction.jobs.gphl.autoproc.options import AutoPROCOptions, ResolutionCutoff
from xtl.diffraction.jobs.sweeps import FindImageSweepJobConfig
from xtl.jobs.directories import RunDirectory
from xtl_core.containers import Table
from xtl_core.options import Option, Options
from xtl_core.options.exceptions import OptionsValidationError
from xtl_core.utils.paths import absolute_path, path_is_file

NO_LOW_RESOLUTION, NO_HIGH_RESOLUTION = 999.0, 0.1
"""What stands for a resolution limit that isn't given, since autoPROC takes only both."""

DEFAULTS: dict[str, Any] = {'anomalous': True, 'resolution_cutoff_criterion': ResolutionCutoff.CC_HALF}
"""Options of a run that are given neither for it nor for all runs, by their names without nesting."""

LIST_COLUMNS = (
    'unit_cell',
    'macros',
    'xds_idxref_refine_params',
    'xds_integrate_refine_params',
    'xds_correct_refine_params',
)
"""Columns of a CSV file with several values, separated by semicolons."""

IMAGE_COLUMNS = ('first_image', 'dataset_dir', 'dataset_name')
"""Columns of a CSV file that say where images are, which for workflows the namelist files do."""


class DatasetPaths(Options):
    """
    Where the images of a dataset are, and where its results go. The paths are only worked out:
    nothing is read from the disk.
    """

    first_image: str | None = Option(default=None, desc='Path to the first image, or to any other of the sweep')
    raw_data_dir: str | None = Option(default=None, desc='Directory of all raw data')
    dataset_dir: str | None = Option(default=None, desc='Directory of the images within the raw data directory')
    dataset_name: str | None = Option(default=None, desc='Name of the images without their number')
    processed_data_dir: str | None = Option(
        default=None, desc='Directory of all processed data (default: the current directory)'
    )
    output_dir: str | None = Option(
        default=None, desc='Directory of the results within the processed data directory (default: from the images)'
    )
    output_subdir: str | None = Option(default=None, desc='Directory within the output directory')

    def with_defaults(self, defaults: 'DatasetPaths | None') -> 'DatasetPaths':
        """These paths, with those that aren't given taken from others."""
        if defaults is None:
            return self
        given = {name: value for name, value in self if value is not None}
        return DatasetPaths(**{**dict(defaults), **given})

    def find_images(self) -> dict[str, Any]:
        """
        What to find the sweep by, for :class:`~xtl.diffraction.jobs.sweeps.FindImageSweepJobConfig`:
        the ``image``, or the ``directory`` and the ``name`` of the images.

        :raises ValueError: If a path is missing for that, or the images aren't in the raw data
            directory.
        """
        if self.first_image is not None:
            image = Path(self.first_image)
            if not _is_absolute(image):
                if self.raw_data_dir is None:
                    raise ValueError(f'`first_image` is a relative path, which needs a `raw_data_dir`: {image}')
                image = Path(self.raw_data_dir) / _relative(self.dataset_dir or '') / image
            image = absolute_path(image)
            self._images_directory(image.parent)
            return {'image': image}

        if self.raw_data_dir is None or self.dataset_dir is None or self.dataset_name is None:
            needed = ('raw_data_dir', 'dataset_dir', 'dataset_name')
            missing = [name for name in needed if getattr(self, name) is None]
            raise ValueError(f'Without `first_image`, {_names(needed)} are needed; missing: {_names(missing)}')
        directory = absolute_path(Path(self.raw_data_dir) / _relative(self.dataset_dir))
        self._images_directory(directory)
        return {'directory': directory, 'name': self.dataset_name}

    def output_directory(self, sweep: ImageSweep) -> Path:
        """
        The directory for the runs of a sweep: ``output_dir`` within the processed data
        directory. Without it, the directory is named like that of the images: by its path within
        the raw data directory if there is one, otherwise by its name and that of the sweep.

        :param sweep: The images that were found.
        :raises ValueError: If the images aren't in the raw data directory.
        """
        if self.output_dir is not None:
            directory = Path(_relative(self.output_dir))
        elif self.raw_data_dir is not None:
            directory = self._images_directory(absolute_path(sweep.directory))
        else:
            parent = sweep.directory.name
            directory = Path(sweep.name) if parent == sweep.name else Path(parent, sweep.name)
        return absolute_path(Path(self.processed_data_dir or '.', directory, _relative(self.output_subdir or '')))

    def _images_directory(self, directory: Path) -> Path:
        """The directory of the images within the raw data directory, if there is one."""
        if self.raw_data_dir is None:
            return directory
        raw = absolute_path(self.raw_data_dir)
        if raw not in directory.parents:
            raise ValueError(f'The images must be in a directory within `raw_data_dir` ({raw}): {directory}')
        return directory.relative_to(raw)


class DatasetRow(Options):
    """A dataset as it is listed: a line of a CSV file, an image, or the namelist file of a workflow."""

    source: str = Option(desc='Where the dataset is listed, for error messages, e.g. `line 3`')
    paths: DatasetPaths = Option(default_factory=DatasetPaths, desc='Where the images are, and where the results go')
    nml_file: Path | None = Option(default=None, desc='Path to the NML file of a workflow, instead of images')
    nml_from: str | None = Option(default=None, desc='Where the images were, as written in the NML file')
    nml_to: str | None = Option(default=None, desc='Where the images are now, if not where the NML file says')
    group_id: str | None = Option(default=None, desc='Datasets with the same ID are merged together')
    label: str | None = Option(default=None, desc='Label at the end of the name of the run directory')
    h5_path: str | None = Option(default=None, desc='Path of the images within the HDF5 master file')
    options: dict[str, Any] = Option(
        default_factory=dict, desc='Options of autoPROC, by their names without nesting, not validated yet'
    )

    @field_validator('label')
    @classmethod
    def _check_label(cls, label: str | None) -> str | None:
        try:
            RunDirectory(parent=Path(), label=label)
        except ValueError as e:
            raise ValueError('can only have letters, digits, `.`, `_` and `-`, without a dot at the end') from e
        return label

    @property
    def nml_replace(self) -> tuple[str, str] | None:
        """
        The directory in the paths of the images in the namelist file, and the one to replace it with. ``None`` if the
        images are where the file says.

        :raises ValueError: If only one of them is given.
        """
        if self.nml_from is None and self.nml_to is None:
            return None
        if self.nml_from is None or self.nml_to is None:
            given, missing = ('nml_to', 'nml_from') if self.nml_from is None else ('nml_from', 'nml_to')
            raise ValueError(f'`{given}` is given without `{missing}`')
        return self.nml_from, absolute_path(self.nml_to, keep_posix=True).as_posix()


class DatasetList(Options):
    """The contents of a CSV file."""

    rows: list[DatasetRow] = Option(desc='The datasets, one for each line')
    unknown_columns: list[str] = Option(default_factory=list, desc='Columns that were ignored')


class AutoPROCRun(Options):
    """A run of autoPROC: its datasets, and the options for all of them."""

    rows: list[DatasetRow] = Option(min_length=1, desc='The datasets to process together')
    options: AutoPROCOptions = Option(default_factory=AutoPROCOptions, desc='Options of autoPROC')

    @property
    def source(self) -> str:
        """Where the datasets are listed, for messages."""
        return _join_sources(self.rows)

    @property
    def nml_file(self) -> Path | None:
        """The namelist file, if this is a run of a workflow."""
        return self.rows[0].nml_file

    @property
    def label(self) -> str | None:
        """The label of the run directory."""
        return next((row.label for row in self.rows if row.label is not None), None)

    @cached_property
    def nml_sweeps(self) -> list[ImageSweep]:
        """
        The sweeps of the workflow, as the namelist file gives them, but with the directory of the images
        replaced if ``nml_from`` and ``nml_to`` are given. The file is read once.

        :raises OSError: If the file can't be opened.
        :raises ValueError: If the file has no sweeps, or isn't valid, or images are not in the directory to
            replace.
        """
        # NB: Needs `f90nml`, which other runs don't
        from xtl.diffraction.jobs.gphl.nml import read_workflow_sweeps

        if self.nml_file is None:
            return []
        return [sweep.images for sweep in read_workflow_sweeps(self.nml_file, self.rows[0].nml_replace)]

    def find_configs(self) -> list[FindImageSweepJobConfig]:
        """
        What to find the sweeps by, for :class:`~xtl.diffraction.jobs.sweeps.FindImageSweepJob`:
        one for each dataset, or for each sweep of a workflow.
        """
        if self.nml_file is not None:
            h5_path = self.rows[0].h5_path
            return [
                FindImageSweepJobConfig(image=sweep.first_image_path, h5_path=h5_path if sweep.is_hdf5 else None)
                for sweep in self.nml_sweeps
            ]
        return [FindImageSweepJobConfig(**row.paths.find_images(), h5_path=row.h5_path) for row in self.rows]

    def sweeps(self, found: Iterable[ImageSweep]) -> list[ImageSweep]:
        """
        The sweeps to process. Several images of the same sweep count once. The sweeps of a
        workflow keep the images that the namelist file gives, since autoPROC reads them from there.

        :param found: The sweeps that were found, in the order of :meth:`find_configs`.
        """
        if self.nml_file is None:
            return list({(sweep.directory, sweep.template): sweep for sweep in found}.values())
        return [_with_missing_images(given, sweep) for given, sweep in zip(self.nml_sweeps, found, strict=True)]

    def missing_images(self, found: Iterable[ImageSweep]) -> list[str]:
        """
        Which images the namelist file of a workflow names before the first or after the last one
        that was found, as text for each sweep. Empty if there are none, and for other runs.

        :param found: The sweeps that were found, in the order of :meth:`find_configs`.
        """
        if self.nml_file is None:
            return []
        messages = []
        for given, sweep in zip(self.nml_sweeps, found, strict=True):
            first, last = given.first_image, given.last_image
            if first is None or last is None or sweep.first_image is None or sweep.last_image is None:
                continue  # HDF5 files whose images weren't counted
            if first < sweep.first_image or last > sweep.last_image:
                messages.append(
                    f'{sweep.directory / sweep.template}: {self.nml_file} has the images {first}-{last}, '
                    f'but there are only {sweep.first_image}-{sweep.last_image}'
                )
        return messages

    def output_directory(self, sweeps: list[ImageSweep]) -> Path:
        """
        The directory that the numbered directory of the run is created in: that of the first
        dataset.

        :param sweeps: The sweeps to process, from :meth:`sweeps`.
        :raises ValueError: If the images aren't in the raw data directory.
        """
        return self.rows[0].paths.output_directory(sweeps[0])

    def job_config(self, sweeps: list[ImageSweep]) -> AutoPROCProcessJobConfig | AutoPROCProcessWFJobConfig:
        """
        The configuration of :class:`~xtl.diffraction.jobs.gphl.autoproc.jobs.AutoPROCProcessJob`,
        or of :class:`~xtl.diffraction.jobs.gphl.autoproc.jobs.AutoPROCProcessWFJob` for a workflow.

        :param sweeps: The sweeps to process, from :meth:`sweeps`.
        :raises ValueError: If autoPROC can't be given the images, *e.g.* because of their path.
        """
        directory = RunDirectory(parent=self.output_directory(sweeps), label=self.label)
        if self.nml_file is None:
            return AutoPROCProcessJobConfig(sweeps=sweeps, options=self.options, job_directory=directory)
        return AutoPROCProcessWFJobConfig(
            sweeps=sweeps,
            options=self.options,
            nml_file=self.nml_file,
            nml_replace=self.rows[0].nml_replace,
            job_directory=directory,
        )


def dataset_columns(*, workflow: bool = False) -> dict[str, FieldInfo]:
    """
    The columns of a CSV file that are about the datasets themselves, and the fields behind them: those of
    :class:`DatasetPaths` and some of :class:`DatasetRow`. The other columns are the options of autoPROC,
    :meth:`AutoPROCOptions.flat_fields <xtl.diffraction.jobs.gphl.options.GPhLOptions.flat_fields>`.

    :param workflow: The columns of a list of workflows: those of the namelist files instead of those of the images
        and groups.
    """
    paths, row = DatasetPaths.model_fields, DatasetRow.model_fields
    own, common = ('group_id',), ('label', 'h5_path')
    if workflow:
        paths = {name: field for name, field in paths.items() if name not in IMAGE_COLUMNS}
        own = ('nml_file', 'nml_from', 'nml_to')
    return {**paths, **{name: row[name] for name in (*own, *common)}}


def read_csv(file: str | Path, defaults: DatasetPaths | None = None, *, workflow: bool = False) -> DatasetList:
    """
    Read the datasets from a CSV file. Its first line has the names of the columns, after a ``#``:
    those of :func:`dataset_columns`, and the options of autoPROC by their names without nesting
    (:meth:`AutoPROCOptions.flat_names <xtl.diffraction.jobs.gphl.options.GPhLOptions.flat_names>`).
    Values with several items have semicolons between them. Other lines that start with ``#``, and
    empty ones, are skipped.

    :param file: The path to the file.
    :param defaults: Paths for the datasets that don't have their own.
    :param workflow: Read a list of workflows: the column ``nml_file`` instead of those of the
        images and groups.
    :raises OSError: If the file can't be opened.
    :raises ValueError: If the file isn't valid. The message has all lines with a problem.
    """
    columns, table = _read_table(file)
    path_columns = dataset_columns(workflow=workflow).keys() & DatasetPaths.model_fields.keys()
    row_columns = dataset_columns(workflow=workflow).keys() - path_columns
    options = AutoPROCOptions.flat_names()
    known = [name for name in columns if name in path_columns or name in row_columns or name in options]
    if 'beamline' in columns:
        raise ValueError(f'{file} has the column `beamline`, which is now `macros`: rename it, the values stay valid')
    if duplicates := sorted({name for name in known if known.count(name) > 1}):
        raise ValueError(f'{file} has columns more than once: {_names(duplicates)}')
    if workflow and 'nml_file' not in known:
        raise ValueError(f'{file} has no column `nml_file`')

    rows, problems = [], []
    for *values, number in table:
        if not any(value.strip() for value in values):
            continue
        try:
            if any('\n' in value for value in values):
                raise ValueError('a value goes on in the next line; is there a quote too many?')
            row = {name: value for name, value in zip(columns, values) if name in known and value.strip()}
            paths = DatasetPaths(**{name: row[name] for name in path_columns & row.keys()})
            rows.append(
                _checked_row(
                    source=_line_source(number),
                    paths=paths.with_defaults(defaults),
                    options={name: _read_value(name, row[name]) for name in options if name in row},
                    **{name: row[name] for name in row_columns & row.keys()},
                    workflow=workflow,
                )
            )
        except ValueError as e:
            problems.append(f'{_line_source(number)}: {_message(e)}')
    if problems:
        raise ValueError(_list_problems(f'{file} is not valid', problems))
    if not rows:
        raise ValueError(f'{file} has no datasets')
    return DatasetList(rows=rows, unknown_columns=[name for name in columns if name and name not in known])


def fill_csv(file: str | Path, values: Mapping[str, Mapping[str, str]]) -> Table:
    """
    The contents of a CSV file with other values in some of its columns, *e.g.* to write a new file. Columns that the
    file doesn't have are added at the end. Comments and empty lines are left out.

    :param file: The path to the file, which doesn't change.
    :param values: The new values by the names of their columns, for each :attr:`DatasetRow.source` to change.
    :raises OSError: If the file can't be opened.
    :raises ValueError: If the file isn't valid.
    """
    columns, table = _read_table(file)
    added = [name for name in dict.fromkeys(name for row in values.values() for name in row) if name not in columns]
    columns += added
    rows = []
    for *cells, number in table:
        cells += [''] * len(added)
        for name, value in values.get(_line_source(number), {}).items():
            cells[columns.index(name)] = value
        rows.append(cells)
    return Table(rows, headers=columns)


def _read_table(file: str | Path) -> tuple[list[str], Table]:
    """The names of the columns of a CSV file, and its rows, which have the number of their line as a last value."""
    # NB: Excel puts a byte-order mark at the start
    text = Path(file).read_text(encoding='utf-8-sig')
    if not text.startswith('#'):
        raise ValueError(f'The first line of {file} must have the names of the columns, and start with `#`')
    try:
        # NB: With the line break, a table never takes the text for the name of a file
        table = Table.from_csv(f'{text}\n', header_line=0, header_char='#', comment_char='#', line_column='__line__')
    except ValueError as e:
        raise ValueError(f'{file} is not valid: {e}') from e
    columns = [name.strip() for name in table.headers]
    columns.remove('__line__')
    return columns, table


def _line_source(number: int) -> str:
    """The :attr:`DatasetRow.source` of a line of a CSV file."""
    return f'line {number}'


def from_images(
    images: Iterable[str | Path], defaults: DatasetPaths | None = None, *, h5_path: str | None = None
) -> list[DatasetRow]:
    """
    A dataset for each image. Relative paths start at the raw data directory if there is one,
    otherwise at the current directory.

    :param images: Paths to any image of each sweep.
    :param defaults: The other paths of the datasets.
    :param h5_path: Path of the images within HDF5 master files.
    :raises ValueError: If the images aren't in the raw data directory.
    """
    rows, problems = [], []
    for image in map(str, images):
        relative_to_raw = defaults is not None and defaults.raw_data_dir is not None
        path = image if relative_to_raw else str(absolute_path(image, keep_posix=True))
        paths = DatasetPaths(first_image=path).with_defaults(defaults)
        try:
            rows.append(_checked_row(source=image, paths=paths, h5_path=h5_path))
        except ValueError as e:
            problems.append(f'{image}: {_message(e)}')
    if problems:
        raise ValueError(_list_problems('The images are not valid', problems))
    return rows


def from_nml_files(
    files: Iterable[str | Path], defaults: DatasetPaths | None = None, *, h5_path: str | None = None
) -> list[DatasetRow]:
    """
    A dataset for each namelist file of a workflow.

    :param files: Paths to the files.
    :param defaults: The paths of the datasets.
    :param h5_path: Path of the images within HDF5 master files.
    """
    paths = defaults if defaults is not None else DatasetPaths()
    return [DatasetRow(source=str(file), nml_file=Path(file), paths=paths, h5_path=h5_path) for file in files]


def group_rows(
    rows: Iterable[DatasetRow], options: Mapping[str, Any] | None = None, *, merge: bool = False
) -> list[AutoPROCRun]:
    """
    Turn datasets into runs: one for each group, and one for each dataset without a group. The
    options of a dataset win over the common ones, and its ``extra_params`` are added to them. A
    resolution limit without the other gets :data:`NO_LOW_RESOLUTION` or
    :data:`NO_HIGH_RESOLUTION` for it. Options that aren't given at all get their value in
    :data:`DEFAULTS`; the cutoff is off if there is a high resolution limit. The paths of MTZ and
    macro files become absolute.

    :param rows: The datasets.
    :param options: Options for all runs, by their names without nesting; ``None`` values are left out.
    :param merge: Process all datasets in a single run.
    :raises ValueError: If the options aren't valid, files are missing, or the datasets of a group
        have different options. The message has all problems.
    """
    rows = list(rows)
    if merge and any(row.group_id is not None for row in rows):
        raise ValueError('The datasets have a `group_id` already, so they cannot all be merged')
    common = {name: value for name, value in (options or {}).items() if value is not None}
    try:
        _with_files(_read_options(common))
    except ValueError as e:
        # Once, not for each dataset
        raise ValueError(f'The options are not valid: {_message(e)}') from e

    groups: dict[Any, list[DatasetRow]] = {}
    for i, row in enumerate(rows):
        key = 'all' if merge else (row.group_id,) if row.group_id is not None else i
        groups.setdefault(key, []).append(row)

    runs, problems = [], []
    for group in groups.values():
        own, conflicts = _merge_options(group)
        if conflicts:
            problems += [f'{_join_sources(group)}: {conflict}' for conflict in conflicts]
            continue
        extra_params = {**common.get('extra_params', {}), **own.get('extra_params', {})}
        merged = {**common, **own, **({'extra_params': extra_params} if extra_params else {})}
        try:
            runs.append(AutoPROCRun(rows=group, options=_with_defaults(_with_files(_read_options(merged)))))
        except ValueError as e:
            problems.append(f'{_join_sources(group)}: {_message(e)}')
    if problems:
        raise ValueError(_list_problems('The options are not valid', problems))
    return runs


def _merge_options(rows: list[DatasetRow]) -> tuple[dict[str, Any], list[str]]:
    """The options and the label of all rows of a group, and what is different between them."""
    given: dict[tuple[str, ...], dict[str, Any]] = {}  # by option, or keyword of `extra_params`: source and value
    for row in rows:
        values = {(name,): value for name, value in row.options.items() if name != 'extra_params'}
        values |= {('extra_params', name): value for name, value in row.options.get('extra_params', {}).items()}
        if row.label is not None:
            values['label',] = row.label
        for name, value in values.items():
            given.setdefault(name, {})[row.source] = value

    merged: dict[str, Any] = {}
    conflicts = []
    for name, values in given.items():
        first, *others = values.values()
        if any(value != first for value in others):
            described = ', '.join(f'{_as_text(value)} ({source})' for source, value in values.items())
            conflicts.append(f'the group has different values of `{".".join(name)}`: {described}')
        elif name[0] == 'extra_params':
            merged.setdefault('extra_params', {})[name[1]] = first
        elif name[0] != 'label':
            merged[name[0]] = first
    return merged, conflicts


def _checked_row(workflow: bool = False, **values: Any) -> DatasetRow:
    """
    A row whose paths and options are checked on their own, so that each problem is reported with
    its line.
    """
    row = DatasetRow(**values)
    if not workflow:
        row.paths.find_images()
    elif row.nml_file is None:
        raise ValueError('`nml_file` is empty')
    _read_options(row.options)
    return row


def _read_options(options: dict[str, Any]) -> AutoPROCOptions:
    """The options from their names without nesting, with both resolution limits or none."""
    options = dict(options)
    if 'resolution_low' in options or 'resolution_high' in options:
        options.setdefault('resolution_low', NO_LOW_RESOLUTION)
        options.setdefault('resolution_high', NO_HIGH_RESOLUTION)
    return AutoPROCOptions.from_flat(options)


def _read_value(name: str, value: str) -> str | list[str] | dict[str, str]:
    """The value of an option in a CSV file."""
    if name != 'extra_params' and name not in LIST_COLUMNS:
        return value
    items = [item.strip() for item in value.split(';') if item.strip()]
    if name != 'extra_params':
        return items
    try:
        return read_extra_params(items)
    except ValueError as e:
        raise ValueError(f'`extra_params`: {e}') from e


def read_extra_params(items: Iterable[str]) -> dict[str, str]:
    """
    Other parameters of autoPROC and their values, from ``parameter=value`` pairs.

    :raises ValueError: If one is not such a pair.
    """
    extra_params = {}
    for item in items:
        key, equals, value = item.partition('=')  # the value can have a `=` too
        if not equals or not key.strip():
            raise ValueError(f'Expected `parameter=value`, not {item!r}')
        extra_params[key.strip()] = value.strip()
    return extra_params


def _with_defaults(options: AutoPROCOptions) -> AutoPROCOptions:
    """The options with :data:`DEFAULTS` for those that aren't given."""
    if options.anomalous is None:
        options.anomalous = DEFAULTS['anomalous']
    # A macro for the cutoff counts as well. The default one would come after it, and win
    cutoffs = {cutoff.macro for cutoff in ResolutionCutoff}
    if options.resolution_cutoff_criterion is None and not cutoffs.intersection(options.macros):
        limited = options.resolution_high not in (None, NO_HIGH_RESOLUTION)
        # NB: Without either macro, autoPROC would choose a cutoff itself
        options.resolution_cutoff_criterion = (
            ResolutionCutoff.NONE if limited else DEFAULTS['resolution_cutoff_criterion']
        )
    return options


def _with_files(options: AutoPROCOptions) -> AutoPROCOptions:
    """
    The options with absolute paths, since autoPROC runs in another directory. A macro is a file if
    it has a slash or ends in ``.dat``, otherwise the name of a built-in one.

    :raises ValueError: If files don't exist.
    """
    missing = []

    def find(path: str | Path, what: str) -> Path:
        if '$' in str(path):  # a variable, which autoPROC replaces
            return Path(path)
        file = absolute_path(path)
        if not path_is_file(file):
            missing.append(f'{what} not found: {file}')
        return file

    if options.rfree_mtz is not None:
        options.rfree_mtz = find(options.rfree_mtz, 'MTZ file with R-free flags')
    if options.reference_mtz is not None:
        options.reference_mtz = find(options.reference_mtz, 'Reference MTZ file')
    options.macros = [
        find(macro, 'Macro file').as_posix() if re.search(r'[/\\]|\.dat$', macro) else macro for macro in options.macros
    ]
    if missing:
        raise ValueError('; '.join(missing))
    return options


def _with_missing_images(given: ImageSweep, found: ImageSweep) -> ImageSweep:
    """The images of a sweep that a namelist file gives, with those that are missing according to what was found."""
    first, last = given.first_image, given.last_image
    if first is None or last is None or found.first_image is None or found.last_image is None:
        return given  # HDF5 files whose images weren't counted
    # All that isn't there, cut to the images that are given
    gaps = [(first, found.first_image - 1), *(found.missing_images or []), (found.last_image + 1, last)]
    gaps = [(max(a, first), min(b, last)) for a, b in gaps]
    return given.model_copy(update={'missing_images': [(a, b) for a, b in gaps if a <= b]})


def _is_absolute(path: Path) -> bool:
    """Whether a path is absolute, here or on POSIX systems."""
    return path.is_absolute() or PurePosixPath(path.as_posix()).is_absolute()


def _relative(path: str) -> str:
    """A path within another one, which may be written with a slash or `./` at the start."""
    return re.sub(r'^(?:\.?[/\\]+)+', '', path)


def _as_text(value: Any) -> str:
    return ';'.join(map(str, value)) if isinstance(value, list) else str(value)


def _names(names: Iterable[str]) -> str:
    return ', '.join(f'`{name}`' for name in names)


def _join_sources(rows: list[DatasetRow]) -> str:
    return ', '.join(row.source for row in rows)


def _message(error: ValueError) -> str:
    """An error on a single line, with options by their names without nesting."""
    if not isinstance(error, OptionsValidationError):
        return str(error)
    messages = []
    for item in error.errors:
        name = item['loc'].partition('.')[2].replace('.', '_')
        message = item['msg'].removeprefix('Value error, ')
        messages.append(f'`{name}`: {message}, not {_as_text(item["input"])!r}' if name else message)
    return '; '.join(messages)


def _list_problems(title: str, problems: list[str]) -> str:
    return '\n'.join([f'{title}:', *(f'  {problem}' for problem in problems)])
