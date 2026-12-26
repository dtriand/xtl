"""
What is kept of autoPROC's output: the files copied to the run directory, and
``xtl_autoPROC.json``. The output is synthetic: the few lines that are read of each file,
with made-up values.

Only :func:`collect` knows the classes that collect the results.
"""

import json
from pathlib import Path

import pytest

from xtl.diffraction.automate.autoproc_utils import AutoPROCJobResults
from xtl.diffraction.images.datasets import DiffractionDataset

# NB: Not valid XML, as it has no root element
IMGINFO = """<?xml version="1.0"?>
<item><id></id><value></value></item>
<item><id>date</id><value>2 Jan 2020 03:04:05.500</value></item>
<item><id>exposure time</id><unit>seconds</unit><value>0.5</value></item>
<item><id>distance</id><unit>mm</unit><value>250.000</value></item>
<item><id>wavelength</id><unit>A</unit><value>1.25</value></item>
<item><id>Phi-angle</id><unit>degree</unit><value>1.0</value></item>
<item><id>Omega-angle (start, end)</id><unit>degree</unit><value>10.0 10.5</value></item>
<item><id>Oscillation-angle in Omega</id><unit>degree</unit><value>0.5</value></item>
<item><id>Kappa-angle</id><unit>degree</unit><value>2.0</value></item>
<item><id>2-Theta angle</id><unit>degree</unit><value>3.0</value></item>
<item><id>Beam centre in X</id><unit>pixel</unit><value>100.5</value></item>
<item><id>Beam centre in Y</id><unit>pixel</unit><value>200.5</value></item>
<item><id>Number of images in sweep</id><value>5 (1 - 5)</value></item>
<imginfo>
</imginfo>
"""

IMGINFO_DATA = {
    'collection_time': '2020-01-02T03:04:05.500000',
    'exposure_time': 0.5,
    'detector_distance': 0.25,
    'wavelength': 1.25,
    'phi_angle': 1.0,
    'omega_angle_start': 10.0,
    'omega_angle_end': 10.5,
    'omega_angle_step': 0.5,
    'kappa_angle': 2.0,
    'two_theta_angle': 3.0,
    'beam_center_x': 100.5,
    'beam_center_y': 200.5,
    'no_images': 5,
    'image_first': 1,
    'image_last': 5,
}

# Tag in the XML files, key in the JSON file, value for the overall shell
STATISTICS = [
    ('resolutionLimitLow', 'resolution_low', 50.0),
    ('resolutionLimitHigh', 'resolution_high', 2.0),
    ('rMerge', 'r_merge', 0.1),
    ('rMeasWithinIPlusIMinus', 'r_meas_within_i_plus_minus', 0.2),
    ('rMeasAllIPlusIMinus', 'r_meas_all_i_plus_i_minus', 0.3),
    ('rPimWithinIPlusIMinus', 'r_pim_within_i_plus_minus', 0.4),
    ('rPimAllIPlusIMinus', 'r_pim_all_i_plus_i_minus', 0.5),
    ('nTotalObservations', 'no_observations', 1000),
    ('nTotalUniqueObservations', 'no_observations_unique', 100),
    ('meanIOverSigI', 'i_over_sigma_mean', 15.0),
    ('completeness', 'completeness', 99.0),
    ('multiplicity', 'multiplicity', 10.0),
    ('ccHalf', 'cc_half', 0.999),
    ('anomalousCompleteness', 'anomalous_completeness', 98.0),
    ('anomalousMultiplicity', 'anomalous_multiplicity', 5.0),
    ('ccAnomalous', 'anomalous_cc', -0.1),
    ('DanoOverSigDano', 'dano_over_sigma_dano', 0.8),
]
SHELLS = {'overall': 0, 'inner': 1, 'outer': 2}  # added to each value

CELL = [50.0, 60.0, 70.0, 90.0, 100.0, 90.0]

REFLECTIONS_DATA = {
    'processing_time': '2020-01-03T04:05:06',
    'space_group': 'P1211',
    'unit_cell': CELL,
    'wavelength': 1.25,
    'statistics': {shell: {key: value + n for _, key, value in STATISTICS} for shell, n in SHELLS.items()},
}

AXES = [[1.0, 0.0, 0.0], [0.0, 0.8, 0.6], [0.0, -0.6, 0.8]]
LIMITS = [2.1, 2.2, 2.3]

CORRECT_LP = """
 ***** CORRECT ***** (VERSION Jan  2, 2020  BUILT=20200103)   4-Jan-2020

 INPUT PARAMETER VALUES
 ----------------------
 SPACE_GROUP_NUMBER=    4 as used in the INTEGRATE step
 UNIT_CELL_CONSTANTS=    50.000    60.000    70.000  90.000 100.000  90.000 as used by INTEGRATE
 FRIEDEL'S_LAW=TRUE
 NAME_TEMPLATE_OF_DATA_FRAMES=Images/xtal_1_????.cbf GENERIC
 DATA_RANGE=       1       5
 ROTATION_AXIS=  0.000000 -1.000000  0.000000
 OSCILLATION_RANGE=  0.500000
 X-RAY_WAVELENGTH=  1.250000
 FRACTION_OF_POLARIZATION=   0.500
 DETECTOR=EIGER
 NX=  1000  NY=  1100    QX=  0.075000  QY=  0.080000
 ORGX=    500.50  ORGY=    550.50
 DETECTOR_DISTANCE=   250.000
 BEAM_DIVERGENCE_E.S.D.=   0.030
 REFLECTING_RANGE_E.S.D.=   0.200
 MAXIMUM_ERROR_OF_SPOT_POSITION=   3.0
 MAXIMUM_ERROR_OF_SPINDLE_POSITION=   2.0

 SPACE_GROUP_NUMBER=    1 (the parameters above are given again further down)
 UNIT_CELL_CONSTANTS=     1.00     1.00     1.00  90.000  90.000  90.000

 ******************************************************************************
  REFINEMENT OF DIFFRACTION PARAMETERS USING ALL IMAGES
 ******************************************************************************

 REFINED VALUES OF DIFFRACTION PARAMETERS DERIVED FROM     900 INDEXED SPOTS
 STANDARD DEVIATION OF SPOT    POSITION (PIXELS)     1.10
 STANDARD DEVIATION OF SPINDLE POSITION (DEGREES)     0.12
 SPACE GROUP NUMBER      4
 UNIT CELL PARAMETERS     50.010    60.010    70.010  90.000 100.010  90.000
 E.S.D. OF CELL PARAMETERS  1.0E-01 2.0E-01 3.0E-01 0.0E+00 4.0E-02 0.0E+00
 CRYSTAL MOSAICITY (DEGREES)     0.250
 DETECTOR COORDINATES (PIXELS) OF DIRECT BEAM     501.50    551.50
 CRYSTAL TO DETECTOR DISTANCE (mm)     250.50
 THE DATA COLLECTION STATISTICS REPORTED BELOW ASSUMES:
 SPACE_GROUP_NUMBER=    1
 UNIT_CELL_CONSTANTS=     1.00     1.00     1.00  90.000  90.000  90.000

     a        b          ISa
 1.500E+00  2.500E-04   30.50

"""

CORRECT_DATA = {
    'xds': {'version': '2020-01-02', 'build': '20200103'},
    'input_params': {
        'space_group_number': 4,
        'unit_cell': CELL,
        'friedels_law': True,
        'image_template': 'Images/xtal_1_????.cbf',
        'data_range': [1, 5],
        'rotation_axis': [0.0, -1.0, 0.0],
        'oscillation_angle': 0.5,
        'wavelength': 1.25,
        'polarization_fraction': 0.5,
        'detector': 'EIGER',
        'no_pixels_x': 1000,
        'no_pixels_y': 1100,
        'pixel_size_x': 0.075,
        'pixel_size_y': 0.08,
        'beam_center_x': 500.5,
        'beam_center_y': 550.5,
        'detector_distance': 250.0,
        'beam_divergence_esd': 0.03,
        'reflecting_range_esd': 0.2,
        'spot_position_error_max': 3.0,
        'spindle_position_error_max': 2.0,
    },
    'refined_params': {
        'indexed_spots': 900,
        'deviation_spot_position': 1.1,
        'deviation_spindle_position': 0.12,
        'space_group_number': 4,
        'unit_cell': [50.01, 60.01, 70.01, 90.0, 100.01, 90.0],
        'unit_cell_esd': [0.1, 0.2, 0.3, 0.0, 0.04, 0.0],
        'mosaicity': 0.25,
        'beam_center_x': 501.5,
        'beam_center_y': 551.5,
        'detector_distance': 250.5,
    },
    'isa': {'value': 30.5, 'params': [1.5, 0.00025]},
}


def reflections_xml(staraniso: bool = False) -> str:
    """``truncate-unique.xml``, or ``staraniso_alldata-unique.xml``."""
    names = ('a', 'b', 'c', 'alpha', 'beta', 'gamma')
    cell = ''.join(f'<refinedCell_{name}>{value}</refinedCell_{name}>' for name, value in zip(names, CELL))
    ellipsoid = ''
    if staraniso:
        for i, (axis, limit) in enumerate(zip(AXES, LIMITS), start=1):
            for j, value in enumerate(axis, start=1):
                ellipsoid += f'<resolutionEllipsoidAxis{i}{j}>{value}</resolutionEllipsoidAxis{i}{j}>'
            ellipsoid += f'<resolutionEllipsoidValue{i}>{limit}</resolutionEllipsoidValue{i}>'
    statistics = ''
    for shell, n in SHELLS.items():
        # Numbers below 1 have no leading zero
        values = ''.join(f'<{tag}>{str(value + n).removeprefix("0")}</{tag}>' for tag, _, value in STATISTICS)
        if staraniso:  # not read
            values = f'<completenessSpherical>1.0</completenessSpherical>{values}'
            values += '<anomalousCompletenessSpherical>1.0</anomalousCompletenessSpherical>'
        name = shell if shell == 'overall' else f'{shell}Shell'
        statistics += (
            '<AutoProcScalingStatistics>'
            f'<scalingStatisticsType>{name}</scalingStatisticsType>{values}'
            '</AutoProcScalingStatistics>'
        )
    return (
        '<?xml version="1.0"?><AutoProcContainer>'
        f'<AutoProc><spaceGroup>P 1 21 1</spaceGroup><wavelength>1.25</wavelength>{cell}</AutoProc>'
        '<AutoProcScalingContainer>'
        f'<AutoProcScaling><recordTimeStamp>2020-01-03 04:05:06</recordTimeStamp>{ellipsoid}</AutoProcScaling>'
        f'{statistics}</AutoProcScalingContainer></AutoProcContainer>'
    )


class Run:
    """A run directory with the output of autoPROC for the sweeps ``ids``."""

    def __init__(self, root: Path, ids: list[str]):
        self.root = root
        self.ids = ids
        self.directory = root / 'processed' / 'xtal' / 'autoproc_run01'
        self.autoproc = self.directory / 'autoproc'
        self.images = [root / 'raw' / 'xtal' / f'xtal_{i}_0001.cbf' for i in range(1, len(ids) + 1)]
        self.write()

    def write(self):
        self.autoproc.mkdir(parents=True)
        self.images[0].parent.mkdir(parents=True)
        for image in self.images:
            image.touch()
        for name in ('report.pdf', 'report_staraniso.pdf', 'truncate-unique.mtz', 'staraniso_alldata-unique.mtz'):
            (self.autoproc / name).write_text(name)
        (self.autoproc / 'truncate-unique.xml').write_text(reflections_xml())
        (self.autoproc / 'staraniso_alldata-unique.xml').write_text(reflections_xml(staraniso=True))
        (self.autoproc / 'summary.html').write_text(
            f'<img src="gphl_logo.png" width="200"><a href="{self.autoproc}/plot.png">plot</a>'
        )
        for id_ in self.ids:
            (self.autoproc / f'{id_}.dat').write_text(id_)
            # A run with one sweep has these files next to the others
            sweep = self.autoproc if len(self.ids) == 1 else self.autoproc / id_
            sweep.mkdir(exist_ok=True)
            (sweep / 'imginfo.xml').write_text(IMGINFO)
            (sweep / 'CORRECT.LP').write_text(CORRECT_LP)

    def copied(self) -> set[str]:
        return {path.name for path in self.directory.iterdir() if path.is_file()}

    def expected_file(self, name: str) -> dict:
        """The part of the JSON file about a file that was read."""
        return {
            '_file': (self.autoproc / name).as_uri(),
            '_file_exists': True,
            '_is_parsed': True,
            '_is_processed': True,
        }

    def expected_datasets(self) -> list[dict]:
        return [
            {
                'dataset_name': image.name.removesuffix('_0001.cbf'),
                'raw_data_dir': (self.root / 'raw').as_uri(),
                'dataset_dir': 'xtal',
                'first_image': image.as_uri(),
                'processed_data_dir': (self.root / 'processed').as_uri(),
                'output_dir': 'xtal',
                'autoproc_id': id_,
            }
            for image, id_ in zip(self.images, self.ids)
        ]


def collect(run: Run, prefix: str | None = None) -> bool:
    """Collect the results in the run directory; whether autoPROC succeeded."""
    sweeps = []
    for image, id_ in zip(run.images, run.ids):
        sweep = DiffractionDataset.from_image(image, processed_data_dir=run.root / 'processed')
        sweep.autoproc_id = id_
        sweeps.append(sweep)
    results = AutoPROCJobResults(job_dir=run.autoproc, datasets=sweeps)
    results.copy_files(dest_dir=run.directory, prefixes=[prefix] if prefix else None)
    if results.success:
        results.parse_logs()
        results.save_json(run.directory)
    return results.success


class TestResults:
    def test_one_sweep(self, tmp_path):
        run = Run(tmp_path, ['test'])
        assert collect(run)
        assert run.copied() == {
            'summary.html',
            'summary_updated.html',
            'test.dat',
            'report.pdf',
            'report_staraniso.pdf',
            'truncate-unique.mtz',
            'staraniso_alldata-unique.mtz',
            'xtl_autoPROC.json',
        }
        assert json.loads((run.directory / 'xtl_autoPROC.json').read_text()) == {
            'success': True,
            'all_logs_processed': True,
            'datasets': run.expected_datasets(),
            'autoproc.imginfo': run.expected_file('imginfo.xml') | IMGINFO_DATA,
            'autoproc.truncate': run.expected_file('truncate-unique.xml') | REFLECTIONS_DATA,
            'autoproc.staraniso': run.expected_file('staraniso_alldata-unique.xml')
            | REFLECTIONS_DATA
            | {'resolution_ellipsoid_axes': AXES, 'resolution_limits': LIMITS},
            'xds.correct': run.expected_file('CORRECT.LP') | CORRECT_DATA,
        }

    def test_two_sweeps(self, tmp_path):
        ids = ['tests01', 'tests02']
        run = Run(tmp_path, ids)
        assert collect(run)
        assert {'tests01.dat', 'tests02.dat'} < run.copied()
        data = json.loads((run.directory / 'xtl_autoPROC.json').read_text())
        assert data['datasets'] == run.expected_datasets()
        # What is known per sweep is stored under its ID
        assert data['autoproc.imginfo'] == {id_: run.expected_file(f'{id_}/imginfo.xml') | IMGINFO_DATA for id_ in ids}
        assert data['xds.correct'] == {id_: run.expected_file(f'{id_}/CORRECT.LP') | CORRECT_DATA for id_ in ids}
        assert data['autoproc.truncate'] == run.expected_file('truncate-unique.xml') | REFLECTIONS_DATA

    def test_mtz_prefix(self, tmp_path):
        run = Run(tmp_path, ['test'])
        collect(run, prefix='dataset')
        mtz = {name for name in run.copied() if name.endswith('.mtz')}
        assert mtz == {'dataset_truncate-unique.mtz', 'dataset_staraniso_alldata-unique.mtz'}

    def test_summary_links(self, tmp_path):
        run = Run(tmp_path, ['test'])
        collect(run)
        summary = (run.directory / 'summary_updated.html').read_text()
        assert summary == '<img src="autoproc/gphl_logo.png" width="200"><a href="autoproc/plot.png">plot</a>'

    @pytest.mark.filterwarnings('ignore:File not found, not copied')
    def test_failed_run(self, tmp_path):
        run = Run(tmp_path, ['test'])
        (run.autoproc / 'staraniso_alldata-unique.mtz').unlink()
        assert not collect(run)
        assert 'summary.html' in run.copied()
        assert 'xtl_autoPROC.json' not in run.copied()
