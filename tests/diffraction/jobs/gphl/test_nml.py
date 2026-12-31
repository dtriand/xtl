from pathlib import Path

import f90nml
import pytest

from xtl.diffraction.jobs.gphl.nml import WorkflowSweep, read_workflow_sweeps, write_replaced_nml

from .test_autoproc_reference import NML

SWEEP = """\
&SIMCAL_SWEEP_LIST
BEAM_SETTING_ID='beam-{beam}'
N_FRAMES=10
IMAGE_NO=11
NAME_TEMPLATE='/raw/xtal_{beam}_????.cbf'
/
"""

BEAM = """\
&SIMCAL_BEAM_SETTING_LIST
ID='beam-{beam}'
LAMBDA={wavelength}
/
"""


@pytest.fixture
def read(tmp_path):
    def read(text: str) -> list[WorkflowSweep]:
        file = tmp_path / 'stratcal_gen.nml'
        file.write_text(text)
        return read_workflow_sweeps(file)

    return read


def test_two_sweeps(read):
    first, second = read(NML.replace('{raw}', '/raw'))
    assert first.to_dict() == {
        'sweep_id': 1,
        'images': {
            'directory': Path('/raw'),
            'template': 'xtal_1_#####.cbf.gz',
            'first_image': 1,
            'last_image': 5,
            'missing_images': None,
        },
        'exposure': 0.5,
        'scan_axis': 3,
        'start_angle': 0.0,
        'oscillation_angle': 0.5,
        'kappa_angle': 10.0,
        'phi_angle': 20.0,
        'translations': [0.1, 0.2, -0.3],
        'wavelength': 1.25,
        'detector_distance': 200.0,
    }
    assert first.images.first_image_path == Path('/raw/xtal_1_00001.cbf.gz')
    # Its own goniostat, but the beam and the detector of the first
    assert (second.sweep_id, second.start_angle, second.kappa_angle) == (2, -90.0, 30.0)
    assert (second.wavelength, second.detector_distance) == (1.25, 200.0)
    assert WorkflowSweep.model_validate_json(second.model_dump_json()) == second


def test_one_sweep_without_settings(read):
    (sweep,) = read(SWEEP.format(beam=1).replace("BEAM_SETTING_ID='beam-1'\n", ''))
    assert (sweep.images.first_image, sweep.images.last_image) == (11, 20)
    assert sweep.images.first_image_path == Path('/raw/xtal_1_0011.cbf')
    assert sweep.wavelength is None and sweep.kappa_angle is None and sweep.translations is None


def test_two_beams(read):
    beams = BEAM.format(beam=1, wavelength=1.0) + BEAM.format(beam=2, wavelength=2.0)
    sweeps = read(beams + SWEEP.format(beam=2) + SWEEP.format(beam=1))
    assert [sweep.wavelength for sweep in sweeps] == [2.0, 1.0]


def test_errors(read, tmp_path):
    with pytest.raises(ValueError, match='has no sweeps'):
        read(BEAM.format(beam=1, wavelength=1.0))
    with pytest.raises(ValueError, match='Sweep 1 of .* has no N_FRAMES'):
        read(SWEEP.format(beam=1).replace('N_FRAMES=10\n', ''))
    with pytest.raises(FileNotFoundError):
        read_workflow_sweeps(tmp_path / 'missing.nml')


def test_missing_settings(read):
    beam = BEAM.format(beam=1, wavelength=1.0)
    with pytest.raises(ValueError, match="Sweep 2 of .* needs BEAM_SETTING_ID 'beam-2', which is not in the file"):
        read(beam + SWEEP.format(beam=1) + SWEEP.format(beam=2))
    # Named by the settings of the first sweep
    with pytest.raises(ValueError, match="Sweep 1 of .* needs GONIOSTAT_SETTING_ID 'gonio-3'"):
        read(NML.replace("GONIOSTAT_SETTING_ID='gonio-1'", "GONIOSTAT_SETTING_ID='gonio-3'"))


def test_replace_directory(tmp_path):
    file = tmp_path / 'stratcal_gen.nml'
    text = NML.replace('{raw}', '/sync/raw/visit')
    file.write_text(text)
    before = read_workflow_sweeps(file)
    # A long path isn't split over several lines
    new = f'/home/{"long_name/" * 20}raw'
    after = read_workflow_sweeps(file, ('/sync/raw/', new))
    assert [sweep.images.directory for sweep in after] == [Path(f'{new}/visit')] * 2
    assert file.read_text() == text

    copy = tmp_path / 'copy.nml'
    write_replaced_nml(file, copy, ('/sync/raw/', new))
    assert read_workflow_sweeps(copy) == after
    assert f"NAME_TEMPLATE = '{new}/visit/xtal_1_?????.cbf.gz'\n" in copy.read_text()
    assert b'\r' not in copy.read_bytes()
    # Nothing else changes, also not what isn't about sweeps
    write_replaced_nml(copy, tmp_path / 'back.nml', (new, '/sync/raw'))
    assert f90nml.read(tmp_path / 'back.nml') == f90nml.read(file)
    assert read_workflow_sweeps(tmp_path / 'back.nml') == before
    with pytest.raises(FileExistsError):
        write_replaced_nml(file, copy, ('/sync/raw', new))


def test_replace_directory_of_one_sweep(tmp_path):
    file = tmp_path / 'stratcal_gen.nml'
    file.write_text(SWEEP.format(beam=1).replace("BEAM_SETTING_ID='beam-1'\n", ''))
    write_replaced_nml(file, tmp_path / 'copy.nml', ('/raw', '/new'))
    (sweep,) = read_workflow_sweeps(tmp_path / 'copy.nml')
    assert sweep.images.first_image_path == Path('/new/xtal_1_0011.cbf')


@pytest.mark.parametrize('old', ['/sync', '/raw2', '/ra', 'raw'])
def test_replace_another_directory(tmp_path, old):
    """Only whole names from the start of the path count."""
    file = tmp_path / 'stratcal_gen.nml'
    file.write_text(NML.replace('{raw}', '/raw'))
    with pytest.raises(ValueError, match=f'images of sweep 1 of .* are not in {old}: /raw/xtal_1'):
        read_workflow_sweeps(file, (old, '/new'))
    with pytest.raises(ValueError, match='are not in'):
        write_replaced_nml(file, tmp_path / 'copy.nml', (old, '/new'))
    assert not (tmp_path / 'copy.nml').exists()


def test_system_errors_are_kept(monkeypatch):
    def refuse(*args, **kwargs):
        raise PermissionError('no access')

    monkeypatch.setattr('xtl.diffraction.jobs.gphl.nml.f90nml.read', refuse)
    with pytest.raises(PermissionError, match='no access'):
        read_workflow_sweeps('stratcal_gen.nml')
