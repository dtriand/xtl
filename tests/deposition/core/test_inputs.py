from pathlib import Path
from typing import ClassVar

import pytest

from xtl.deposition.core.inputs import InputRole, SourceError, flag, map_inputs
from xtl_core.options import OptionsValidationError


class Refinement:
    """A source of three files, told apart by their suffix; the ENT is optional."""

    name: ClassVar[str] = 'refinement'
    inputs: ClassVar[dict[str, InputRole]] = {
        'pdcif': InputRole(description='The pdCIF'),
        'lst': InputRole(description='The listing'),
        'ent': InputRole(description='The PDB file', required=False),
    }

    @classmethod
    def identify(cls, path: Path) -> str | None:
        return {'.cif': 'pdcif', '.lst': 'lst', '.ent': 'ent', '.bad': 'nonsense'}.get(path.suffix.lower())


@pytest.fixture
def run(tmp_path) -> Path:
    for name in ('a.cif', 'a.lst', 'a.ent', 'b.cif', 'notes.txt', 'odd.bad'):
        (tmp_path / name).write_text('', encoding='utf-8')
    return tmp_path


def mapped(**inputs: Path) -> dict[str, Path]:
    return inputs


class TestInputRole:
    def test_required_by_default(self):
        assert InputRole(description='The pdCIF').required

    def test_description(self):
        with pytest.raises(OptionsValidationError):
            InputRole(description='')


class TestFlag:
    def test_flag(self):
        assert (flag('pdcif'), flag('raw_data')) == ('--pdcif', '--raw-data')


class TestMapInputs:
    def test_files(self, run):
        # init pdb.mx gsas a.cif a.lst a.ent
        inputs = map_inputs(Refinement, [run / 'a.cif', run / 'a.lst', run / 'a.ent'])
        assert inputs == mapped(pdcif=run / 'a.cif', lst=run / 'a.lst', ent=run / 'a.ent')

    def test_flags(self, run):
        # init pdb.mx gsas --pdcif a.cif --lst a.lst --ent a.ent
        given = {'pdcif': run / 'a.cif', 'lst': run / 'a.lst', 'ent': run / 'a.ent'}
        assert map_inputs(Refinement, given=given) == given

    def test_mixed(self, run):
        inputs = map_inputs(Refinement, [run / 'a.cif', run / 'a.lst'], {'ent': run / 'a.ent'})
        assert inputs == mapped(pdcif=run / 'a.cif', lst=run / 'a.lst', ent=run / 'a.ent')

    def test_order_of_roles(self, run):
        assert list(map_inputs(Refinement, [run / 'a.ent', run / 'a.lst', run / 'a.cif'])) == ['pdcif', 'lst', 'ent']

    def test_optional_left_out(self, run):
        assert map_inputs(Refinement, [run / 'a.cif', run / 'a.lst']) == mapped(pdcif=run / 'a.cif', lst=run / 'a.lst')

    def test_flag_settles_ambiguity(self, run):
        inputs = map_inputs(Refinement, [run / 'a.lst'], {'pdcif': run / 'b.cif'})
        assert inputs['pdcif'] == run / 'b.cif'

    def test_same_file_twice(self, run):
        # A file given both ways is no conflict
        assert (
            map_inputs(Refinement, [run / 'a.cif', run / 'a.lst'], {'pdcif': run / 'a.cif'})['pdcif'] == run / 'a.cif'
        )

    def test_missing(self, run):
        with pytest.raises(
            SourceError, match=r"missing input\(s\) of source 'refinement': lst \(The listing\): name it with --lst"
        ):
            map_inputs(Refinement, [run / 'a.cif'])

    def test_ambiguous(self, run):
        with pytest.raises(
            SourceError, match=r'several files could be the pdcif: .*a\.cif, .*b\.cif; name one with --pdcif'
        ):
            map_inputs(Refinement, [run / 'a.cif', run / 'b.cif', run / 'a.lst'])

    def test_unrecognised(self, run):
        with pytest.raises(
            SourceError, match=r"notes\.txt isn't an input of source 'refinement', which reads pdcif, lst, ent"
        ):
            map_inputs(Refinement, [run / 'a.cif', run / 'a.lst', run / 'notes.txt'])

    def test_conflicts_with_flag(self, run):
        with pytest.raises(SourceError, match=r'b\.cif looks like the pdcif, which --pdcif names already'):
            map_inputs(Refinement, [run / 'b.cif', run / 'a.lst'], {'pdcif': run / 'a.cif'})

    def test_no_such_file(self, run):
        with pytest.raises(SourceError, match='no such file'):
            map_inputs(Refinement, [run / 'c.cif', run / 'a.lst'])

    def test_no_such_flagged_file(self, run):
        with pytest.raises(SourceError, match='--lst .*c.lst: no such file'):
            map_inputs(Refinement, [run / 'a.cif'], {'lst': run / 'c.lst'})

    def test_unknown_role(self, run):
        with pytest.raises(SourceError, match='no input\\(s\\) raw; it reads pdcif, lst, ent'):
            map_inputs(Refinement, [run / 'a.cif', run / 'a.lst'], {'raw': run / 'a.ent'})

    def test_role_from_identify_unknown(self, run):
        # A source bug: identify() gives a role it doesn't declare
        with pytest.raises(SourceError, match="took .*odd.bad for 'nonsense'"):
            map_inputs(Refinement, [run / 'odd.bad'])

    def test_directory(self, run):
        with pytest.raises(SourceError, match='no such file'):
            map_inputs(Refinement, [run])
