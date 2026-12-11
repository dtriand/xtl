import gemmi
import pytest

from xtl.deposition.models.structure import AtomESD, AtomKey, Structure
from xtl_core.options import OptionsValidationError

# A glycine, an alanine with an insertion code, and a serine side chain in two conformations
PDB = """\
CRYST1   10.000   20.000   30.000  90.00  90.00  90.00 P 21 21 21    4
ATOM      1  N   GLY A   1       1.000   2.000   3.000  1.00 10.00           N
ATOM      2  CA  ALA A   2A      1.500   2.500   3.500  1.00 11.00           C
ATOM      3  OG ASER A   3       2.000   3.000   4.000  0.60 12.00           O
ATOM      4  OG BSER A   3       2.400   3.400   4.400  0.40 13.00           O
END
"""

N = AtomKey('A', 1, '', 'N')
CA = AtomKey('A', 2, 'A', 'CA')
OG_A = AtomKey('A', 3, '', 'OG', 'A')
OG_B = AtomKey('A', 3, '', 'OG', 'B')


@pytest.fixture
def atoms() -> gemmi.Structure:
    st = gemmi.read_pdb_string('\n'.join(line.ljust(80) for line in PDB.splitlines()))
    st.setup_entities()
    return st


def esd(x: float = 0.01) -> AtomESD:
    return AtomESD(xyz=(x, x, x))


class TestAtomKey:
    def test_default_altloc(self):
        assert AtomKey('A', 1, '', 'N') == ('A', 1, '', 'N', '')

    def test_of(self, atoms):
        keys = [AtomKey.of(ch, res, at) for ch in atoms[0] for res in ch for at in res]
        assert keys == [N, CA, OG_A, OG_B]


class TestAtomESD:
    def test_optional(self):
        e = AtomESD(xyz=(0.01, 0.02, 0.03))
        assert (e.b_iso, e.occupancy) == (None, None)

    def test_negative(self):
        with pytest.raises(OptionsValidationError):
            AtomESD(xyz=(0.01, -0.02, 0.03))

    def test_negative_b(self):
        with pytest.raises(OptionsValidationError):
            AtomESD(xyz=(0.01, 0.02, 0.03), b_iso=-1.0)

    def test_frozen(self):
        with pytest.raises(ValueError):
            esd().b_iso = 1.0  # pyright: ignore[reportAttributeAccessIssue]


class TestStructure:
    def test_no_esds(self, atoms):
        assert Structure(atoms=atoms).esds == {}

    def test_esds(self, atoms):
        s = Structure(atoms=atoms, esds={N: esd(0.01), OG_B: esd(0.02)})
        assert s.esd(OG_B) == esd(0.02)
        assert s.esd(OG_A) is None

    def test_esds_from_tuples(self, atoms):
        # Keys given as plain tuples, e.g. from a reader, become AtomKeys
        s = Structure(atoms=atoms, esds={('A', 2, 'A', 'CA', ''): esd()})  # pyright: ignore[reportArgumentType]
        assert list(s.esds) == [CA]
        assert isinstance(next(iter(s.esds)), AtomKey)

    def test_unknown_atom(self, atoms):
        with pytest.raises(OptionsValidationError, match=r'1 atom\(s\) not in the structure: B/7/OXT'):
            Structure(atoms=atoms, esds={N: esd(), AtomKey('B', 7, '', 'OXT'): esd()})

    def test_altloc_must_match(self, atoms):
        # The serine has conformations A and B, not none
        with pytest.raises(OptionsValidationError, match='A/3/OG'):
            Structure(atoms=atoms, esds={AtomKey('A', 3, '', 'OG'): esd()})

    def test_no_model(self):
        with pytest.raises(OptionsValidationError, match='without a model'):
            Structure(atoms=gemmi.Structure(), esds={N: esd()})

    def test_keys(self, atoms):
        assert Structure(atoms=atoms).keys() == [N, CA, OG_A, OG_B]

    def test_cell_and_space_group(self, atoms):
        s = Structure(atoms=atoms)
        assert s.unit_cell.parameters == pytest.approx((10, 20, 30, 90, 90, 90))
        assert s.space_group is not None and s.space_group.hm == 'P 21 21 21'

    def test_not_copied(self, atoms):
        assert Structure(atoms=atoms).atoms is atoms

    def test_frozen(self, atoms):
        with pytest.raises(ValueError):
            Structure(atoms=atoms).esds = {}  # pyright: ignore[reportAttributeAccessIssue]

    def test_unknown_field(self, atoms):
        with pytest.raises(OptionsValidationError):
            Structure(atoms=atoms, sequences=[])  # pyright: ignore[reportCallIssue]
