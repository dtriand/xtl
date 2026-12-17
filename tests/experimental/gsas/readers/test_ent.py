import gemmi
import pytest

from xtl.experimental.gsas.readers.ent import (
    GSASEnt,
    GSASRestraintRMS,
    _read_remark250,
    _read_sigatm,
    atom_key,
    read_ent,
    read_ent_string,
)

# A synthetic ENT laid out as GSAS2PDB writes one: REMARK 250 with the restraint table, SEQRES, and SIGATM after
# each atom. Alanine 2A has an insertion code and no SIGATM; the water's SIGATM is all zeros (not refined).
ENT = """\
HEADER    SYNTHETIC                               01-JAN-26   XXXX
REMARK 250
REMARK 250 REFINEMENT.
REMARK 250   PROGRAM     : GSAS
REMARK 250   NUMBER OF LEAST-SQUARES PARAMETERS      : 424
REMARK 250   RESTRAINTS RMS DEVIATIONS (NUMBER)
REMARK 250   INTERATOMIC DISTANCES              (A) :0.014   506
REMARK 250   BOND ANGLES                      (DEG) : 1.07   702
CRYST1   10.000   20.000   30.000  90.00  90.00  90.00 P 21 21 21    4
SEQRES   1 A   14  GLY ALA SER THR VAL LEU ILE MET PHE TRP PRO GLU GLN
SEQRES   2 A   14  LYS
ATOM      1  N   GLY A   1       1.000   2.000   3.000  1.00 10.00           N
SIGATM    1  N   GLY A   1       0.014   0.010   0.007  0.00  0.00           N
ATOM      2  CA  ALA A   2A      1.500   2.500   3.500  1.00 11.00           C
TER       3      ALA A   2A
HETATM    4  O   HOH W 101       5.000   6.000   7.000  1.00 20.00           O
SIGATM    4  O   HOH W 101       0.000   0.000   0.000  0.00  0.00           O
END
"""


def xyz(pos: gemmi.Position) -> tuple[float, float, float]:
    return pos.x, pos.y, pos.z


@pytest.fixture
def ent() -> GSASEnt:
    return read_ent_string(ENT)


# Two conformations of a serine side chain, each with its own SIGATM
ALTERNATES = """\
CRYST1   10.000   20.000   30.000  90.00  90.00  90.00 P 1           1
ATOM      1  OG ASER A   3       1.000   2.000   3.000  0.60 10.00           O
SIGATM    1  OG ASER A   3       0.010   0.011   0.012  0.00  0.00           O
ATOM      2  OG BSER A   3       1.400   2.400   3.400  0.40 12.00           O
SIGATM    2  OG BSER A   3       0.020   0.021   0.022  0.00  0.00           O
END
"""


class TestReadEntString:
    def test_structure(self, ent):
        assert [ch.name for ch in ent.structure[0]] == ['A', 'W']
        assert ent.structure[0]['A'][1].seqid == gemmi.SeqId(2, 'A')
        assert ent.structure.cell.parameters == pytest.approx((10, 20, 30, 90, 90, 90))

    def test_sequence(self, ent):
        polymer = ent.structure.get_entity_of(ent.structure[0]['A'].get_polymer())
        assert len(polymer.full_sequence) == 14
        assert polymer.full_sequence[-1] == 'LYS'

    def test_sigatm(self, ent):
        assert set(ent.sigatm) == {('A', 1, '', 'N', ''), ('W', 101, '', 'O', '')}

    def test_remark250(self, ent):
        assert ent.remark250['NUMBER OF LEAST-SQUARES PARAMETERS'] == '424'
        assert [r.label for r in ent.restraints] == ['INTERATOMIC DISTANCES', 'BOND ANGLES']

    def test_remark250_text(self, ent):
        # Each record as written after `REMARK 250`, blank ones too
        assert ent.remark250_text == [
            '',
            ' REFINEMENT.',
            '   PROGRAM     : GSAS',
            '   NUMBER OF LEAST-SQUARES PARAMETERS      : 424',
            '   RESTRAINTS RMS DEVIATIONS (NUMBER)',
            '   INTERATOMIC DISTANCES              (A) :0.014   506',
            '   BOND ANGLES                      (DEG) : 1.07   702',
        ]

    def test_without_extras(self):
        lines = [ln for ln in ENT.splitlines() if not ln.startswith(('SIGATM', 'REMARK'))]
        ent = read_ent_string('\n'.join(lines))
        assert (ent.sigatm, ent.restraints, ent.remark250, ent.remark250_text) == ({}, [], {}, [])


class TestSkipped:
    # gemmi stops at the first line whose first word is END, in any case, and would leave out every atom after it
    @pytest.mark.parametrize('line', ['END', 'END OF HEADER', 'end', 'End of GSAS header'])
    def test_end_before_atoms(self, line):
        ent = read_ent_string(ENT.replace('CRYST1', f'{line}\nCRYST1'))
        assert ent.structure[0].count_atom_sites() == 3
        assert ent.skipped == [(9, line)]

    def test_end_between_atoms(self):
        ent = read_ent_string(ENT.replace('TER ', 'END\nTER '))
        assert ent.structure[0].count_atom_sites() == 3
        assert [record for _, record in ent.skipped] == ['END']

    def test_last_end(self, ent):
        # The END after the atoms is the file's own
        assert ent.skipped == []

    @pytest.mark.parametrize('line', ['ENDMDL', 'ENDHDR', 'REMARK   1 END'])
    def test_not_end(self, line):
        assert read_ent_string(ENT.replace('CRYST1', f'{line}\nCRYST1')).skipped == []

    # gemmi 0.7.5 reads no atoms after an empty DBREF or DBREF2 record, as GSAS2PDB can write
    @pytest.mark.parametrize('line', ['DBREF', 'DBREF ', 'DBREF1', 'DBREF2', 'DBREF2 '])
    def test_empty_dbref(self, line):
        ent = read_ent_string(ENT.replace('CRYST1', f'{line}\nCRYST1'))
        assert ent.structure[0].count_atom_sites() == 3
        assert ent.skipped == [(9, line.rstrip())]

    def test_dbref_kept(self):
        line = 'DBREF  XXXX A    1    14  UNP    P00000   TEST_HUMAN       1     14'
        ent = read_ent_string(ENT.replace('CRYST1', f'{line}\nCRYST1'))
        assert (ent.structure[0].count_atom_sites(), ent.skipped) == (3, [])


def _atom(serial: int, name: str, resn: str, chain: str, seq: int, x: float, element: str, record='ATOM') -> str:
    name_field = f' {name:<3}' if len(element) == 1 else f'{name:<4}'
    return (
        f'{record:<6}{serial:>5} {name_field} {resn:>3} {chain}{seq:>4}    '
        f'{x:8.3f}{0.0:8.3f}{0.0:8.3f}{1.0:6.2f}{20.0:6.2f}          {element:>2}'
    )


def chain_text(chain: str, start: int, x0: float, middle: str = 'ILE') -> list[str]:
    """A chain as GSAS2PDB writes it: GLY, a middle residue and VAL, then a phenol and two waters, all in SEQRES."""
    return [
        f'SEQRES   1 {chain}    6  GLY {middle} VAL RCO HOH HOH',
        _atom(start, 'CA', 'GLY', chain, 1, x0, 'C'),
        _atom(start + 1, 'CA', middle, chain, 2, x0 + 3.8, 'C', 'HETATM' if middle == 'MSE' else 'ATOM'),
        _atom(start + 2, 'CA', 'VAL', chain, 3, x0 + 7.6, 'C'),
        _atom(start + 3, 'C1', 'RCO', chain, 22, x0 + 20.0, 'C', 'HETATM'),
        _atom(start + 4, 'O', 'HOH', chain, 101, x0 + 30.0, 'O', 'HETATM'),
        _atom(start + 5, 'O', 'HOH', chain, 102, x0 + 33.0, 'O', 'HETATM'),
    ]


def seqres_ent(*chains: list[str]) -> str:
    lines = ['CRYST1   61.192   61.876   47.840  90.00 110.50  90.00 P 1 21 1      2']
    lines += [line for chain in chains for line in chain if line.startswith('SEQRES')]
    lines += [line for chain in chains for line in chain if not line.startswith('SEQRES')]
    return '\n'.join([*lines, 'END']) + '\n'


class TestSeqres:
    # GSAS2PDB lists a chain's ligands and waters in SEQRES with its polymer residues
    def test_trimmed(self):
        ent = read_ent_string(seqres_ent(chain_text('A', 1, 1.0)))
        polymer = ent.structure.get_entity_of(ent.structure[0]['A'].get_polymer())
        assert polymer.full_sequence == ['GLY', 'ILE', 'VAL']
        assert ent.seqres_dropped == {'A': ['RCO', 'HOH', 'HOH']}

    def test_atoms_kept(self):
        # The sequence is all that changes: every atom, in its entity
        ent = read_ent_string(seqres_ent(chain_text('A', 1, 1.0)))
        assert ent.structure[0].count_atom_sites() == 6
        types = sorted(e.entity_type.name for e in ent.structure.entities)
        assert types == ['NonPolymer', 'Polymer', 'Water']

    def test_modified_residue_kept(self):
        # A selenomethionine in the chain is part of the polymer, though written as HETATM
        ent = read_ent_string(seqres_ent(chain_text('A', 1, 1.0, middle='MSE')))
        polymer = ent.structure.get_entity_of(ent.structure[0]['A'].get_polymer())
        assert polymer.full_sequence == ['GLY', 'MSE', 'VAL']

    def test_entities_merged(self):
        # Two copies of the chain, with another number of waters listed: one polymer entity once their sequences are
        # the polymer's
        chain_b = [
            line.replace('B    6  GLY ILE VAL RCO HOH HOH', 'B    7  GLY ILE VAL RCO HOH HOH HOH')
            for line in chain_text('B', 7, 50.0)
        ]
        st = read_ent_string(seqres_ent(chain_text('A', 1, 1.0), chain_b)).structure
        polymers = [e for e in st.entities if e.entity_type == gemmi.EntityType.Polymer]
        assert len(polymers) == 1 and polymers[0].full_sequence == ['GLY', 'ILE', 'VAL']

    def test_polymer_only(self, ent):
        # A SEQRES of the polymer alone is left as it is
        assert ent.seqres_dropped == {}


class TestCheckAtoms:
    def test_malformed(self):
        # gemmi's RuntimeError, as the ValueError of the other readers
        text = ENT.replace(
            'ATOM      2  CA  ALA A   2A      1.500   2.500   3.500  1.00 11.00           C', 'ATOM      2'
        )
        with pytest.raises(ValueError, match='too short'):
            read_ent_string(text)

    def test_indented(self):
        text = ENT.replace('\nATOM', '\n ATOM')
        with pytest.raises(ValueError, match=r"2 ATOM/HETATM record\(s\) don't start in column 1"):
            read_ent_string(text)

    def test_models(self):
        # Atoms in several models are all read
        text = ENT.replace('ATOM      1', 'MODEL        1\nATOM      1').replace('END\n', 'ENDMDL\nEND\n')
        assert read_ent_string(text).structure[0].count_atom_sites() == 3


class TestReadEnt:
    def test_name(self, tmp_path):
        path = tmp_path / 'synthetic.ent'
        path.write_text(ENT, encoding='latin-1')
        assert read_ent(path).structure.name == 'synthetic'

    def test_latin1(self, tmp_path):
        path = tmp_path / 'latin1.ent'
        path.write_bytes(ENT.replace('PROGRAM     : GSAS', 'PROGRAM     : GSAS \xe9').encode('latin-1'))
        assert read_ent(path).remark250['PROGRAM'] == 'GSAS \xe9'


class TestReadSigatm:
    def test_columns(self):
        sigatm = _read_sigatm(ENT)
        assert xyz(sigatm[('A', 1, '', 'N', '')]) == pytest.approx((0.014, 0.010, 0.007))

    def test_insertion_code(self):
        line = 'SIGATM    2  CA  ALA A  12B      0.020   0.030   0.040  0.00  0.00           C'
        assert list(_read_sigatm(line)) == [('A', 12, 'B', 'CA', '')]

    def test_altloc(self):
        sigatm = _read_sigatm(ALTERNATES)
        assert set(sigatm) == {('A', 3, '', 'OG', 'A'), ('A', 3, '', 'OG', 'B')}
        assert xyz(sigatm[('A', 3, '', 'OG', 'B')]) == pytest.approx((0.020, 0.021, 0.022))

    def test_atom_not_in_structure(self):
        # An ENT from another refinement state can carry esds for atoms the pdCIF doesn't have
        line = 'SIGATM   99  OXT GLY Z 999       0.020   0.030   0.040  0.00  0.00           O'
        assert ('Z', 999, '', 'OXT', '') in _read_sigatm(ENT + line)


class TestReadRemark250:
    def test_restraint_rows(self):
        restraints, _ = _read_remark250(ENT.splitlines())
        assert restraints == [
            GSASRestraintRMS('INTERATOMIC DISTANCES', 'A', 0.014, 506),
            GSASRestraintRMS('BOND ANGLES', 'DEG', 1.07, 702),
        ]

    def test_value_rows(self):
        _, values = _read_remark250(ENT.splitlines())
        assert values == {'PROGRAM': 'GSAS', 'NUMBER OF LEAST-SQUARES PARAMETERS': '424'}

    def test_key_unit_dropped(self):
        _, values = _read_remark250(['REMARK 250   RESOLUTION RANGE HIGH (ANGSTROMS) : 2.10'])
        assert values == {'RESOLUTION RANGE HIGH': '2.10'}

    def test_other_remarks_ignored(self):
        assert _read_remark250(['REMARK   3   PROGRAM     : REFMAC']) == ([], {})


class TestGSASEntCoordinateEsd:
    def test_refined(self, ent):
        assert xyz(ent.coordinate_esd(('A', 1, '', 'N', ''))) == pytest.approx((0.014, 0.010, 0.007))

    def test_all_zero(self, ent):
        assert ent.coordinate_esd(('W', 101, '', 'O', '')) is None

    def test_absent(self, ent):
        assert ent.coordinate_esd(('A', 2, 'A', 'CA', '')) is None


class TestAtomKey:
    def test_matches_sigatm(self, ent):
        keys = [atom_key(ch, res, at) for ch in ent.structure[0] for res in ch for at in res]
        assert keys == [('A', 1, '', 'N', ''), ('A', 2, 'A', 'CA', ''), ('W', 101, '', 'O', '')]
        assert set(ent.sigatm) < set(keys)

    def test_altloc(self):
        ent = read_ent_string(ALTERNATES)
        keys = [atom_key(ch, res, at) for ch in ent.structure[0] for res in ch for at in res]
        assert keys == [('A', 3, '', 'OG', 'A'), ('A', 3, '', 'OG', 'B')]
        assert set(ent.sigatm) == set(keys)
