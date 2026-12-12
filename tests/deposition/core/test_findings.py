import json

import pytest

from xtl.deposition.core.findings import Finding, Report, Severity, Waiver
from xtl_core.options import OptionsValidationError

ERROR = Finding(
    Severity.ERROR, 'phenix.mtz.no_free_flags', 'no R-free flags', where='refine_001.mtz', origin='source:phenix'
)
WARNING = Finding(Severity.WARNING, 'pdb.ddl.context', 'Context notice', where='model.cif')
INFO = Finding(Severity.INFO, 'phenix.log.cycles', '8 macro-cycles')


class TestSeverity:
    def test_rank(self):
        assert [s.rank for s in (Severity.INFO, Severity.WARNING, Severity.ERROR)] == [0, 1, 2]

    def test_from_str(self):
        assert Severity('warning') is Severity.WARNING


class TestFinding:
    def test_to_dict(self):
        assert ERROR.to_dict() == {
            'severity': 'error',
            'code': 'phenix.mtz.no_free_flags',
            'message': 'no R-free flags',
            'where': 'refine_001.mtz',
            'origin': 'source:phenix',
        }

    def test_frozen(self):
        with pytest.raises(AttributeError):
            ERROR.code = 'other'  # pyright: ignore[reportAttributeAccessIssue]


class TestWaiver:
    def test_exact(self):
        assert Waiver(code='phenix.mtz.no_free_flags', reason='known').matches(ERROR)

    def test_wildcard(self):
        w = Waiver(code='pdb.ddl.*', reason='notices')
        assert w.matches(WARNING)
        assert not w.matches(ERROR)

    def test_case_sensitive(self):
        assert not Waiver(code='PDB.DDL.*', reason='x').matches(WARNING)

    def test_where(self):
        assert Waiver(code='pdb.*', reason='x', where='model.cif').matches(WARNING)
        assert not Waiver(code='pdb.*', reason='x', where='sf.cif').matches(WARNING)

    def test_where_needs_finding_where(self):
        assert not Waiver(code='phenix.*', reason='x', where='*').matches(INFO)

    @pytest.mark.parametrize('reason', ['', '   '], ids=['empty', 'blank'])
    def test_reason_required(self, reason):
        with pytest.raises(OptionsValidationError):
            Waiver(code='x', reason=reason)

    def test_reason_missing(self):
        with pytest.raises(OptionsValidationError):
            Waiver(code='x')

    def test_strips(self):
        w = Waiver(code=' x ', reason=' because ')
        assert (w.code, w.reason) == ('x', 'because')

    def test_unknown_key(self):
        with pytest.raises(OptionsValidationError):
            Waiver(code='x', reason='y', reson='z')  # pyright: ignore[reportCallIssue]

    def test_from_toml(self):
        w = Waiver.from_toml('code = "pdb.ddl.*"\nreason = "dictionary notices"\n')
        assert w.matches(WARNING)


class TestReport:
    def test_waiver_for(self):
        first, second = Waiver(code='pdb.*', reason='a'), Waiver(code='pdb.ddl.*', reason='b')
        assert Report([WARNING], [first, second]).waiver_for(WARNING) is first

    def test_waived(self):
        report = Report([ERROR, WARNING, INFO], [Waiver(code='phenix.mtz.*', reason='known')])
        assert report.waived == [ERROR]
        assert report.unwaived == [WARNING, INFO]

    def test_unused_waivers(self):
        unused = Waiver(code='gone.*', reason='fixed since')
        report = Report([WARNING], [Waiver(code='pdb.*', reason='x'), unused])
        assert report.unused_waivers == [unused]

    @pytest.mark.parametrize(
        'findings, strict, failed',
        [
            ([ERROR], False, True),
            ([WARNING], False, False),
            ([WARNING], True, True),
            ([INFO], True, False),
            ([], True, False),
        ],
        ids=['error', 'warning', 'warning-strict', 'info-strict', 'none'],
    )
    def test_failed(self, findings, strict, failed):
        assert Report(findings).failed(strict=strict) is failed

    def test_failed_waived(self):
        report = Report([ERROR, WARNING], [Waiver(code='*', reason='all known')])
        assert not report.failed(strict=True)

    def test_counts(self):
        report = Report([ERROR, WARNING, WARNING, INFO], [Waiver(code='phenix.mtz.*', reason='x')])
        assert report.counts() == {'info': 1, 'warning': 2, 'error': 0, 'waived': 1}

    def test_to_dict(self):
        report = Report([INFO, ERROR], [Waiver(code='phenix.mtz.*', reason='known'), Waiver(code='no', reason='x')])
        d = report.to_dict()
        assert [f['code'] for f in d['findings']] == ['phenix.mtz.no_free_flags', 'phenix.log.cycles']
        assert [f['waived'] for f in d['findings']] == ['known', None]
        assert [w['code'] for w in d['unused_waivers']] == ['no']

    def test_to_json(self):
        assert json.loads(Report([INFO]).to_json())['counts']['info'] == 1

    def test_default_waivers(self):
        # The TOML's first; a default that matches nothing isn't reported as unused
        default = Waiver(code='pdb.ddl.*', reason='expected')
        report = Report([ERROR, WARNING], [Waiver(code='phenix.*', reason='mine')], default_waivers=[default])
        assert report.waiver_for(WARNING) is default
        assert report.unwaived == [] and not report.failed(strict=True)
        assert Report([ERROR], default_waivers=[default]).unused_waivers == []

    def test_toml_waiver_first(self):
        mine = Waiver(code='pdb.*', reason='mine')
        report = Report([WARNING], [mine], default_waivers=[Waiver(code='pdb.ddl.*', reason='expected')])
        assert report.waiver_for(WARNING) is mine

    def test_default_in_text(self):
        report = Report([WARNING], default_waivers=[Waiver(code='pdb.ddl.*', reason='expected')])
        assert report.to_text().splitlines()[0] == (
            'WARNING pdb.ddl.context (model.cif): Context notice [waived by default: expected]'
        )
        assert report.to_dict()['findings'][0]['waived_by_default'] is True

    def test_to_text(self):
        report = Report([INFO, ERROR, WARNING], [Waiver(code='pdb.*', reason='notices'), Waiver(code='no', reason='x')])
        assert report.to_text().splitlines() == [
            'ERROR   phenix.mtz.no_free_flags (refine_001.mtz): no R-free flags',
            'INFO    phenix.log.cycles: 8 macro-cycles',
            'WARNING pdb.ddl.context (model.cif): Context notice [waived: notices]',
            "unused waiver 'no'",
            '1 error(s), 0 warning(s), 1 info, 1 waived',
        ]
