"""
Findings from checks and validators, the waivers that accept them, and the report of both.

A :class:`Finding` has a severity and a dotted code, e.g. ``phenix.mtz.no_free_flags``. A :class:`Waiver` in the
deposition's TOML accepts the findings whose code it matches, always with a reason. A :class:`Report` applies the
waivers and decides whether a step fails: on an unwaived error, or with ``strict`` on an unwaived warning too.
"""

import json
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from typing import Any

from pydantic import ConfigDict, field_validator

from xtl_core.options import Option, Options
from xtl_core.system.compatibility.py310 import StrEnum

__all__ = ['Finding', 'Report', 'Severity', 'Waiver']


class Severity(StrEnum):
    """How serious a finding is."""

    INFO = 'info'
    """For the record; never fails a step"""
    WARNING = 'warning'
    """Worth a look; fails a step only with ``strict``"""
    ERROR = 'error'
    """Fails the step, unless waived"""

    @property
    def rank(self) -> int:
        """0 for info, 1 for warning, 2 for error."""
        return list(Severity).index(self)


@dataclass(frozen=True)
class Finding:
    """Something a check or a validator found."""

    severity: Severity
    """How serious it is"""
    code: str
    """Dotted identifier that stays the same between runs, e.g. ``phenix.mtz.no_free_flags``; what waivers match"""
    message: str
    """What was found, for a person to read"""
    where: str | None = None
    """What it's about, e.g. a file, a TOML field or an atom"""
    origin: str | None = None
    """What found it, e.g. ``source:phenix`` or ``validator:ddl2``"""

    def to_dict(self) -> dict[str, Any]:
        return {
            'severity': str(self.severity),
            'code': self.code,
            'message': self.message,
            'where': self.where,
            'origin': self.origin,
        }


class Waiver(Options):
    """
    Accepts the findings whose code matches, and whose location too if one is given.

    Both are matched with shell-style wildcards, case-sensitive: ``pdb.ddl.*`` accepts every ``pdb.ddl`` finding.
    """

    model_config = ConfigDict(extra='forbid')  # a misspelt key in the TOML is an error, not a silent no-op

    code: str = Option(min_length=1, desc='Code of the findings to accept, e.g. "pdb.ddl.*"')
    reason: str = Option(min_length=1, desc='Why the findings are acceptable')
    where: str | None = Option(default=None, desc='Accept only findings about this, e.g. a file or a field')

    # Stripped before the length check, so a blank reason is rejected
    @field_validator('code', 'reason', 'where', mode='before')
    @classmethod
    def _strip(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value

    def matches(self, finding: Finding) -> bool:
        """Whether this waiver accepts the finding; one with a ``where`` accepts only findings that have one."""
        if not fnmatchcase(finding.code, self.code):
            return False
        return self.where is None or (finding.where is not None and fnmatchcase(finding.where, self.where))


@dataclass
class Report:
    """Findings, with the waivers that apply to them: the TOML's, then the target's defaults."""

    findings: list[Finding] = field(default_factory=list)
    waivers: list[Waiver] = field(default_factory=list)
    default_waivers: list[Waiver] = field(default_factory=list)
    """The target's waivers for findings it expects; not reported when unused"""

    def waiver_for(self, finding: Finding) -> Waiver | None:
        """The first waiver that accepts the finding, if any: the TOML's first, then the defaults."""
        return next((w for w in [*self.waivers, *self.default_waivers] if w.matches(finding)), None)

    def _is_default(self, waiver: Waiver) -> bool:
        return not any(w is waiver for w in self.waivers)

    @property
    def waived(self) -> list[Finding]:
        """Findings a waiver accepts."""
        return [f for f in self.findings if self.waiver_for(f) is not None]

    @property
    def unwaived(self) -> list[Finding]:
        """Findings no waiver accepts."""
        return [f for f in self.findings if self.waiver_for(f) is None]

    @property
    def unused_waivers(self) -> list[Waiver]:
        """Waivers that accept no finding, e.g. left over after a fix."""
        return [w for w in self.waivers if not any(w.matches(f) for f in self.findings)]

    def failed(self, strict: bool = False) -> bool:
        """Whether an unwaived error is left, or with ``strict`` an unwaived warning."""
        threshold = Severity.WARNING if strict else Severity.ERROR
        return any(f.severity.rank >= threshold.rank for f in self.unwaived)

    def counts(self) -> dict[str, int]:
        """The number of unwaived findings per severity, and of waived findings."""
        unwaived = self.unwaived
        counts = {str(s): sum(f.severity == s for f in unwaived) for s in Severity}
        counts['waived'] = len(self.findings) - len(unwaived)
        return counts

    def to_dict(self) -> dict[str, Any]:
        """Counts, findings (most severe first, with the reason of their waiver) and unused waivers."""
        findings = []
        for f in sorted(self.findings, key=lambda f: -f.severity.rank):
            waiver = self.waiver_for(f)
            findings.append(
                f.to_dict()
                | {
                    'waived': None if waiver is None else waiver.reason,
                    'waived_by_default': waiver is not None and self._is_default(waiver),
                }
            )
        return {
            'counts': self.counts(),
            'findings': findings,
            'unused_waivers': [w.to_dict() for w in self.unused_waivers],
        }

    def to_json(self, indent: int | None = 2) -> str:
        """:meth:`to_dict` as JSON."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_text(self) -> str:
        """One line per finding, unwaived ones first by severity, then waived ones and unused waivers; then counts."""
        pairs = [(f, self.waiver_for(f)) for f in self.findings]
        lines = [_line(f) for f, w in sorted(pairs, key=lambda p: -p[0].severity.rank) if w is None]
        lines += [
            f'{_line(f)} [waived{" by default" if self._is_default(w) else ""}: {w.reason}]'
            for f, w in pairs
            if w is not None
        ]
        lines += [f'unused waiver {w.code!r}' + (f' at {w.where!r}' if w.where else '') for w in self.unused_waivers]
        c = self.counts()
        lines.append(f'{c["error"]} error(s), {c["warning"]} warning(s), {c["info"]} info, {c["waived"]} waived')
        return '\n'.join(lines)


def _line(f: Finding) -> str:
    """``SEVERITY code (where): message``, with the severity padded so codes line up."""
    where = f' ({f.where})' if f.where else ''
    return f'{str(f.severity).upper():<7} {f.code}{where}: {f.message}'
