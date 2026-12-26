"""
Validation of mmCIF files against a DDL2 dictionary, such as PDBx/mmCIF, with gemmi.

gemmi reports what it finds as text, which :class:`DDL2Validator` turns into findings with codes, so that waivers can
match them:

==============================  ========  ==============================================================
code                            severity  what
==============================  ========  ==============================================================
``ddl2.type``                   error     a value of the wrong type, e.g. text for a number, or one its type's
                                          pattern doesn't allow
``ddl2.enumeration``            error     a value the dictionary doesn't allow
``ddl2.range``                  error     a value outside the dictionary's range
``ddl2.mandatory``              error     a mandatory item missing
``ddl2.unknown_tag``            error     items the dictionary doesn't define, one finding per category;
                                          a warning for the categories the target writes on request
``ddl2.duplicate_key``          warning   rows of a category with the same key
``ddl2.missing_parent``         warning   a value with no row it refers to, e.g. ``_refln.crystal_id``
``ddl2.deposition_vocabulary``  warning   a value not in the archive's list for deposition
``ddl2.deposition_range``       warning   a value outside the archive's expected range for deposition
``ddl2.other``                  warning   anything else gemmi says, as it says it
``ddl2.unreadable``             error     a file that isn't valid CIF
==============================  ========  ==============================================================

With ``deposition_checks``, a file is checked twice: against the dictionary alone, and with the archive's deposition
vocabularies and ranges too (gemmi's deposition checks, e.g. OneDep's list of beamlines); what only the second pass
finds is reported as ``ddl2.deposition_*``. A finding's ``where`` is the file and the item or category, e.g.
``model.cif:_refine`` or ``sf.cif:_refln.crystal_id``.

Two things gemmi says aren't findings. Its notes on categories the dictionary marks for a context, e.g. EMDB, are
about the dictionary, not the file. And in a group of linked items, a child row with an inapplicable value (``.``) has
no parent to look for, e.g. the atoms of a ligand, whose ``_atom_site.label_seq_id`` is ``.``, in
:mmcif-category:`entity_poly_seq`; gemmi skips only rows that are null throughout, so its missing parents are
counted again without them.
"""

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from xtl.deposition.core.artifacts import Artifact
from xtl.deposition.core.findings import Finding, Severity
from xtl.deposition.core.resources import Resource, ResourceFile
from xtl.shared.dependencies import requires_extra

with requires_extra('extra'):
    import gemmi

__all__ = ['DDL2Validator']

# What gemmi puts before a message: the file and line, if it knows them, and the block
_PREFIX = re.compile(r'(?:(?P<file>.+?):(?P<line>-?\d+) )?\[(?P<block>[^\]]*)\] (?P<text>.*)', re.DOTALL)


@dataclass(frozen=True)
class _Message:
    """A message of gemmi's, split up: the block, the line in the file if known, its first line and the rest."""

    block: str
    line: int | None
    text: str
    detail: tuple[str, ...]

    @classmethod
    def parse(cls, message: str) -> '_Message':
        m = _PREFIX.fullmatch(message)
        body, block, line = (m['text'], m['block'], m['line']) if m else (message, '', None)
        first, *rest = body.split('\n')
        n = int(line) if line is not None and int(line) > 0 else None
        return cls(block=block, line=n, text=first.strip(), detail=tuple(r.strip() for r in rest if r.strip()))


@dataclass(frozen=True)
class _Rule:
    pattern: re.Pattern[str]
    code: str
    severity: Severity
    deposition_code: str | None = None
    """The code instead, for a message only the deposition checks give"""


_RULES = (
    _Rule(
        re.compile(r'category (?P<category>\S+) has (?P<n>\d+) duplicated keys?:?'),
        'ddl2.duplicate_key',
        Severity.WARNING,
    ),
    _Rule(
        re.compile(r'(?P<n>\d+) missing parent\(s\) of (?P<tag>_\S+) in (?P<parent>\S+?),? .*'),
        'ddl2.missing_parent',
        Severity.WARNING,
    ),
    _Rule(
        re.compile(r'(?P<n>\d+) missing parent\(s\) in item-linked-group (?P<category>\S+)( .*)?'),
        'ddl2.missing_parent',
        Severity.WARNING,
    ),
    _Rule(
        re.compile(r'parent tag of (?P<tag>_\S+) is absent: (?P<parent>\S+)'), 'ddl2.missing_parent', Severity.WARNING
    ),
    _Rule(re.compile(r'missing (?P<parent>_\S+)$'), 'ddl2.missing_parent', Severity.WARNING),
    _Rule(
        re.compile(r'(?:(?P<tag>_\S+): )?(?P<value>.*?) is not one of the allowed values:?'),
        'ddl2.enumeration',
        Severity.ERROR,
        'ddl2.deposition_vocabulary',
    ),
    _Rule(
        re.compile(r'(?:(?P<tag>_\S+): )?value out of expected range: (?P<value>.*)'),
        'ddl2.range',
        Severity.ERROR,
        'ddl2.deposition_range',
    ),
    _Rule(re.compile(r'(?:(?P<tag>_\S+): )?expected (?P<type>.+?), got:? (?P<value>.*)'), 'ddl2.type', Severity.ERROR),
    _Rule(re.compile(r'missing mandatory tag:? (?P<tag>_\S+)'), 'ddl2.mandatory', Severity.ERROR),
    _Rule(re.compile(r'.*\bmandatory\b.*', re.IGNORECASE), 'ddl2.mandatory', Severity.ERROR),
)
_UNKNOWN_TAG = re.compile(r'unknown tag (?P<tag>_\S+)')
_CONTEXT = re.compile(r'category indicated as \S+: \S+')
_LINKED_GROUP = re.compile(r'(?P<n>\d+) missing parent\(s\) in item-linked-group (?P<group>.+):')
# A linked group's child or parent items: the first tag in full, the others by their name in the category
_LINKED_TAGS = re.compile(r'(?P<side>child|parent):\s+(?P<tags>\S+)')
# A value against its type's regex; a text field's value comes first and can span lines, so this ends the message
_TYPE_REGEX = re.compile(r'(?P<value>.*) does not match the (?P<type>\S+) regex', re.DOTALL)


class DDL2Validator:
    """
    Checks the CIF files a target built against a DDL2 dictionary.

    :param dictionary: the dictionary, e.g. PDBx/mmCIF
    :param deposition_checks: whether to check the archive's deposition vocabularies and ranges too
    :param extra_categories: categories outside the dictionary that the target writes on request, e.g. powder
        profiles; their items are a warning, not an error
    """

    name: ClassVar[str] = 'ddl2'

    def __init__(
        self, dictionary: Resource, *, deposition_checks: bool = False, extra_categories: Collection[str] = ()
    ):
        self.dictionary = dictionary
        self.resources: Sequence[Resource] = (dictionary,)
        self.deposition_checks = deposition_checks
        self.extra_categories = {c if c.startswith('_') else f'_{c}' for c in extra_categories}

    def __call__(self, artifacts: Sequence[Artifact], resources: Mapping[str, ResourceFile]) -> list[Finding]:
        dictionary = resources[self.dictionary.name].path
        plain = _Gemmi(dictionary, deposition_checks=False)
        deposition = _Gemmi(dictionary, deposition_checks=True) if self.deposition_checks else None
        findings: list[Finding] = []
        for artifact in artifacts:
            if artifact.path.suffix.lower() != '.cif':
                continue
            name = artifact.path.name
            try:
                document = gemmi.cif.read(str(artifact.path))
            except (RuntimeError, ValueError) as e:
                findings.append(Finding(Severity.ERROR, 'ddl2.unreadable', str(e), where=name))
                continue
            messages = plain.validate(document)
            findings += self._findings(name, document, messages, deposition=False)
            if deposition is not None:
                known = set(messages)
                extra = [m for m in deposition.validate(document) if m not in known]
                findings += self._findings(name, document, extra, deposition=True)
        return list(dict.fromkeys(findings))  # the same finding once, e.g. a missing parent said two ways

    def _findings(
        self, name: str, document: gemmi.cif.Document, messages: Sequence[str], *, deposition: bool
    ) -> list[Finding]:
        findings, unknown = [], {}
        for raw in messages:
            message = _Message.parse(raw)
            if _CONTEXT.fullmatch(message.text):
                continue
            if _LINKED_GROUP.fullmatch(message.text):
                recounted = _applicable_misses(message, document)
                if recounted is None:
                    continue
                message = recounted
            if m := _UNKNOWN_TAG.fullmatch(message.text):
                category, _, item = m['tag'].partition('.')
                unknown.setdefault(category, []).append(item)
                continue
            findings.append(_finding(name, message, deposition))
        for category, items in unknown.items():
            listed = ', '.join(items[:5]) + (f', … ({len(items)} in all)' if len(items) > 5 else '')
            if category in self.extra_categories:
                severity, text = Severity.WARNING, 'written on request, but not defined by the dictionary'
            else:
                severity, text = Severity.ERROR, 'not defined by the dictionary'
            findings.append(
                Finding(severity, 'ddl2.unknown_tag', f'{category}: {listed}: {text}', where=f'{name}:{category}')
            )
        return findings


def _finding(name: str, message: _Message, deposition: bool) -> Finding:
    """The finding for one of gemmi's messages, by the first rule that matches its first line."""
    if m := _TYPE_REGEX.fullmatch('\n'.join((message.text, *message.detail))):
        value = m['value'].split('\n')[0].lstrip(';').strip()  # a text field's first line, without its `;`
        value = value if len(value) <= 40 else f'{value[:40]}…'
        text = f'a value does not match the {m["type"]} type: {value!r}'
        return Finding(Severity.ERROR, 'ddl2.type', _with_block(text, message), where=_where(name, None, message))
    for rule in _RULES:
        if (m := rule.pattern.fullmatch(message.text)) is None:
            continue
        groups = m.groupdict()
        code = rule.deposition_code if deposition and rule.deposition_code else rule.code
        severity = Severity.WARNING if code.startswith('ddl2.deposition_') else rule.severity
        subject = groups.get('tag') or groups.get('category') or _parent_of(message)
        return Finding(severity, code, _text(message, rule, groups), where=_where(name, subject, message))
    return Finding(
        Severity.WARNING,
        'ddl2.other',
        _with_block(' '.join((message.text, *message.detail)), message),
        where=_where(name, None, message),
    )


def _applicable_misses(message: _Message, document: gemmi.cif.Document) -> _Message | None:
    """
    A linked group's missing parents, counted again without the child rows that have an inapplicable value (``.``).

    :return: the message with the rows left, or ``None`` if there are none; the message as gemmi gave it if it can't
        be counted again, e.g. a block or table it doesn't name as expected
    """
    m = _LINKED_GROUP.fullmatch(message.text)
    tags = {t['side']: _linked_tags(t['tags']) for line in message.detail if (t := _LINKED_TAGS.fullmatch(line))}
    block = document.find_block(message.block)
    if m is None or len(tags) != 2 or block is None:
        return message
    children, parents = block.find(tags['child']), block.find(tags['parent'])
    if not children or not parents:  # a table is false without its tags, or rows
        return message

    # As gemmi compares rows: values without quotes, any null the same
    def key(row: gemmi.cif.Table.Row) -> tuple[str | None, ...]:
        return tuple(None if gemmi.cif.is_null(v) else gemmi.cif.as_string(v) for v in row)

    keys = {key(row) for row in parents}
    # gemmi skips the rows that are null throughout
    missing = [list(row) for row in children if any(v is not None for v in key(row)) and key(row) not in keys]
    if len(missing) != int(m['n']):  # not counted as gemmi counts
        return message
    applicable = [row for row in missing if '.' not in row]
    if not applicable:
        return None
    if len(applicable) == len(missing):
        return message
    detail = [line for line in message.detail if _LINKED_TAGS.fullmatch(line)]
    return _Message(
        block=message.block,
        line=message.line,
        text=f'{len(applicable)} missing parent(s) in item-linked-group {m["group"]}:',
        detail=(
            *detail,
            f'1st miss: {"+".join(applicable[0])}',
            f"(and {len(missing) - len(applicable)} child row(s) with an inapplicable value '.', which need none)",
        ),
    )


def _linked_tags(text: str) -> list[str]:
    """A linked group's tags in full, from gemmi's ``_category.a+b+c``."""
    first, *others = text.split('+')
    category = first[: first.index('.') + 1]
    return [first, *(category + other for other in others)]


def _parent_of(message: '_Message') -> str | None:
    """The child item of ``missing _parent`` + ``parent of _child``, which gemmi says on the next line."""
    for line in message.detail:
        if m := re.fullmatch(r'parent of (?P<tag>_\S+)', line):
            return m['tag']
    return None


def _text(message: '_Message', rule: _Rule, groups: dict[str, str | None]) -> str:
    """The message, without gemmi's list of allowed values, which can run to hundreds of lines."""
    if rule.code in ('ddl2.enumeration', 'ddl2.range'):
        allowed = f' ({len(message.detail)} allowed)' if message.detail else ''
        text = f'{groups["value"]} is not one of the allowed values{allowed}'
        if rule.code == 'ddl2.range':
            text = f'{groups["value"]} is out of the expected range'
        if groups.get('tag'):
            text = f'{groups["tag"]}: {text}'
    else:
        text = ' '.join((message.text, *message.detail))
    return _with_block(text, message)


def _with_block(text: str, message: '_Message') -> str:
    return f'{text} (block {message.block}{f", line {message.line}" if message.line else ""})'


def _where(name: str, subject: str | None, message: '_Message') -> str:
    if subject:
        return f'{name}:{subject if subject.startswith("_") else f"_{subject}"}'
    return f'{name}:line {message.line}' if message.line else name


class _Gemmi:
    """gemmi's DDL2 validator with a dictionary, collecting what it says about each document."""

    def __init__(self, dictionary: Path, *, deposition_checks: bool):
        self._messages: list[str] = []
        self._ddl = gemmi.cif.Ddl(logger=self._messages.append)
        self._ddl.use_deposition_checks = deposition_checks
        # read_ddl() takes the document's contents, so each validator reads the dictionary itself
        self._ddl.read_ddl(gemmi.cif.read(str(dictionary)))

    def validate(self, document: gemmi.cif.Document) -> list[str]:
        self._messages.clear()
        self._ddl.validate_cif(document)
        return list(self._messages)
