"""Resolve structured claim references to verified source citations.

Checkpoint 2 only: no model calls, prose parsing, or abstention policy.
Success proves that every citation traces to supplied evidence that matched the
repository when it was read. It does not prove that a claim is supported by its
citations (semantic entailment) or that an answer is factually complete.
"""

from __future__ import annotations

import stat
import unicodedata
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from repolens.generation.context_builder import (
    _hash,
    _resolve_source_path,
    format_context,
)
from repolens.models import (
    BuiltContext,
    CitationError,
    CitationErrorCode,
    CitationValidation,
    Claim,
    EvidenceBlock,
    EvidenceReference,
    ResolvedCitation,
    ResolvedClaim,
)


# Messages never include exception text, which can contain absolute paths.
_Problem = tuple[CitationErrorCode, str]


def _is_line_number(value: object) -> bool:
    """Accept only real integers; bool is an int subclass."""
    return type(value) is int


def _is_blank(value: object) -> bool:
    return not isinstance(value, str) or not value.strip()


def _breaks_citation_line(path: str) -> bool:
    """Detect control characters that could forge extra rendered lines."""
    return any(unicodedata.category(char) in {"Cc", "Zl", "Zp"} for char in path)


def _recorded_problems(block: EvidenceBlock, repository: str) -> list[_Problem]:
    """Check a block's recorded fields without touching the filesystem."""
    problems: list[_Problem] = []
    if block.repository != repository:
        problems.append(
            ("repository_mismatch", "Evidence belongs to a different repository.")
        )

    valid_range = (
        _is_line_number(block.start_line)
        and _is_line_number(block.end_line)
        and 1 <= block.start_line <= block.end_line
    )
    if not valid_range:
        problems.append(
            (
                "invalid_evidence_range",
                "Evidence must record a 1-based inclusive line range.",
            )
        )

    if not isinstance(block.content, str):
        problems.append(("source_hash_mismatch", "Evidence content is not text."))
        return problems
    if valid_range:
        recorded = block.end_line - block.start_line + 1
        actual = len(block.content.splitlines())
        if actual != recorded:
            problems.append(
                (
                    "evidence_line_count_mismatch",
                    f"Evidence records {recorded} line(s) but contains {actual}.",
                )
            )
    try:
        hash_matches = _hash(block.content) == block.source_hash
    except UnicodeEncodeError:
        hash_matches = False
    if not hash_matches:
        problems.append(
            ("source_hash_mismatch", "Evidence content does not match its source hash.")
        )
    return problems


class _SourceVerifier:
    """Verify evidence against one snapshot of each file per validation call."""

    def __init__(self, root: Path, repository: str) -> None:
        self._root = root
        self._repository = repository
        self._sources: dict[Path, list[str] | _Problem] = {}
        self._checked: dict[str, tuple[_Problem, ...]] = {}

    def problems(self, block: EvidenceBlock) -> tuple[_Problem, ...]:
        if block.evidence_id not in self._checked:
            self._checked[block.evidence_id] = tuple(self._check(block))
        return self._checked[block.evidence_id]

    def _check(self, block: EvidenceBlock) -> list[_Problem]:
        problems = _recorded_problems(block, self._repository)
        resolved = self._resolve(block.relative_path)
        if not isinstance(resolved, Path):
            return [*problems, resolved]
        if problems:
            return problems

        lines = self._read(resolved, block.relative_path)
        if isinstance(lines, tuple):
            return [lines]
        # A shortened file yields a shorter excerpt, so it is stale as well.
        if "".join(lines[block.start_line - 1 : block.end_line]) != block.content:
            return [
                (
                    "stale_source",
                    f"{block.relative_path}:{block.start_line}-{block.end_line} "
                    "changed after the context was built; rebuild the context.",
                )
            ]
        return []

    def _resolve(self, raw_path: str) -> Path | _Problem:
        unsafe: _Problem = (
            "unsafe_path",
            "Evidence path is not a canonical path inside the repository.",
        )
        if not isinstance(raw_path, str):
            return unsafe
        try:
            resolved = _resolve_source_path(self._root, raw_path)
        except (OSError, UnicodeError, RuntimeError):
            # Python 3.11 reports symlink loops as RuntimeError.
            return ("source_unreadable", "Evidence path could not be resolved.")
        except ValueError:
            return unsafe
        if _breaks_citation_line(raw_path):
            return (
                "unrenderable_path",
                "Evidence path contains control or line-separator characters.",
            )
        return resolved

    def _read(self, resolved: Path, raw_path: str) -> list[str] | _Problem:
        if resolved not in self._sources:
            self._sources[resolved] = self._load(resolved, raw_path)
        return self._sources[resolved]

    @staticmethod
    def _load(resolved: Path, raw_path: str) -> list[str] | _Problem:
        try:
            # Check the type first: opening a FIFO could block indefinitely.
            if not stat.S_ISREG(resolved.stat().st_mode):
                return ("source_unreadable", f"{raw_path} is not a regular file.")
            # Same decoding, newline and line-splitting rules as build_context.
            text = resolved.read_text(encoding="utf-8")
        except (FileNotFoundError, NotADirectoryError):
            return ("source_missing", f"{raw_path} no longer exists.")
        except (OSError, UnicodeError):
            return ("source_unreadable", f"{raw_path} could not be read as UTF-8.")
        return text.splitlines(keepends=True)


def _context_errors(context: BuiltContext) -> list[CitationError]:
    """Check that IDs are usable and the text shows exactly this evidence."""
    errors: list[CitationError] = []
    if any(_is_blank(block.evidence_id) for block in context.evidence):
        errors.append(
            CitationError("empty_evidence_id", "Context contains an empty evidence ID.")
        )
    counts = Counter(
        block.evidence_id
        for block in context.evidence
        if not _is_blank(block.evidence_id)
    )
    errors.extend(
        CitationError(
            "duplicate_evidence_id",
            "Evidence ID appears more than once in the context.",
            evidence_id=evidence_id,
        )
        for evidence_id, count in counts.items()
        if count > 1
    )
    try:
        consistent = format_context(context.evidence) == context.text
    except (AttributeError, TypeError, ValueError):
        consistent = False
    if not consistent:
        errors.append(
            CitationError(
                "context_text_mismatch",
                "Context text does not match its evidence; rebuild the context.",
            )
        )
    return errors


def _requested_range_problem(reference: EvidenceReference) -> _Problem | None:
    """Check a requested range on its own, before comparing it to evidence."""
    start, end = reference.start_line, reference.end_line
    if start is None and end is None:
        return None
    if start is None or end is None:
        return (
            "incomplete_line_range",
            "Provide both start and end lines, or neither.",
        )
    if not (_is_line_number(start) and _is_line_number(end)):
        return ("invalid_line_number", "Line numbers must be integers.")
    if not 1 <= start <= end:
        return (
            "invalid_line_range",
            "Lines must be 1-based with start no greater than end.",
        )
    return None


def _resolve_claim(
    claim: Claim,
    claim_index: int,
    evidence: dict[str, EvidenceBlock],
    verifier: _SourceVerifier,
) -> tuple[ResolvedClaim, list[CitationError]]:
    errors: list[CitationError] = []
    # Overlapping blocks can yield the same location; the first ID wins.
    citations: dict[tuple[str, int, int], ResolvedCitation] = {}
    reported: set[str] = set()

    if _is_blank(claim.text):
        errors.append(CitationError("blank_claim", "Claim text is blank.", claim_index))
    if not claim.references:
        errors.append(
            CitationError(
                "missing_references", "Claim has no evidence references.", claim_index
            )
        )
        return ResolvedClaim(claim.text, ()), errors

    for reference_index, reference in enumerate(claim.references):
        evidence_id = reference.evidence_id

        def report(problem: _Problem, reported_id: str | None) -> None:
            errors.append(
                CitationError(*problem, claim_index, reference_index, reported_id)
            )

        range_problem = _requested_range_problem(reference)
        if _is_blank(evidence_id):
            report(("empty_evidence_id", "Reference has an empty evidence ID."), None)
            if range_problem:
                report(range_problem, None)
            continue
        if range_problem:
            report(range_problem, evidence_id)

        block = evidence.get(evidence_id)
        if block is None:
            report(
                ("unknown_evidence_id", "Evidence ID is not in the supplied context."),
                evidence_id,
            )
            continue
        block_problems = verifier.problems(block)
        if evidence_id not in reported:
            reported.add(evidence_id)
            for problem in block_problems:
                report(problem, evidence_id)
        if range_problem or block_problems:
            continue

        start, end = reference.start_line, reference.end_line
        if start is None or end is None:
            start, end = block.start_line, block.end_line
        elif not block.start_line <= start <= end <= block.end_line:
            report(
                (
                    "range_outside_evidence",
                    f"Lines {start}-{end} are outside evidence lines "
                    f"{block.start_line}-{block.end_line}; cite each block separately.",
                ),
                evidence_id,
            )
            continue
        citations.setdefault(
            (block.relative_path, start, end),
            ResolvedCitation(
                block.repository, block.relative_path, start, end, evidence_id
            ),
        )
    return ResolvedClaim(claim.text, tuple(citations.values())), errors


def validate_claims(
    claims: Sequence[Claim],
    context: BuiltContext,
    *,
    repository_root: Path,
    repository: str,
) -> CitationValidation:
    """Resolve every claim against the exact context used for generation.

    Any error fails the whole result: claims is then empty and errors lists
    everything found. Only referenced evidence is checked against the
    repository, reading each file once. Field values may be untrusted; an
    invalid root or blank repository name is a caller bug and raises ValueError.
    """
    root = Path(repository_root).resolve()
    if not root.is_dir():
        raise ValueError("repository_root must be an existing directory")
    if not repository.strip():
        raise ValueError("repository must not be blank")

    errors = _context_errors(context)
    if not claims:
        errors.append(CitationError("no_claims", "No claims were provided."))

    evidence: dict[str, EvidenceBlock] = {}
    for block in context.evidence:
        if not _is_blank(block.evidence_id):
            evidence.setdefault(block.evidence_id, block)

    verifier = _SourceVerifier(root, repository)
    resolved: list[ResolvedClaim] = []
    for index, claim in enumerate(claims):
        resolved_claim, claim_errors = _resolve_claim(claim, index, evidence, verifier)
        resolved.append(resolved_claim)
        errors.extend(claim_errors)

    return CitationValidation(
        claims=() if errors else tuple(resolved),
        errors=tuple(errors),
    )


def format_citation(citation: ResolvedCitation) -> str:
    """Return path:start-end, including for single lines (path:7-7)."""
    return f"{citation.relative_path}:{citation.start_line}-{citation.end_line}"


def render_claims(validation: CitationValidation) -> str:
    """Render one claim per line with its bracketed citations alongside.

    Claim text is kept verbatim apart from surrounding whitespace. Raises
    ValueError for a failed validation; read its errors instead of the message.
    """
    if not validation.is_valid:
        raise ValueError("Cannot render claims that failed citation validation")
    return "\n".join(
        " ".join(
            [
                claim.text.strip(),
                *(f"[{format_citation(citation)}]" for citation in claim.citations),
            ]
        )
        for claim in validation.claims
    )
