"""Select verified source evidence within a complete model-request budget.

Checkpoint 1 only: no model calls or factual-support assessment. Callers supply
the generation tokenizer and an exact request renderer (including its chat
template). Source text is read once per path for a per-call snapshot.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath

from repolens.models import BuiltContext, EvidenceBlock, ExcludedEvidence
from repolens.models import SearchResult


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _class_header(node: ast.ClassDef) -> str:
    """Match REP-9's _signature without including class decorators."""
    header_node = copy.copy(node)
    header_node.decorator_list = []
    return ast.unparse(header_node).splitlines()[0]


def _expected_prefix(source: str, result: SearchResult) -> str:
    """Reproduce REP-9's class-only prefix, validating symbol provenance.

    REP-9 uses ast.unparse(node).splitlines()[0] for enclosing class headers.
    Only module-level symbols and recursively class-owned symbols are emitted.
    """
    metadata = result.metadata
    if metadata.symbol_type in (None, "module"):
        return ""
    if metadata.file_type != "python":
        raise ValueError("invalid_symbol_metadata")
    try:
        tree = ast.parse(source, type_comments=True)
    except SyntaxError as error:
        raise ValueError("stale_source") from error

    def visit(nodes: list[ast.stmt], parents: tuple[ast.ClassDef, ...]) -> str | None:
        for node in nodes:
            if not isinstance(
                node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                continue
            name = ".".join([*(parent.name for parent in parents), node.name])
            kind = (
                "class"
                if isinstance(node, ast.ClassDef)
                else ("method" if parents else "function")
            )
            start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            if (
                name == metadata.symbol_name
                and kind == metadata.symbol_type
                and start
                <= metadata.start_line
                <= metadata.end_line
                <= (node.end_lineno or 0)
            ):
                return "".join(
                    " " * parent.col_offset + _class_header(parent) + "\n"
                    for parent in parents
                )
            if isinstance(node, ast.ClassDef):
                found = visit(node.body, (*parents, node))
                if found is not None:
                    return found
        return None

    prefix = visit(tree.body, ())
    if prefix is None:
        raise ValueError("stale_symbol")
    return prefix


def _resolve_source_path(root: Path, raw_path: str) -> Path:
    """Resolve a canonical repository-relative path inside a resolved root.

    Shared with citation validation so both layers accept the same paths.
    Filesystem errors propagate; unsafe paths raise ValueError("unsafe_path").
    """
    path = PurePosixPath(raw_path)
    if (
        not raw_path
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in raw_path
        or ":" in raw_path
        or "\x00" in raw_path
        or path.as_posix() != raw_path
        or raw_path == "."
    ):
        raise ValueError("unsafe_path")
    resolved = (root / raw_path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("unsafe_path")
    return resolved


def _verify_source(
    result: SearchResult,
    root: Path,
    repository: str,
    sources: dict[str, str],
) -> EvidenceBlock:
    metadata = result.metadata
    if metadata.repository != repository:
        raise ValueError("repository_mismatch")
    raw_path = metadata.relative_path
    try:
        resolved = _resolve_source_path(root, raw_path)
        if raw_path not in sources:
            sources[raw_path] = resolved.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise ValueError("source_unavailable") from error
    source = sources[raw_path]
    lines = source.splitlines(keepends=True)
    if not 1 <= metadata.start_line <= metadata.end_line <= len(lines):
        raise ValueError("invalid_line_range")
    excerpt = "".join(lines[metadata.start_line - 1 : metadata.end_line])
    expected = _expected_prefix(source, result) + excerpt
    if expected != result.content or _hash(result.content) != metadata.content_hash:
        raise ValueError("stale_source")
    if not excerpt.strip():
        raise ValueError("empty_source")
    if result.rank < 1 or not math.isfinite(result.score):
        raise ValueError("invalid_ranking")
    return EvidenceBlock(
        evidence_id="",
        repository=repository,
        relative_path=raw_path,
        start_line=metadata.start_line,
        end_line=metadata.end_line,
        content=excerpt,
        source_hash=_hash(excerpt),
        chunk_id=metadata.chunk_id,
        rank=result.rank,
        score=result.score,
    )


def format_context(blocks: Sequence[EvidenceBlock]) -> str:
    """Render escaped records; only original source gets line numbers.

    JSON escaping prevents source newlines from impersonating evidence records.
    The answer-service prompt must still treat all source as untrusted data.
    """
    return "\n".join(
        json.dumps(
            {
                "evidence_id": block.evidence_id,
                "path": block.relative_path,
                "start_line": block.start_line,
                "end_line": block.end_line,
                "lines": [
                    {"number": number, "text": line}
                    for number, line in enumerate(
                        block.content.splitlines(), start=block.start_line
                    )
                ],
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        for block in blocks
    )


def build_context(
    results: Sequence[SearchResult],
    *,
    repository_root: Path,
    repository: str,
    count_tokens: Callable[[str], int],
    render_request: Callable[[str], str],
    context_window: int,
    max_output_tokens: int,
    safety_margin: int = 64,
    diversity_weight: float = 0.25,
) -> BuiltContext:
    """Validate, rank and pack whole excerpts; never truncate source silently.

    render_request(context) must render the complete input, including question,
    instructions and chat template. count_tokens must use the generation
    tokenizer. A fixed renderer/tokenizer makes selection deterministic.

    Rank utility is 1/rank plus diversity_weight for an unselected file.
    Fully covered spans are suppressed; partial overlaps are retained when they
    add lines. Selection does not establish answerability or semantic support.
    """
    root = Path(repository_root).resolve()
    if not root.is_dir():
        raise ValueError("repository_root must be an existing directory")
    if not repository.strip():
        raise ValueError("repository must not be blank")
    if context_window <= 0 or max_output_tokens <= 0 or safety_margin < 0:
        raise ValueError("Invalid token budget")
    if not math.isfinite(diversity_weight) or diversity_weight < 0:
        raise ValueError("diversity_weight must be finite and non-negative")

    def tokens(text: str) -> int:
        value = count_tokens(text)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError("count_tokens must return a non-negative integer")
        return value

    input_limit = context_window - max_output_tokens - safety_margin
    if tokens(render_request("")) > input_limit:
        raise ValueError(
            "Question/instructions and output reserve exceed context window"
        )

    excluded: list[ExcludedEvidence] = []
    candidates: list[EvidenceBlock] = []
    sources: dict[str, str] = {}
    seen_ids: set[str] = set()
    seen_spans: set[tuple[str, int, int]] = set()
    for result in sorted(
        results, key=lambda item: (item.rank, -item.score, item.metadata.chunk_id)
    ):
        try:
            block = _verify_source(result, root, repository, sources)
        except ValueError as error:
            excluded.append(ExcludedEvidence(result.metadata.chunk_id, str(error)))
            continue
        span = (block.relative_path, block.start_line, block.end_line)
        if block.chunk_id in seen_ids or span in seen_spans:
            excluded.append(ExcludedEvidence(block.chunk_id, "duplicate"))
            continue
        seen_ids.add(block.chunk_id)
        seen_spans.add(span)
        candidates.append(block)

    selected: list[EvidenceBlock] = []
    covered: dict[str, set[int]] = {}
    while candidates:
        candidates.sort(
            key=lambda block: (
                -(
                    1 / block.rank
                    + (diversity_weight if block.relative_path not in covered else 0)
                ),
                block.rank,
                -block.score,
                block.relative_path,
                block.start_line,
                block.chunk_id,
            )
        )
        block = candidates.pop(0)
        lines = set(range(block.start_line, block.end_line + 1))
        if lines <= covered.get(block.relative_path, set()):
            excluded.append(ExcludedEvidence(block.chunk_id, "covered_source"))
            continue
        block = replace(block, evidence_id=f"E{len(selected) + 1}")
        trial = format_context([*selected, block])
        if tokens(render_request(trial)) > input_limit:
            excluded.append(ExcludedEvidence(block.chunk_id, "token_budget"))
            continue
        selected.append(block)
        covered.setdefault(block.relative_path, set()).update(lines)

    text = format_context(selected)
    return BuiltContext(
        evidence=tuple(selected),
        text=text,
        evidence_tokens=tokens(text),
        input_tokens=tokens(render_request(text)),
        context_window=context_window,
        max_output_tokens=max_output_tokens,
        safety_margin=safety_margin,
        excluded=tuple(excluded),
    )
