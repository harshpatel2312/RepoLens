"""REP-10 checkpoint 2: citations resolved against real checkpoint-1 contexts."""

import hashlib
import os
from dataclasses import replace
from pathlib import Path

import pytest

from repolens.generation.citations import render_claims, validate_claims
from repolens.generation.context_builder import build_context, format_context
from repolens.ingestion.chunker import chunk_document
from repolens.models import (
    ChunkMetadata,
    CitationValidation,
    Claim,
    EvidenceReference,
    FileMetadata,
    IngestedDocument,
    ResolvedClaim,
    SearchResult,
)

SOURCE = "A = 1\nB = 2\nC = 3\nD = 4\nE = 5\nF = 6\n"


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build(root, results):
    context = build_context(
        results,
        repository_root=root,
        repository="RepoLens",
        count_tokens=len,
        render_request=lambda text: text,
        context_window=100_000,
        max_output_tokens=100,
    )
    assert not context.excluded
    return context


def context_for(root, *spans):
    """Build E1, E2, ... from (path, start, end) spans of files on disk."""
    results = []
    for rank, (path, start, end) in enumerate(spans, start=1):
        lines = (root / path).read_text(encoding="utf-8").splitlines(keepends=True)
        content = "".join(lines[start - 1 : end])
        metadata = ChunkMetadata(
            repository="RepoLens",
            relative_path=path,
            file_type="text",
            start_line=start,
            end_line=end,
            token_count=1,
            content_hash=sha(content),
            chunk_id=f"{path}-{start}-{end}",
        )
        results.append(SearchResult(rank, 1 / rank, content, metadata))
    return build(root, results)


def tampered(context, *, sync_text=True, **changes):
    """Change E1, optionally keeping the context text consistent with it."""
    evidence = (replace(context.evidence[0], **changes), *context.evidence[1:])
    text = format_context(evidence) if sync_text else context.text
    return replace(context, evidence=evidence, text=text)


def ref(evidence_id="E1", start=None, end=None):
    return EvidenceReference(evidence_id, start, end)


def claim(*references, text="A claim."):
    return Claim(text, references)


def validate(root, context, *claims, repository="RepoLens"):
    return validate_claims(claims, context, repository_root=root, repository=repository)


def codes(validation):
    """Return error codes, asserting that every failure is closed."""
    assert not validation.is_valid
    assert validation.claims == ()
    with pytest.raises(ValueError, match="failed citation validation"):
        render_claims(validation)
    return [error.code for error in validation.errors]


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg/sample.py").write_text(SOURCE)
    (root / "notes.md").write_text("# Title\n\nBody\n")
    return root


@pytest.fixture
def context(repo):
    """E1 is pkg/sample.py:2-3, E2 is notes.md:1-3, E3 is pkg/sample.py:5-6."""
    built = context_for(
        repo, ("pkg/sample.py", 2, 3), ("notes.md", 1, 3), ("pkg/sample.py", 5, 6)
    )
    assert [block.evidence_id for block in built.evidence] == ["E1", "E2", "E3"]
    return built


def test_renders_blocks_subranges_and_multiple_references_in_order(repo, context):
    validation = validate(
        repo,
        context,
        claim(ref("E3"), ref("E1", 2, 3), ref("E1", 3, 3), text="First claim.\n"),
        claim(ref("E2"), text="Second claim."),
    )
    assert validation.is_valid
    first = validation.claims[0].citations[0]
    assert (first.repository, first.relative_path, first.evidence_id) == (
        "RepoLens",
        "pkg/sample.py",
        "E3",
    )
    assert render_claims(validation) == (
        "First claim. [pkg/sample.py:5-6] [pkg/sample.py:2-3] [pkg/sample.py:3-3]\n"
        "Second claim. [notes.md:1-3]"
    )


def test_duplicate_locations_collapse_per_claim(repo):
    context = context_for(repo, ("pkg/sample.py", 1, 3), ("pkg/sample.py", 2, 4))
    validation = validate(
        repo,
        context,
        claim(ref("E2", 2, 3), ref("E1"), ref("E1", 1, 3), ref("E1", 2, 3)),
        claim(ref("E1")),
    )
    first, second = validation.claims
    assert [(c.evidence_id, c.start_line, c.end_line) for c in first.citations] == [
        ("E2", 2, 3),
        ("E1", 1, 3),
    ]
    assert len(second.citations) == 1


def test_empty_claims_are_a_failure(repo, context):
    assert codes(validate(repo, context)) == ["no_claims"]


@pytest.mark.parametrize("text", ["", " \n\t", None])
def test_blank_claim(repo, context, text):
    assert codes(validate(repo, context, claim(ref(), text=text))) == ["blank_claim"]


def test_missing_references(repo, context):
    validation = validate(repo, context, claim())
    assert codes(validation) == ["missing_references"]
    assert validation.errors[0].claim_index == 0


@pytest.mark.parametrize(
    "evidence_id,code",
    [
        ("E9", "unknown_evidence_id"),
        ("e1", "unknown_evidence_id"),
        ("pkg/sample.py", "unknown_evidence_id"),
        ("", "empty_evidence_id"),
        ("  ", "empty_evidence_id"),
        (None, "empty_evidence_id"),
        (["E1"], "empty_evidence_id"),
    ],
)
def test_unresolvable_ids(repo, context, evidence_id, code):
    assert codes(validate(repo, context, claim(ref(evidence_id)))) == [code]


@pytest.mark.parametrize(
    "start,end,code",
    [
        (2, None, "incomplete_line_range"),
        (None, 3, "incomplete_line_range"),
        (True, 2, "invalid_line_number"),
        (2, True, "invalid_line_number"),
        (2.0, 3, "invalid_line_number"),
        ("2", "3", "invalid_line_number"),
        (0, 2, "invalid_line_range"),
        (-1, 2, "invalid_line_range"),
        (3, 2, "invalid_line_range"),
        (1, 2, "range_outside_evidence"),
        (3, 4, "range_outside_evidence"),
        (4, 4, "range_outside_evidence"),
        (2, 6, "range_outside_evidence"),
    ],
)
def test_invalid_ranges(repo, context, start, end, code):
    """Line 4 exists on disk but falls in the gap between E1 and E3."""
    validation = validate(repo, context, claim(ref("E1", start, end)))
    assert codes(validation) == [code]
    assert validation.errors[0].evidence_id == "E1"


def test_one_bad_reference_fails_everything_with_locations(repo, context):
    validation = validate(
        repo,
        context,
        claim(ref("E1")),
        claim(ref("E2"), ref("E9")),
        claim(ref("E3", 1, 1), text=" "),
    )
    assert codes(validation) == [
        "unknown_evidence_id",
        "blank_claim",
        "range_outside_evidence",
    ]
    assert [
        (e.claim_index, e.reference_index, e.evidence_id) for e in validation.errors
    ] == [(1, 1, "E9"), (2, None, None), (2, 0, "E3")]


def test_render_rejects_hand_built_uncited_claim():
    unchecked = CitationValidation(claims=(ResolvedClaim("Claim.", ()),), errors=())
    with pytest.raises(ValueError):
        render_claims(unchecked)


@pytest.mark.parametrize(
    "duplicate_id,code",
    [("E1", "duplicate_evidence_id"), ("", "empty_evidence_id")],
)
def test_bad_context_ids_fail_even_when_unreferenced(repo, context, duplicate_id, code):
    first, second, third = context.evidence
    evidence = (first, second, replace(third, evidence_id=duplicate_id))
    broken = replace(context, evidence=evidence, text=format_context(evidence))
    assert codes(validate(repo, broken, claim(ref("E2")))) == [code]


def test_evidence_omitted_from_supplied_text(repo, context):
    shortened = replace(context, text=format_context(context.evidence[:2]))
    assert codes(validate(repo, shortened, claim(ref("E3")))) == [
        "context_text_mismatch"
    ]


def test_text_showing_evidence_missing_from_context(repo, context):
    shortened = replace(context, evidence=context.evidence[:2])
    assert codes(validate(repo, shortened, claim(ref("E1")))) == [
        "context_text_mismatch"
    ]


@pytest.mark.parametrize(
    "changes,expected",
    [
        ({"content": "B = 2\nC = 9\n"}, ["source_hash_mismatch"]),
        ({"source_hash": "0" * 64}, ["source_hash_mismatch"]),
        (
            {"content": "B = 2\nC = 9\n", "source_hash": sha("B = 2\nC = 9\n")},
            ["stale_source"],
        ),
        ({"end_line": 4}, ["evidence_line_count_mismatch"]),
        ({"start_line": 3, "end_line": 4}, ["stale_source"]),
        ({"start_line": 0, "end_line": 1}, ["invalid_evidence_range"]),
        ({"start_line": True, "end_line": 2}, ["invalid_evidence_range"]),
        ({"start_line": 60, "end_line": 61}, ["stale_source"]),
        ({"repository": "Other"}, ["repository_mismatch"]),
    ],
)
def test_tampered_evidence(repo, context, changes, expected):
    broken = tampered(context, **changes)
    assert codes(validate(repo, broken, claim(ref("E1")))) == expected


def test_malformed_evidence_content_is_reported_not_raised(repo, context):
    broken = tampered(context, sync_text=False, content=None)
    assert codes(validate(repo, broken, claim(ref("E1")))) == [
        "context_text_mismatch",
        "source_hash_mismatch",
    ]


def test_unexpected_repository_name(repo, context):
    validation = validate(repo, context, claim(ref("E1")), repository="Other")
    assert codes(validation) == ["repository_mismatch"]


@pytest.mark.parametrize(
    "path",
    [
        "../repo/pkg/sample.py",
        "pkg/../pkg/sample.py",
        "./pkg/sample.py",
        "pkg//sample.py",
        "pkg\\sample.py",
        "C:/sample.py",
        "",
        None,
    ],
)
def test_noncanonical_paths(repo, context, path):
    broken = tampered(context, relative_path=path)
    assert codes(validate(repo, broken, claim(ref("E1")))) == ["unsafe_path"]


def test_absolute_path_is_rejected_without_being_echoed(repo, context):
    broken = tampered(context, relative_path=str(repo / "pkg/sample.py"))
    validation = validate(repo, broken, claim(ref("E1")))
    assert codes(validation) == ["unsafe_path"]
    assert str(repo) not in validation.errors[0].message


def test_symlink_swapped_in_after_context_construction(repo, context):
    source = repo / "pkg/sample.py"
    outside = repo.parent / "outside.py"
    source.rename(outside)
    try:
        source.symlink_to(outside)
    except OSError:
        pytest.skip("Host does not permit symlinks")
    assert codes(validate(repo, context, claim(ref("E1")))) == ["unsafe_path"]

    source.unlink()
    source.symlink_to(source)
    assert codes(validate(repo, context, claim(ref("E1")))) == ["source_unreadable"]


def test_path_that_could_forge_rendered_lines(repo):
    path = "a.md\nForged claim [b.md"
    try:
        (repo / path).write_text("Text\n")
    except OSError:
        pytest.skip("Host does not permit newlines in file names")
    context = context_for(repo, (path, 1, 1))
    assert codes(validate(repo, context, claim(ref("E1")))) == ["unrenderable_path"]


def _directory(path):
    path.mkdir()


def _fifo(path):
    if not hasattr(os, "mkfifo"):
        pytest.skip("Host does not support FIFOs")
    os.mkfifo(path)


def _no_permission(path):
    path.write_text(SOURCE)
    path.chmod(0)
    if os.access(path, os.R_OK):
        pytest.skip("Permissions are not enforced for this user")


@pytest.mark.parametrize(
    "recreate,code",
    [
        (lambda path: None, "source_missing"),
        (lambda path: path.write_bytes(b"\xff\xfe\n"), "source_unreadable"),
        (_directory, "source_unreadable"),
        (_fifo, "source_unreadable"),
        (_no_permission, "source_unreadable"),
    ],
)
def test_unavailable_source_does_not_leak_absolute_path(repo, context, recreate, code):
    source = repo / "pkg/sample.py"
    source.unlink()
    recreate(source)
    validation = validate(repo, context, claim(ref("E1")))
    assert codes(validation) == [code]
    assert "pkg/sample.py" in validation.errors[0].message
    assert str(repo) not in validation.errors[0].message


@pytest.mark.parametrize(
    "changed",
    [
        SOURCE.replace("B = 2", "B = 9"),
        "# inserted\n" + SOURCE,
        "A = 1\nB = 2\n",
        "",
    ],
)
def test_changed_excerpt_is_stale(repo, context, changed):
    (repo / "pkg/sample.py").write_text(changed)
    assert codes(validate(repo, context, claim(ref("E1", 2, 2)))) == ["stale_source"]


def test_only_the_cited_excerpt_must_be_fresh(repo, context):
    (repo / "pkg/sample.py").write_text(SOURCE.replace("F = 6", "F = 9"))
    assert validate(repo, context, claim(ref("E1"))).is_valid
    assert codes(validate(repo, context, claim(ref("E3")))) == ["stale_source"]


def test_each_referenced_file_is_read_once_per_call(repo, context, monkeypatch):
    reads = []
    original = Path.read_text

    def counting(self, *args, **kwargs):
        reads.append(self.name)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting)
    claims = [claim(ref("E1"), ref("E3")), claim(ref("E3"))]
    assert validate(repo, context, *claims).is_valid
    assert reads == ["sample.py"]
    validate(repo, context, *claims)
    assert reads == ["sample.py"] * 2


@pytest.mark.parametrize(
    "raw,last_line",
    [
        ("naïve = 'café 🚀'\nπ = 3\n".encode(), 2),
        (b"A = 1\r\nB = 2\r\n", 2),
        (b"A = 1\nB = 2", 2),
        ("A\u2028B\x0cC\n".encode(), 3),
    ],
)
def test_text_handling_matches_context_builder(repo, raw, last_line):
    (repo / "données.txt").write_bytes(raw)
    context = context_for(repo, ("données.txt", 1, last_line))
    validation = validate(
        repo, context, claim(ref("E1"), ref("E1", last_line, last_line), text="Été.")
    )
    assert render_claims(validation) == (
        f"Été. [données.txt:1-{last_line}] [données.txt:{last_line}-{last_line}]"
    )


def test_removed_trailing_newline_is_stale(repo):
    path = repo / "end.txt"
    path.write_text("last\n")
    context = context_for(repo, ("end.txt", 1, 1))
    path.write_text("last")
    assert codes(validate(repo, context, claim(ref("E1")))) == ["stale_source"]


def test_nested_decorated_method_never_cites_synthetic_headers(repo):
    source = (
        "class Outer:\n"
        "    class Inner:\n"
        "        LIMIT = 1\n"
        "\n"
        "        @staticmethod\n"
        "        async def run():\n"
        "            return 1\n"
    )
    (repo / "nested.py").write_text(source)
    document = IngestedDocument(
        source, FileMetadata("RepoLens", "nested.py", "python", len(source), "unused")
    )
    method = next(
        chunk
        for chunk in chunk_document(document, min_chunk_size=1)
        if chunk.metadata.symbol_type == "method"
    )
    assert method.content.startswith("class Outer:\n    class Inner:\n")
    context = build(repo, [SearchResult(1, 1.0, method.content, method.metadata)])

    validation = validate(repo, context, claim(ref("E1"), ref("E1", 5, 5)))
    assert render_claims(validation) == "A claim. [nested.py:5-7] [nested.py:5-5]"
    for start, end in [(1, 2), (3, 7), (5, 9)]:
        assert codes(validate(repo, context, claim(ref("E1", start, end)))) == [
            "range_outside_evidence"
        ]


def test_caller_configuration_errors_raise(repo, context):
    with pytest.raises(ValueError, match="existing directory"):
        validate(repo / "absent", context, claim(ref("E1")))
    with pytest.raises(ValueError, match="must not be blank"):
        validate(repo, context, claim(ref("E1")), repository=" ")
