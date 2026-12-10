"""REP-10 checkpoint 1, including integration with the real REP-9 chunker."""

import hashlib
import json
from dataclasses import replace

import pytest

from repolens.generation.context_builder import build_context
from repolens.models import ChunkMetadata, SearchResult


def result(path="sample.py", content="VALUE = 1\n", start=1, rank=1, **metadata):
    return SearchResult(
        rank=rank,
        score=1 / rank,
        content=content,
        metadata=ChunkMetadata(
            repository="RepoLens",
            relative_path=path,
            file_type="python",
            start_line=start,
            end_line=start + len(content.splitlines()) - 1,
            token_count=1,
            content_hash=hashlib.sha256(content.encode()).hexdigest(),
            chunk_id=f"{path}-{start}-{rank}",
            **metadata,
        ),
    )


def build(tmp_path, results, **kwargs):
    options = {
        "repository_root": tmp_path,
        "repository": "RepoLens",
        "count_tokens": len,
        "render_request": lambda text: "PROMPT\n" + text,
        "context_window": 10000,
        "max_output_tokens": 100,
        "safety_margin": 10,
    }
    options.update(kwargs)
    return build_context(results, **options)


def test_original_lines_and_complete_request_accounting(tmp_path):
    (tmp_path / "sample.py").write_text("VALUE = 1\n")
    context = build(tmp_path, [result()])
    record = json.loads(context.text)
    assert record["lines"] == [{"number": 1, "text": "VALUE = 1"}]
    assert context.input_tokens == len("PROMPT\n" + context.text)
    assert context.evidence_tokens == len(context.text)
    assert context.remaining_tokens == 10000 - context.input_tokens - 110


def test_exact_budget_boundary(tmp_path):
    (tmp_path / "sample.py").write_text("VALUE = 1\n")
    initial = build(tmp_path, [result()])
    limit = initial.input_tokens + 110
    assert len(build(tmp_path, [result()], context_window=limit).evidence) == 1
    too_small = build(tmp_path, [result()], context_window=limit - 1)
    assert not too_small.evidence
    assert too_small.excluded[0].reason == "token_budget"


def test_empty_and_oversized_base_request(tmp_path):
    assert not build(tmp_path, []).evidence
    with pytest.raises(ValueError, match="exceed"):
        build(tmp_path, [], context_window=116)


@pytest.mark.parametrize(
    "path", ["../sample.py", "/tmp/sample.py", "C:/sample.py", "a\\b.py", "./sample.py"]
)
def test_unsafe_paths(tmp_path, path):
    context = build(tmp_path, [result(path=path)])
    assert context.excluded[0].reason == "unsafe_path"


def test_symlink_escape(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("VALUE = 1\n")
    try:
        (root / "sample.py").symlink_to(outside)
    except OSError:
        pytest.skip("Host does not permit symlinks")
    assert build(root, [result()]).excluded[0].reason == "unsafe_path"


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"repository": "Other"}, "repository_mismatch"),
        ({"end_line": 9}, "invalid_line_range"),
        ({"start_line": 0}, "invalid_line_range"),
        ({"content_hash": "bad"}, "stale_source"),
    ],
)
def test_invalid_metadata(tmp_path, change, reason):
    (tmp_path / "sample.py").write_text("VALUE = 1\n")
    item = result()
    item = replace(item, metadata=replace(item.metadata, **change))
    assert build(tmp_path, [item]).excluded[0].reason == reason


def test_missing_and_changed_source(tmp_path):
    assert build(tmp_path, [result()]).excluded[0].reason == "source_unavailable"
    (tmp_path / "sample.py").write_text("VALUE = 2\n")
    assert build(tmp_path, [result()]).excluded[0].reason == "stale_source"


def test_deduplication_and_contained_ranges(tmp_path):
    (tmp_path / "sample.py").write_text("A = 1\nB = 2\n")
    full = result(content="A = 1\nB = 2\n")
    part = result(content="B = 2\n", start=2, rank=2)
    context = build(tmp_path, [full, full, part])
    assert len(context.evidence) == 1
    assert {x.reason for x in context.excluded} == {"duplicate", "covered_source"}


def test_partial_overlap_keeps_new_lines(tmp_path):
    (tmp_path / "sample.py").write_text("A = 1\nB = 2\nC = 3\n")
    context = build(
        tmp_path,
        [
            result(content="A = 1\nB = 2\n"),
            result(content="B = 2\nC = 3\n", start=2, rank=2),
        ],
    )
    assert len(context.evidence) == 2


def test_diversity_is_deterministic_and_configurable(tmp_path):
    (tmp_path / "sample.py").write_text("A = 1\nB = 2\n")
    (tmp_path / "other.py").write_text("C = 3\n")
    items = [
        result(content="A = 1\n"),
        result(content="B = 2\n", start=2, rank=2),
        result(path="other.py", content="C = 3\n", rank=3),
    ]
    context = build(tmp_path, items)
    assert [x.relative_path for x in context.evidence] == [
        "sample.py",
        "other.py",
        "sample.py",
    ]
    assert context == build(tmp_path, list(reversed(items)))
    plain = build(tmp_path, items, diversity_weight=0)
    assert [x.rank for x in plain.evidence] == [1, 2, 3]


def test_oversized_candidate_does_not_block_smaller_one(tmp_path):
    huge = "LONG = '" + "x" * 1000 + "'\n"
    (tmp_path / "large.py").write_text(huge)
    (tmp_path / "sample.py").write_text("VALUE = 1\n")
    context = build(
        tmp_path,
        [result(path="large.py", content=huge), result(rank=2)],
        context_window=400,
    )
    assert [x.relative_path for x in context.evidence] == ["sample.py"]
    assert context.evidence[0].evidence_id == "E1"


@pytest.mark.parametrize("counter", [lambda _: -1, lambda _: 1.5, lambda _: True])
def test_bad_token_counter(tmp_path, counter):
    with pytest.raises(ValueError, match="non-negative integer"):
        build(tmp_path, [], count_tokens=counter)


@pytest.mark.parametrize(
    "source,chunk_size",
    [
        ("class Parent:\n    def run(self):\n        return 1\n", 100),
        ("@decorate\nclass Parent:\n    def run(self):\n        return 1\n", 100),
        (
            "class Outer:\n    class Inner:\n        @staticmethod\n        async def run():\n            return 1\n",
            100,
        ),
        ("def calculate():\n" + "    value = 1\n" * 20 + "    return value\n", 20),
        ("class Large:\n    def run(self):\n" + "        value = 1\n" * 20, 20),
        ("def broken(:\n    return 1\n", 100),
    ],
)
def test_real_rep9_chunks_map_to_original_source(tmp_path, source, chunk_size):
    from repolens.ingestion.chunker import chunk_document
    from repolens.models import FileMetadata, IngestedDocument

    (tmp_path / "sample.py").write_text(source)
    document = IngestedDocument(
        source, FileMetadata("RepoLens", "sample.py", "python", len(source), "unused")
    )
    chunks = chunk_document(
        document, chunk_size=chunk_size, overlap=3, min_chunk_size=1
    )
    for chunk in chunks:
        context = build(tmp_path, [SearchResult(1, 0.9, chunk.content, chunk.metadata)])
        assert not context.excluded
        block = context.evidence[0]
        assert block.content == "".join(
            source.splitlines(keepends=True)[block.start_line - 1 : block.end_line]
        )
        assert json.loads(context.text)["lines"][0]["number"] == block.start_line


def test_changed_enclosing_class_is_stale(tmp_path):
    from repolens.ingestion.chunker import chunk_document
    from repolens.models import FileMetadata, IngestedDocument

    source = "class Original:\n    def run(self):\n        return 1\n"
    chunks = chunk_document(
        IngestedDocument(
            source,
            FileMetadata("RepoLens", "sample.py", "python", len(source), "unused"),
        ),
        min_chunk_size=1,
    )
    method = next(x for x in chunks if x.metadata.symbol_type == "method")
    (tmp_path / "sample.py").write_text(source.replace("Original", "Changed"))
    context = build(tmp_path, [SearchResult(1, 1.0, method.content, method.metadata)])
    assert context.excluded[0].reason == "stale_symbol"
