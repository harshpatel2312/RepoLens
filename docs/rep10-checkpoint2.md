# REP-10 checkpoint 2: citation validation and rendering

Checkpoint 2 turns structured claims into citations that are checked against
the evidence supplied to the model and the current repository files. It makes no
model calls. REP-10 remains in progress.

## Usage

```python
from pathlib import Path

from repolens.generation.citations import render_claims, validate_claims
from repolens.models import Claim, EvidenceReference

validation = validate_claims(
    [
        Claim(
            text="Retrieval results are ranked before packing.",
            references=(
                EvidenceReference("E1"),          # the whole evidence block
                EvidenceReference("E2", 40, 44),  # lines within the block
            ),
        )
    ],
    context,  # the exact BuiltContext used for generation
    repository_root=Path("/path/to/repository"),
    repository="RepoLens",
)

if validation.is_valid:
    print(render_claims(validation))
else:
    for error in validation.errors:
        print(error.code, error.claim_index, error.evidence_id, error.message)
```

Example output, with one claim per line:

```text
Retrieval results are ranked before packing. [repolens/a.py:10-32] [repolens/b.py:40-44]
```

The dataclasses live in `repolens/models.py`. `repolens/generation/citations.py`
provides `validate_claims`, `render_claims`, and `format_citation`.

## Contracts

- Evidence IDs are scoped to one `BuiltContext`. They are not global identifiers.
- Repository and path always come from the evidence, never from the reference.
- Omit both lines to cite the whole block. Otherwise supply both as integers
  (not booleans) with `evidence.start_line <= start <= end <= evidence.end_line`.
- A range cannot span a gap or combine blocks. Use one reference per block.
- Every claim needs nonblank text and at least one reference.
- Within a claim, repeated locations collapse to the first occurrence. If two
  overlapping blocks yield the same location, the first evidence ID is kept.
- Citations use `path:start-end`, including single lines (`path:7-7`).
- Line numbers refer to original source. Class headers that AST chunking adds to
  retrieval chunks are not part of the evidence and cannot be cited.

## Validation and errors

Validation fails closed. Any error makes `is_valid` false and leaves `claims`
empty, and `render_claims` raises `ValueError`. Errors are collected rather than
stopping at the first one, but a failed check can suppress checks that depend on
it. For example, a requested range is not compared with invalid evidence.

Each `CitationError` has a `code`, a `message`, and, when applicable, a
zero-based `claim_index` and `reference_index` and an `evidence_id`. Branch on
`code`; message wording may change. Messages never include absolute paths.

| Code | Meaning |
| --- | --- |
| `no_claims` | The claim collection is empty. |
| `blank_claim` | Claim text is blank or not a string. |
| `missing_references` | The claim has no references. |
| `empty_evidence_id` | An ID is blank or not a string, in a reference or the context. |
| `unknown_evidence_id` | The ID is not in the supplied context. |
| `incomplete_line_range` | Only one bound was supplied. |
| `invalid_line_number` | A bound is not an integer. |
| `invalid_line_range` | The range is reversed, zero, or negative. |
| `range_outside_evidence` | The range is not contained in the evidence block. |
| `duplicate_evidence_id` | The context repeats an evidence ID. |
| `context_text_mismatch` | `BuiltContext.text` differs from its formatted evidence. |
| `repository_mismatch` | The evidence belongs to another repository. |
| `unsafe_path` | The path is absolute, noncanonical, or leaves the repository. |
| `unrenderable_path` | The path contains control or line-separator characters. |
| `invalid_evidence_range` | The evidence records an invalid line range. |
| `evidence_line_count_mismatch` | The content length differs from the recorded range. |
| `source_hash_mismatch` | The content does not match `source_hash`. |
| `source_missing` | The file no longer exists. |
| `source_unreadable` | The file is not regular, readable UTF-8, or its path cannot be resolved. |
| `stale_source` | The current excerpt differs from the evidence. |

Evidence IDs and context text are checked for the whole context. Repository,
path, hash, and source checks apply only to referenced evidence.

Field values may be untrusted, but callers must construct the documented
dataclasses. A nonexistent repository root or blank repository name is a
configuration error and raises `ValueError`, as in `build_context`.

Path rules are shared with `build_context`, with one addition: a file name
containing a newline or control character can enter a context but cannot be
cited, because it could forge extra lines in rendered output.

## Limitations

- **Snapshot:** each referenced file is read once per call. A valid result
  describes the files at that moment; they can change immediately afterwards.
  Only the evidence block must be unchanged, not the rest of the file.
- **Semantic support:** a valid citation proves traceability and freshness. It
  does not prove that the source supports the claim, that every sentence in the
  claim is supported, or that the answer is complete.
- **Claim text:** text is rendered verbatim apart from surrounding whitespace.
  Citation-like text or extra lines written inside a claim are not detected or
  validated. Use the structured `citations` as the authority.
- **Encoding:** sources are read as UTF-8 with universal newlines, exactly as in
  `build_context`.

## Tests

```bash
python -m pytest tests/test_citations.py tests/test_context_builder.py -v
python -m pytest -q
```

The citation tests need no model, GPU, or Qdrant server.

## Integration expectations for checkpoint 3

The answer service should:

1. Keep the exact `BuiltContext` sent to the model and pass it unchanged.
2. Request structured output containing claim text, evidence IDs, and optional
   line pairs. Do not request paths or parse citations from prose.
3. Reject output that does not fit this schema before constructing `Claim`
   objects, without coercing line numbers.
4. Instruct the model not to write citations inside claim text.
5. Call `validate_claims` just before returning an answer and render only valid
   results.
6. Own retry and insufficient-evidence behavior. Reference errors may be worth a
   model retry; context and source errors require rebuilding the context.
