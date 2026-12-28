from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class EvidenceBlock:
    evidence_id: str
    repository: str
    relative_path: str
    start_line: int
    end_line: int
    content: str
    source_hash: str
    chunk_id: str
    rank: int
    score: float


@dataclass(frozen=True)
class ExcludedEvidence:
    chunk_id: str
    reason: str


@dataclass(frozen=True)
class BuiltContext:
    evidence: tuple[EvidenceBlock, ...]
    text: str
    evidence_tokens: int
    input_tokens: int
    context_window: int
    max_output_tokens: int
    safety_margin: int
    excluded: tuple[ExcludedEvidence, ...]

    @property
    def remaining_tokens(self) -> int:
        return(
            self.context_window - self.input_tokens - self.max_output_tokens - self.safety_margin
        )


CitationErrorCode = Literal[
    # Claims and references
    "no_claims",
    "blank_claim",
    "missing_references",
    "empty_evidence_id",
    "unknown_evidence_id",
    "incomplete_line_range",
    "invalid_line_number",
    "invalid_line_range",
    "range_outside_evidence",
    # Supplied context
    "duplicate_evidence_id",
    "context_text_mismatch",
    # Referenced evidence and its current source
    "repository_mismatch",
    "unsafe_path",
    "unrenderable_path",
    "invalid_evidence_range",
    "evidence_line_count_mismatch",
    "source_hash_mismatch",
    "source_missing",
    "source_unreadable",
    "stale_source",
]


@dataclass(frozen=True)
class EvidenceReference:
    """Cite a whole evidence block, or an inclusive line range within it."""

    evidence_id: str
    start_line: int | None = None
    end_line: int | None = None


@dataclass(frozen=True)
class Claim:
    text: str
    references: tuple[EvidenceReference, ...]


@dataclass(frozen=True)
class ResolvedCitation:
    repository: str
    relative_path: str
    start_line: int
    end_line: int
    evidence_id: str


@dataclass(frozen=True)
class ResolvedClaim:
    text: str
    citations: tuple[ResolvedCitation, ...]


@dataclass(frozen=True)
class CitationError:
    """Indexes are zero-based; claim_index is None for context-wide errors."""

    code: CitationErrorCode
    message: str
    claim_index: int | None = None
    reference_index: int | None = None
    evidence_id: str | None = None


@dataclass(frozen=True)
class CitationValidation:
    """All claims resolved, or no claims plus every error that was found."""

    claims: tuple[ResolvedClaim, ...]
    errors: tuple[CitationError, ...]

    @property
    def is_valid(self) -> bool:
        return (
            not self.errors
            and bool(self.claims)
            and all(claim.text.strip() and claim.citations for claim in self.claims)
        )


@dataclass(frozen=True)
class FileMetadata:
    repository: str
    relative_path: str
    file_type: str
    size_bytes: int
    content_hash: str


@dataclass(frozen=True)
class IngestedDocument:
    content: str
    metadata: FileMetadata


@dataclass(frozen=True)
class ChunkMetadata:
    repository: str
    relative_path: str
    file_type: str
    start_line: int
    end_line: int
    token_count: int
    content_hash: str
    chunk_id: str
    heading: str | None = None
    symbol_type: str | None = None
    symbol_name: str | None = None
    parent_symbol: str | None = None
    signature: str | None = None



@dataclass(frozen=True)
class TextChunk:
    content: str
    metadata: ChunkMetadata


@dataclass(frozen=True)
class EmbeddedChunk:
    content: str
    metadata: ChunkMetadata
    embedding: list[float]


@dataclass(frozen=True)
class SearchResult:
    rank: int
    score: float
    content: str
    metadata: ChunkMetadata


@dataclass(frozen=True)
class IngestionFailure:
    relative_path: str
    reason: str


@dataclass
class IngestionSummary:
    discovered_files: int = 0
    ingested_files: int = 0
    empty_files: int = 0
    failed_files: int = 0
    failures: list[IngestionFailure] = field(default_factory=list)