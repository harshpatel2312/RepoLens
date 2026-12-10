from dataclasses import dataclass, field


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