"""Shared data contracts, constants, and I/O helpers for the math2md pipeline.

Every pipeline stage reads and writes structures defined here so stages remain
strictly decoupled, resumable, and independently testable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Literal

PIPELINE_VERSION = "0.1.0"

ScanTier = Literal["A", "B", "C"]
RiskLevel = Literal["CRITICAL", "HIGH", "MEDIUM"]
QAStatus = Literal["raw", "auto-checked", "statements-verified", "full-verified"]

# Estimated human review time per flagged item (in minutes)
RISK_ESTIMATED_MINUTES: dict[RiskLevel, float] = {
    "CRITICAL": 1.5,
    "HIGH": 1.0,
    "MEDIUM": 0.5,
}

RISK_PRIORITY: dict[RiskLevel, int] = {
    "CRITICAL": 0,
    "HIGH": 1,
    "MEDIUM": 2,
}

DEFAULT_QA_BUDGET_MINUTES: float = 30.0


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    """Compute SHA-256 fingerprint of a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class PaperManifest:
    citekey: str
    source_pdf: str
    source_sha256: str
    total_pages: int | None
    selected_pages: list[int]
    scan_tier: ScanTier
    origin: Literal["tex_source", "born_digital_pdf", "scanned_pdf"]
    created_at: str = field(default_factory=utc_now_iso)
    pipeline_version: str = PIPELINE_VERSION
    arxiv_id: str | None = None
    tex_path: str | None = None
    aux_path: str | None = None
    bbl_path: str | None = None
    bib_path: str | None = None
    notes: str = ""
    title: str = ""
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    venue: str = ""
    doi: str = ""
    mr_number: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QARiskItem:
    item_id: str
    risk: RiskLevel
    category: str
    page: int | None
    line: int
    excerpt: str
    reason: str
    est_minutes: float
    in_primary_budget: bool = False
    end_line: int | None = None
    match_text: str | None = None
    merged_categories: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QABudgetReport:
    budget_minutes: float
    scheduled_count: int
    scheduled_minutes: float
    scheduled_by_risk: dict[str, int]
    overflow_count: int
    overflow_minutes: float
    overflow_by_risk: dict[str, int]
    has_mid_to_high_overflow: bool
    advisory_message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AuditReport:
    markdown_path: str
    markdown_sha256: str
    run_at: str
    passed_hard_gates: bool
    hard_errors: list[str]
    warnings: list[str]
    metrics: dict[str, Any]
    qa_budget_report: QABudgetReport
    primary_queue: list[QARiskItem]
    overflow_queue: list[QARiskItem]

    def to_dict(self) -> dict[str, Any]:
        return {
            "markdown_path": self.markdown_path,
            "markdown_sha256": self.markdown_sha256,
            "run_at": self.run_at,
            "passed_hard_gates": self.passed_hard_gates,
            "hard_errors": self.hard_errors,
            "warnings": self.warnings,
            "metrics": self.metrics,
            "qa_budget_report": self.qa_budget_report.to_dict(),
            "primary_queue": [item.to_dict() for item in self.primary_queue],
            "overflow_queue": [item.to_dict() for item in self.overflow_queue],
        }


def write_text_atomic(path: Path, text: str) -> None:
    """Write UTF-8 LF text atomically via a sibling temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(str(tmp_path), str(path))
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def write_json(path: Path, payload: dict[str, Any]) -> None:
    write_text_atomic(
        path,
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# --- Stage 0 & Stage 2 Contracts ---

def sha256_text(text: str) -> str:
    """Return lowercase hex SHA-256 of UTF-8 encoded text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class PageScanMetrics:
    page: int
    width_pt: float
    height_pt: float
    text_char_count: int
    printable_ratio: float
    image_count: int
    image_coverage_ratio: float
    effective_dpi: float | None
    rotation_deg: int
    type3_font_count: int
    skewed_text_lines: int
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TriageProfile:
    citekey: str
    source_pdf: str
    source_sha256: str
    run_at: str
    pipeline_version: str
    arxiv_id: str | None
    arxiv_tex_available: bool
    arxiv_tex_url: str | None
    sampled_pages: list[int]
    median_chars_per_page: float
    median_printable_ratio: float
    median_image_coverage: float
    min_effective_dpi: float | None
    median_effective_dpi: float | None
    type3_page_ratio: float
    recommended_origin: Literal["tex_source", "born_digital_pdf", "scanned_pdf"]
    recommended_tier: ScanTier
    reasons: list[str]
    pages: list[PageScanMetrics]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ChunkRecord:
    chunk_id: str
    index: int
    filename: str
    chunk_sha256: str
    pages: list[int]
    start_line: int
    end_line: int
    words: int
    inline_math: int
    display_math: int
    density_score: int
    start_boundary: str
    end_boundary: str
    active_section: str
    context_header: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ChunksIndex:
    citekey: str
    source_raw_md: str
    source_raw_sha256: str
    created_at: str
    pipeline_version: str
    target_score: int
    max_score: int
    min_score: int
    total_chunks: int
    total_density_score: int
    notation_hints: str
    chunks: list[ChunkRecord]

    def to_dict(self) -> dict:
        return asdict(self)


# --- Stage 1, Stage 3 & Stage 5 Contracts ---

@dataclass
class Stage1BatchRecord:
    batch_id: str
    pages: list[int]
    filename: str
    batch_sha256: str
    attached_images: list[str]
    warnings: list[str] = field(default_factory=list)
    model: str | None = None
    routing: dict[str, Any] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Stage1ExtractionLog:
    citekey: str
    backend: Literal["tex", "mineru", "vision"]
    source_pdf: str
    source_sha256: str
    selected_pages: list[int]
    output_md: str
    output_sha256: str
    pages_dir: str | None
    rendered_dpi: int | None
    run_at: str
    pipeline_version: str
    tool_details: dict[str, Any] = field(default_factory=dict)
    batches: list[Stage1BatchRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    routing_policy: dict[str, Any] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ChunkMathDiff:
    raw_inline_math: int
    clean_inline_math: int
    raw_display_math: int
    clean_display_math: int
    raw_math_tokens: int
    clean_math_tokens: int
    retained_tokens: int
    dropped_tokens: int
    added_tokens: int
    token_jaccard: float
    dropped_sample: list[str] = field(default_factory=list)
    added_sample: list[str] = field(default_factory=list)
    epistemic_tags: dict[str, int] = field(default_factory=dict)
    anomaly_flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ChunkReconstructRecord:
    chunk_id: str
    index: int
    pages: list[int]
    raw_chunk_sha256: str
    clean_filename: str
    clean_chunk_sha256: str
    attached_images: list[str]
    model: str
    retries_used: int
    math_diff: ChunkMathDiff
    warnings: list[str] = field(default_factory=list)
    routing: dict[str, Any] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Stage3ReconstructLog:
    citekey: str
    source_chunks_index: str
    output_md: str
    output_sha256: str
    scan_tier: ScanTier
    image_attachment_policy: Literal["tier-c", "always", "never"]
    model: str
    run_at: str
    pipeline_version: str
    total_chunks: int
    flagged_chunks: list[str]
    chunks: list[ChunkReconstructRecord]
    runner: str | None = None
    routing_policy: dict[str, Any] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Stage5DecisionItem:
    item_id: str
    risk: RiskLevel
    page: int | None
    line: int
    status: Literal["pending", "pass", "edit", "flagged"]
    in_primary_budget: bool
    note: str = ""
    context_start_line: int | None = None
    context_end_line: int | None = None
    context_sha256: str | None = None
    edited_markdown: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PageLayoutLine:
    y0: float
    y1: float
    x0: float
    x1: float
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PageLayoutPage:
    page: int
    width_pt: float
    height_pt: float
    source: Literal["pdf_text", "mineru", "none"]
    lines: list[PageLayoutLine] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PageLayoutIndex:
    citekey: str
    source_pdf: str
    source_sha256: str
    generated_at: str
    pipeline_version: str
    pages: dict[str, PageLayoutPage] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "citekey": self.citekey,
            "source_pdf": self.source_pdf,
            "source_sha256": self.source_sha256,
            "generated_at": self.generated_at,
            "pipeline_version": self.pipeline_version,
            "pages": {k: v.to_dict() for k, v in self.pages.items()},
        }


@dataclass
class DocumentPatchHunk:
    start_line: int
    end_line: int
    replacement_lines: list[str]
    original_lines: list[str] = field(default_factory=list)
    original_sha256: str | None = None
    source_item_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TexRefMap:
    citekey: str
    main_tex: str
    ref_map_source: Literal["aux_exact", "tex_inferred", "none"]
    bib_source: Literal["aux_exact", "bbl", "bib", "tex_thebibliography", "none"]
    generated_at: str
    pipeline_version: str
    labels: dict[str, str] = field(default_factory=dict)
    citations: dict[str, str] = field(default_factory=dict)
    unresolved_labels: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Stage5SignoffLog:
    citekey: str
    source_markdown: str
    source_markdown_sha256: str
    output_markdown: str
    output_markdown_sha256: str
    qa_queue_path: str | None
    qa_status: QAStatus
    reviewer: str
    reviewed_at: str
    applied_at: str
    pipeline_version: str
    included_overflow: bool
    counts_by_status: dict[str, int]
    applied_edit_ids: list[str]
    notes: str = ""
    remaining_epistemic: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
