"""Stage 3: Semantic Reconstruction, Math-Diff Logging & Stitching for math2md.

Usage (from repo root):
    python -m scripts.stage3_reconstruct --citekey smith1984
    python -m scripts.stage3_reconstruct --citekey smith1984 --retry-chunks "3,7"
    python -m scripts.stage3_reconstruct --citekey smith1984 --retry-from-audit work/smith1984/qa_queue.json
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from math2md.contracts import (
    PIPELINE_VERSION,
    ChunkMathDiff,
    ChunkReconstructRecord,
    Stage3ReconstructLog,
    read_json,
    sha256_file,
    sha256_text,
    utc_now_iso,
    write_json,
    write_text_atomic,
)
from math2md.gemini_cli import (
    GeminiCLIError,
    invoke_gemini_cli,
    resolve_runner_config,
)
from math2md.model_routing import (
    index_triage_pages,
    load_routing_config,
    route_stage3_chunk,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROMPT_PATH = REPO_ROOT / "prompts" / "stage3_reconstruct.txt"

PAGE_ANCHOR_RE = re.compile(r"^\s*<!--\s*p\.\s*(\d+)\s*-->\s*$", re.MULTILINE)
DISPLAY_MATH_RE = re.compile(r"(?<!\\)\$\$(.+?)(?<!\\)\$\$", re.DOTALL)
INLINE_MATH_RE = re.compile(r"(?<!\\)(?<!\$)\$(?!\$)([^$\n]+?)(?<!\\)\$(?!\$)")
MATH_TOKEN_RE = re.compile(r"\\[A-Za-z]+|\\[^A-Za-z\s]|[A-Za-z0-9]+|[=<>+\-*/^_(),.;:|!]")

EPISTEMIC_PATTERNS = {
    "ILLEGIBLE": re.compile(r"\[ILLEGIBLE\s*:[^\]]*\]"),
    "UNCERTAIN": re.compile(r"\[UNCERTAIN\s*:[^\]]*\]"),
    "SIC": re.compile(r"\[SIC\s*:[^\]]*\]"),
}

# Unicode minus (U+2212) or Mathematical Alphanumeric Symbols (U+1D400-U+1D7FF)
FORBIDDEN_UNICODE_RE = re.compile(r"[\u2212\U0001D400-\U0001D7FF]")
# Raw Unicode math symbols inside LaTeX math spans (Greek, letterlike, arrows, math operators, Latin-1 ops; excludes U+2212)
UNICODE_MATH_SYMBOL_RE = re.compile(
    r"[\u00AC\u00B1\u00B7\u00D7\u00F7\u0391-\u03C9\u2100-\u214F\u2190-\u2211\u2213-\u22FF]"
)


# ---------------------------------------------------------------------------
# Math-Token Diffing & Pre-Audit Sanity Checks
# ---------------------------------------------------------------------------

def _unquote_markdown(text: str) -> str:
    """Strip blockquote prefixes (`> `) so blockquoted theorem $$ blocks parse cleanly."""
    return re.sub(r"(?m)^\s*>\s?", "", text)


def _extract_math_spans(text: str) -> tuple[list[str], list[str]]:
    unquoted = _unquote_markdown(text)
    display_spans = [m.group(1) for m in DISPLAY_MATH_RE.finditer(unquoted)]
    without_display = DISPLAY_MATH_RE.sub(" ", unquoted)
    inline_spans = [m.group(1) for m in INLINE_MATH_RE.finditer(without_display)]
    return inline_spans, display_spans


def _tokenize_math(spans: list[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for span in spans:
        for tok in MATH_TOKEN_RE.findall(span):
            counts[tok] += 1
    return counts


def _has_page_anchor_inside_display_math(text: str) -> bool:
    unquoted = _unquote_markdown(text)
    for match in DISPLAY_MATH_RE.finditer(unquoted):
        if PAGE_ANCHOR_RE.search(match.group(1)):
            return True
    return False


def compute_chunk_math_diff(
    raw_text: str,
    clean_text: str,
    expected_pages: list[int],
) -> ChunkMathDiff:
    raw_inline, raw_display = _extract_math_spans(raw_text)
    clean_inline, clean_display = _extract_math_spans(clean_text)

    raw_tokens = _tokenize_math(raw_inline + raw_display)
    clean_tokens = _tokenize_math(clean_inline + clean_display)

    intersection = raw_tokens & clean_tokens
    union = raw_tokens | clean_tokens
    dropped = raw_tokens - clean_tokens
    added = clean_tokens - raw_tokens

    raw_total = sum(raw_tokens.values())
    clean_total = sum(clean_tokens.values())
    retained_total = sum(intersection.values())
    union_total = sum(union.values())
    jaccard = round(retained_total / union_total, 4) if union_total else 1.0

    epistemic_counts = {
        tag: len(pattern.findall(clean_text))
        for tag, pattern in EPISTEMIC_PATTERNS.items()
    }

    flags: list[str] = []

    # Check unbalanced $$ delimiters
    unquoted_clean = _unquote_markdown(clean_text)
    dd_count = len(re.findall(r"(?<!\\)\$\$", unquoted_clean))
    if dd_count % 2 != 0:
        flags.append("unbalanced_display_math")

    if _has_page_anchor_inside_display_math(clean_text):
        flags.append("page_anchor_inside_display_math")

    if FORBIDDEN_UNICODE_RE.search(clean_text):
        flags.append("forbidden_unicode_minus_or_math_alnum")

    if any(UNICODE_MATH_SYMBOL_RE.search(span) for span in (clean_inline + clean_display)):
        flags.append("unicode_math_symbols_in_latex")

    if re.search(r"(?<!\\)\\[\(\)\[\]]", clean_text):
        flags.append("noncanonical_latex_delimiters")

    found_pages = {int(m.group(1)) for m in PAGE_ANCHOR_RE.finditer(clean_text)}
    missing_pages = [p for p in expected_pages if p not in found_pages]
    if missing_pages and expected_pages:
        # Only flag if the raw chunk itself actually contained those anchors
        raw_pages = {int(m.group(1)) for m in PAGE_ANCHOR_RE.finditer(raw_text)}
        truly_lost = [p for p in missing_pages if p in raw_pages]
        if truly_lost:
            flags.append(f"dropped_page_anchors:{truly_lost}")

    if raw_total >= 20:
        drop_ratio = sum(dropped.values()) / raw_total
        if drop_ratio > 0.25:
            flags.append(f"high_math_token_drop:{drop_ratio:.0%}")
        if clean_total > raw_total * 1.45:
            flags.append(f"math_token_expansion:{clean_total}/{raw_total}")

    return ChunkMathDiff(
        raw_inline_math=len(raw_inline),
        clean_inline_math=len(clean_inline),
        raw_display_math=len(raw_display),
        clean_display_math=len(clean_display),
        raw_math_tokens=raw_total,
        clean_math_tokens=clean_total,
        retained_tokens=retained_total,
        dropped_tokens=sum(dropped.values()),
        added_tokens=sum(added.values()),
        token_jaccard=jaccard,
        dropped_sample=[f"{k}x{v}" for k, v in dropped.most_common(8)],
        added_sample=[f"{k}x{v}" for k, v in added.most_common(8)],
        epistemic_tags=epistemic_counts,
        anomaly_flags=flags,
    )


# ---------------------------------------------------------------------------
# Retry Target Resolution & Image Attachment
# ---------------------------------------------------------------------------

def parse_retry_chunks(spec: str | None) -> set[str]:
    if not spec:
        return set()
    targets: set[str] = set()
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if tok.isdigit():
            targets.add(f"chunk_{int(tok):03d}")
        elif re.fullmatch(r"chunk_\d+", tok, re.IGNORECASE):
            num = int(tok.split("_", 1)[1])
            targets.add(f"chunk_{num:03d}")
        else:
            raise SystemExit(f"Invalid --retry-chunks token: {tok!r}")
    return targets


def resolve_retry_chunks_from_audit(
    audit_path: Path,
    chunks_meta: list[dict],
) -> set[str]:
    """Map pages flagged in Stage 4 qa_queue.json (hard errors + CRITICAL/HIGH) back to chunk IDs."""
    audit = read_json(audit_path)
    flagged_pages: set[int] = set()

    for err in audit.get("hard_errors", []):
        for m in re.finditer(r"p\.\s*(\d+)|page\s+(\d+)", str(err), re.IGNORECASE):
            flagged_pages.add(int(m.group(1) or m.group(2)))

    for queue_key in ("primary_queue", "overflow_queue"):
        for item in audit.get(queue_key, []):
            if item.get("risk") in ("CRITICAL", "HIGH") and item.get("page") is not None:
                flagged_pages.add(int(item["page"]))

    targets: set[str] = set()
    for ch in chunks_meta:
        ch_pages = set(ch.get("pages", []))
        if ch_pages & flagged_pages:
            targets.add(ch["chunk_id"])
    return targets


def _ensure_page_pngs(
    pages: list[int],
    pages_dir: Path,
    pdf_path: Path | None,
    dpi: int = 400,
) -> tuple[list[Path], list[str]]:
    """Return existing page PNGs; render missing ones on demand if source PDF & PyMuPDF exist."""
    warnings: list[str] = []
    missing = [p for p in pages if not (pages_dir / f"page_{p:03d}.png").is_file()]
    if missing and pdf_path is not None and pdf_path.is_file():
        try:
            import pymupdf

            pages_dir.mkdir(parents=True, exist_ok=True)
            matrix = pymupdf.Matrix(dpi / 72.0, dpi / 72.0)
            with pymupdf.open(str(pdf_path)) as doc:
                for p in missing:
                    if 1 <= p <= len(doc):
                        pix = doc[p - 1].get_pixmap(matrix=matrix, alpha=False)
                        pix.save(str(pages_dir / f"page_{p:03d}.png"))
        except ImportError:
            warnings.append(f"missing_page_pngs_no_pymupdf:{missing}")

    found: list[Path] = []
    for p in pages:
        png = pages_dir / f"page_{p:03d}.png"
        if png.is_file():
            found.append(png)
        else:
            warnings.append(f"missing_page_png:p.{p}")
    return found, warnings


# ---------------------------------------------------------------------------
# Prompt Rendering & Final Document Stitching
# ---------------------------------------------------------------------------

def build_chunk_tex_ref_context(
    raw_chunk: str,
    tex_ref_map: dict[str, Any] | None,
) -> str:
    """Return a compact read-only reference/citation slice for keys appearing in `raw_chunk`."""
    if not tex_ref_map or not raw_chunk:
        return ""

    labels_map = tex_ref_map.get("labels") or {}
    cites_map = tex_ref_map.get("citations") or {}

    matched_labels: list[tuple[str, str]] = []
    for key, val in labels_map.items():
        if not key:
            continue
        if re.search(rf"(?<![A-Za-z0-9_.:-]){re.escape(str(key))}(?![A-Za-z0-9_.:-])", raw_chunk):
            matched_labels.append((str(key), str(val)))

    matched_cites: list[tuple[str, str]] = []
    for ckey, clbl in cites_map.items():
        if not ckey:
            continue
        if re.search(
            rf"(?:@|\[){re.escape(str(ckey))}(?![A-Za-z0-9_.:+-])",
            raw_chunk,
        ):
            matched_cites.append((str(ckey), str(clbl)))

    if not matched_labels and not matched_cites:
        return ""

    ref_src = str(tex_ref_map.get("ref_map_source") or "none")
    bib_src = str(tex_ref_map.get("bib_source") or "none")
    lines = [
        f"[TeX Reference Map (labels={ref_src}, citations={bib_src}) — use ONLY these verified entries; NEVER invent unmapped numbers]"
    ]
    if matched_labels:
        lines.append("Labels:")
        for k, v in matched_labels:
            lines.append(f"  {k} -> {v}")
    if matched_cites:
        lines.append("Citations:")
        for k, v in matched_cites:
            lines.append(f"  @{k} -> [{v}]")
    return "\n".join(lines)


def render_reconstruct_prompt(
    template: str,
    context_header: str,
    chunk_pages: list[int],
    raw_chunk: str,
) -> str:
    if not chunk_pages:
        pages_label = "unknown"
    elif len(chunk_pages) == 1:
        pages_label = f"p. {chunk_pages[0]}"
    else:
        pages_label = f"p. {chunk_pages[0]}–{chunk_pages[-1]} ({', '.join(str(p) for p in chunk_pages)})"

    out = template.replace("{{CONTEXT_HEADER}}", context_header)
    out = out.replace("{{CHUNK_PAGES}}", pages_label)
    out = out.replace("{{RAW_CHUNK}}", raw_chunk)
    return out


def _yaml_quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _format_page_ranges(pages: list[int]) -> str:
    if not pages:
        return ""
    ordered = sorted(set(int(p) for p in pages))
    ranges: list[str] = []
    start = prev = ordered[0]
    for p in ordered[1:]:
        if p == prev + 1:
            prev = p
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = p
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ", ".join(ranges)


def _infer_ocr_engine(
    work_root: Path,
    model: str,
    runner_display: str = "gemini-cli",
) -> str:
    stage1_log_path = work_root / "stage1_log.json"
    if stage1_log_path.is_file():
        try:
            s1 = read_json(stage1_log_path)
            backend = s1.get("backend")
            td = s1.get("tool_details") or {}
            if backend == "mineru":
                return "mineru-2.5"
            if backend == "tex":
                tool = td.get("tex_tool") or "tex"
                return f"{tool} (tex_source)"
            if backend == "vision":
                dpi = s1.get("rendered_dpi") or 300
                s1_runner = td.get("runner") or "gemini-cli"
                s1_model = td.get("model")
                if s1_model:
                    return f"pymupdf-{dpi}dpi + {s1_runner} ({s1_model})"
                return f"pymupdf-{dpi}dpi + {s1_runner}"
        except Exception:
            pass
    return f"{runner_display} ({model})"


def _summarize_models(models: list[str], fallback: str) -> str:
    unique: list[str] = []
    for m in models:
        if m and m not in unique:
            unique.append(m)
    if not unique:
        return fallback
    if len(unique) == 1:
        return unique[0]
    return f"adaptive ({', '.join(unique)})"


def build_yaml_frontmatter(
    manifest: dict,
    chunks_index: dict,
    generated_at: str,
    model: str,
    ocr_engine: str | None = None,
) -> str:
    pages = manifest.get("selected_pages", [])
    is_tex_only = (
        str(manifest.get("origin") or "") == "tex_source"
        and not str(manifest.get("source_pdf") or "").strip()
    )
    pages_yaml = "unpaginated" if is_tex_only else _format_page_ranges(pages)
    raw_total_pages = manifest.get("total_pages")
    if is_tex_only or raw_total_pages is None:
        total_pages_yaml = "null"
    else:
        total_pages_yaml = str(int(raw_total_pages))
    title_val = str(manifest.get("title") or "")
    raw_authors = manifest.get("authors") or []
    authors_list = [str(a).strip() for a in raw_authors if str(a).strip()]
    authors_yaml = (
        "[" + ", ".join(_yaml_quote(a) for a in authors_list) + "]"
        if authors_list
        else "[]"
    )
    raw_year = manifest.get("year")
    if isinstance(raw_year, int) and not isinstance(raw_year, bool):
        year_yaml = str(raw_year)
    elif isinstance(raw_year, str) and raw_year.strip().isdigit():
        year_yaml = raw_year.strip()
    else:
        year_yaml = "null"
    venue_val = str(manifest.get("venue") or "")
    doi_val = str(manifest.get("doi") or "")
    arxiv_val = str(manifest.get("arxiv_id") or "")
    mr_val = str(manifest.get("mr_number") or "")
    engine_val = ocr_engine or f"gemini-cli ({model})"
    notation_lines = [
        ln.strip()
        for ln in str(chunks_index.get("notation_hints") or "").splitlines()
        if ln.strip()
    ]

    lines = [
        "---",
        f"citekey: {_yaml_quote(str(manifest['citekey']))}",
        f"title: {_yaml_quote(title_val)}",
        f"authors: {authors_yaml}",
        f"year: {year_yaml}",
        f"venue: {_yaml_quote(venue_val)}",
        "identifiers:",
        f"  doi: {_yaml_quote(doi_val)}",
        f"  arxiv: {_yaml_quote(arxiv_val)}",
        f"  mr_number: {_yaml_quote(mr_val)}",
        "source_provenance:",
        f"  origin: {_yaml_quote(str(manifest['origin']))}",
        f"  scan_tier: {_yaml_quote(str(manifest['scan_tier']))}",
        f"  source_sha256: {_yaml_quote(str(manifest['source_sha256']))}",
        f"  pages_extracted: {_yaml_quote(pages_yaml)}",
        f"  pipeline_version: {_yaml_quote(PIPELINE_VERSION)}",
        f"  ocr_engine: {_yaml_quote(engine_val)}",
        f"  source_pdf: {_yaml_quote(Path(manifest['source_pdf']).name if manifest.get('source_pdf') else '')}",
        f"  total_pages: {total_pages_yaml}",
        f"  stage1_sha256: {_yaml_quote(str(chunks_index['source_raw_sha256']))}",
        f"  chunks_count: {chunks_index['total_chunks']}",
        f"  stage3_model: {_yaml_quote(model)}",
        f"  generated_at: {_yaml_quote(generated_at)}",
    ]
    if notation_lines:
        lines.append("notation_conventions:")
        for nl in notation_lines:
            lines.append(f"  - {_yaml_quote(nl)}")
    else:
        lines.append("notation_conventions: []")
    lines.append('qa_status: "raw"')
    lines.append("---")
    return "\n".join(lines)


def build_qa_audit_footer(
    citekey: str,
    generated_at: str,
    total_chunks: int,
    flagged_chunks: list[str],
    epistemic_totals: dict[str, int],
) -> str:
    flagged_str = ", ".join(flagged_chunks) if flagged_chunks else "none"
    return "\n".join(
        [
            "<!-- QA_AUDIT_LOG",
            f"pipeline_version: {PIPELINE_VERSION}",
            f"citekey: {citekey}",
            "qa_status: raw",
            f"stage3_generated_at: {generated_at}",
            f"stage3_chunks: {total_chunks}",
            f"stage3_flagged_chunks: {flagged_str}",
            f"epistemic_illegible: {epistemic_totals.get('ILLEGIBLE', 0)}",
            f"epistemic_uncertain: {epistemic_totals.get('UNCERTAIN', 0)}",
            f"epistemic_sic: {epistemic_totals.get('SIC', 0)}",
            "stage4_passed: pending",
            "reviewer: pending",
            "reviewed_at: pending",
            "-->",
        ]
    )


_FORMAL_DIV_CLASSES = frozenset(
    {"theorem", "lemma", "proposition", "corollary", "definition"}
)
_PANDOC_DIV_OPEN_RE = re.compile(r"^\s*(:{3,})\s+(\S.*?)\s*$")
_PANDOC_DIV_CLOSE_RE = re.compile(r"^\s*(:{3,})\s*$")


def _extract_div_classes(attr_spec: str) -> set[str]:
    spec = attr_spec.strip()
    if spec.startswith("{") and spec.endswith("}"):
        spec = spec[1:-1]
    classes: set[str] = set()
    for tok in spec.split():
        if tok.startswith("."):
            classes.add(tok[1:].lower())
        elif not tok.startswith("#") and "=" not in tok:
            classes.add(tok.lower())
    return classes


def deterministic_normalize_tex_chunk(raw_text: str) -> str:
    """Lightweight deterministic SPEC.md normalization for TeX chunks (--no-llm).

    Preserves all mathematics verbatim (zero silent fixes):
    - Normalizes line endings and remaining \\[...\\] / \\(...\\) delimiters.
    - Replaces Unicode minus U+2212 with ASCII '-' strictly inside math delimiters.
    - Unwraps Pandoc fenced divs (::: theorem ... ::: -> blockquote; ::: proof -> unquoted).
    """
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    # Convert any leftover \[...\] and \(...\) delimiters
    text = re.sub(
        r"(?<!\\)\\\[(.*?)(?<!\\)\\\]",
        lambda m: f"\n$$\n{m.group(1).strip()}\n$$\n",
        text,
        flags=re.DOTALL,
    )
    text = re.sub(
        r"(?<!\\)\\\((.*?)(?<!\\)\\\)",
        lambda m: f"${m.group(1).strip()}$",
        text,
        flags=re.DOTALL,
    )

    # Replace Unicode minus U+2212 inside $$...$$ and $...$ without touching prose
    text = re.sub(
        r"(?<!\\)\$\$(.+?)(?<!\\)\$\$",
        lambda m: "$$" + m.group(1).replace("\u2212", "-") + "$$",
        text,
        flags=re.DOTALL,
    )
    text = re.sub(
        r"(?<!\\)(?<!\$)\$(?!\$)([^$\n]+?)(?<!\\)\$(?!\$)",
        lambda m: "$" + m.group(1).replace("\u2212", "-") + "$",
        text,
    )

    out_lines: list[str] = []
    div_stack: list[tuple[int, bool]] = []  # (colon_count, quote_as_statement)
    in_code_fence = False
    in_display_math = False

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            out_lines.append(line)
            continue
        if in_code_fence:
            out_lines.append(line)
            continue

        # Never treat lines inside $$...$$ as Pandoc div fences
        if not in_display_math:
            m_close = _PANDOC_DIV_CLOSE_RE.match(line)
            if m_close:
                if div_stack:
                    div_stack.pop()
                continue
            m_open = _PANDOC_DIV_OPEN_RE.match(line)
            if m_open:
                classes = _extract_div_classes(m_open.group(2))
                is_formal = bool(classes & _FORMAL_DIV_CLASSES)
                div_stack.append((len(m_open.group(1)), is_formal))
                continue

        # Track $$ state so display blocks inside formal divs stay balanced
        dd_count = len(re.findall(r"(?<!\\)\$\$", line))
        if dd_count % 2 == 1:
            in_display_math = not in_display_math

        quote_active = any(is_formal for _, is_formal in div_stack)
        if quote_active:
            if not stripped:
                out_lines.append(">")
            elif stripped.startswith(">"):
                out_lines.append(line)
            else:
                out_lines.append(f"> {line}")
        else:
            out_lines.append(line)

    normalized = "\n".join(out_lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip() + "\n"


def stitch_clean_chunks(chunk_texts: list[str]) -> str:
    """Concatenate reconstructed chunks cleanly, removing accidental duplicate seam page anchors."""
    stitched: list[str] = []
    last_anchor_seen: int | None = None

    for raw_part in chunk_texts:
        part = raw_part.replace("\r\n", "\n").strip()
        if not part:
            continue

        # If this chunk opens with the exact same <!-- p. X --> anchor that ended the prior chunk, drop duplicate
        lines = part.splitlines()
        if lines and last_anchor_seen is not None:
            m = re.match(r"^\s*<!--\s*p\.\s*(\d+)\s*-->\s*$", lines[0])
            if m and int(m.group(1)) == last_anchor_seen:
                lines = lines[1:]
                while lines and not lines[0].strip():
                    lines = lines[1:]
                part = "\n".join(lines).strip()

        anchors = [int(m.group(1)) for m in PAGE_ANCHOR_RE.finditer(part)]
        if anchors:
            last_anchor_seen = anchors[-1]

        stitched.append(part)

    return "\n\n".join(stitched)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def run_stage3(args: argparse.Namespace) -> Stage3ReconstructLog | None:
    work_root = Path(args.work_dir) / args.citekey
    manifest_path = Path(args.manifest) if args.manifest else (work_root / "manifest.json")
    chunks_dir = (
        Path(args.chunks_dir) if args.chunks_dir else (work_root / "stage2_chunks")
    )
    index_path = chunks_dir / "chunks_index.json"
    prompt_path = Path(args.prompt)

    for req_path, label in (
        (manifest_path, "manifest.json"),
        (index_path, "chunks_index.json"),
        (prompt_path, "stage3_reconstruct.txt"),
    ):
        if not req_path.is_file():
            raise SystemExit(f"Required input not found ({label}): {req_path}")

    manifest = read_json(manifest_path)
    chunks_index = read_json(index_path)
    no_llm = bool(getattr(args, "no_llm", False))
    origin = str(manifest.get("origin") or "")
    if no_llm and origin != "tex_source":
        raise SystemExit(
            f"--no-llm is only supported for TeX sources (origin='tex_source', got {origin!r}). "
            "PDF sources require LLM reconstruction."
        )

    template = "" if no_llm else prompt_path.read_text(encoding="utf-8")

    scan_tier = str(manifest["scan_tier"])
    raw_source_pdf = str(manifest.get("source_pdf") or "").strip()
    pdf_path: Path | None = Path(raw_source_pdf) if raw_source_pdf else None
    pages_dir = work_root / "pages"
    out_chunks_dir = work_root / "stage3_chunks"
    out_chunks_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_root / "stage3_log.json"

    # Load previous Stage 3 log for cache validation
    prior_by_id: dict[str, dict] = {}
    if log_path.is_file():
        try:
            prior_log = read_json(log_path)
            prior_by_id = {c["chunk_id"]: c for c in prior_log.get("chunks", [])}
        except Exception:
            prior_by_id = {}

    runner_cfg = None
    routing_cfg = None
    if not no_llm:
        try:
            runner_cfg = resolve_runner_config(
                runner=args.runner,
                gemini_cmd=args.gemini_cmd,
                model=args.model,
            )
            routing_cfg = load_routing_config(
                args.adaptive_models,
                runner_name=runner_cfg.runner,
            )
        except (GeminiCLIError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc

        for w in runner_cfg.warnings:
            print(f"  [stage3_reconstruct] WARN: {w}")

    triage_path = work_root / "triage_profile.json"
    triage_pages = index_triage_pages(
        read_json(triage_path) if triage_path.is_file() else None
    )

    tex_ref_map: dict[str, Any] | None = None
    tex_ref_map_path = work_root / "tex_ref_map.json"
    if tex_ref_map_path.is_file():
        try:
            tex_ref_map = read_json(tex_ref_map_path)
        except Exception:
            tex_ref_map = None

    chunks_meta: list[dict] = chunks_index["chunks"]
    manual_targets = parse_retry_chunks(args.retry_chunks)
    audit_targets: set[str] = set()
    if args.retry_from_audit:
        audit_targets = resolve_retry_chunks_from_audit(
            Path(args.retry_from_audit), chunks_meta
        )
        print(
            f"[stage3_reconstruct] mapped {len(audit_targets)} chunk(s) from audit: "
            f"{sorted(audit_targets)}"
        )
    retry_targets = manual_targets | audit_targets

    attach_policy = "never" if no_llm else args.attach_images
    if no_llm:
        runner_display = "none"
        default_model_label = "deterministic-no-llm"
        mode_desc = "deterministic-no-llm"
    else:
        assert runner_cfg is not None
        runner_display = runner_cfg.display_name
        default_model_label = runner_cfg.model_label
        mode_desc = (
            f"adaptive ({routing_cfg.source})"
            if routing_cfg is not None
            else runner_cfg.model_label
        )
    print(
        f"[stage3_reconstruct] citekey={args.citekey} chunks={len(chunks_meta)} "
        f"tier={scan_tier} attach_images={attach_policy} "
        f"runner={runner_display} model={mode_desc}"
    )

    records: list[ChunkReconstructRecord] = []
    clean_texts: list[str] = []
    flagged_chunks: list[str] = []
    epistemic_totals = {"ILLEGIBLE": 0, "UNCERTAIN": 0, "SIC": 0}
    models_seen: list[str] = []

    for ch in chunks_meta:
        chunk_id: str = ch["chunk_id"]
        idx: int = int(ch["index"])
        pages: list[int] = list(ch.get("pages", []))
        raw_path = chunks_dir / ch["filename"]
        raw_text = raw_path.read_text(encoding="utf-8")
        raw_sha = sha256_text(raw_text)
        prior_rec = prior_by_id.get(chunk_id) or {}

        clean_path = out_chunks_dir / f"{chunk_id}.md"
        prompt_out_path = out_chunks_dir / f"{chunk_id}.prompt.txt"

        should_retry = (
            args.force
            or (chunk_id in retry_targets)
            or (not clean_path.is_file())
            or (prior_rec.get("raw_chunk_sha256") != raw_sha)
        )

        # Attach page PNGs if policy matches, OR on explicit retry when images exist
        want_images = (
            attach_policy == "always"
            or (attach_policy == "tier-c" and scan_tier == "C")
            or (chunk_id in retry_targets and attach_policy != "never")
        )

        attached_imgs: list[Path] = []
        chunk_warnings: list[str] = []
        if want_images and pages:
            attached_imgs, img_warns = _ensure_page_pngs(pages, pages_dir, pdf_path)
            chunk_warnings.extend(img_warns)
            if len(attached_imgs) > 6:
                chunk_warnings.append(
                    f"many_attached_images:{len(attached_imgs)}_pages_in_single_chunk"
                )

        routing_dict: dict[str, Any] | None = None
        if no_llm:
            call_model: str | None = None
            call_model_label = "deterministic-no-llm"
        elif routing_cfg is not None:
            decision = route_stage3_chunk(
                chunk_meta=ch,
                raw_chunk_text=raw_text,
                scan_tier=scan_tier,
                triage_pages_by_num=triage_pages,
                config=routing_cfg,
                attached_image_count=len(attached_imgs),
                is_audit_retry=(chunk_id in audit_targets),
                is_manual_retry=(chunk_id in manual_targets),
                prior_record=prior_rec or None,
            )
            call_model = decision.model
            call_model_label = decision.model
            routing_dict = decision.to_dict()
        else:
            assert runner_cfg is not None
            call_model = runner_cfg.effective_model
            call_model_label = runner_cfg.model_label

        rendered_prompt = ""
        if not no_llm:
            base_ctx = str(ch.get("context_header", "") or "").strip()
            ref_ctx = build_chunk_tex_ref_context(raw_text, tex_ref_map)
            combined_ctx = "\n\n".join(p for p in (base_ctx, ref_ctx) if p)
            rendered_prompt = render_reconstruct_prompt(
                template=template,
                context_header=combined_ctx,
                chunk_pages=pages,
                raw_chunk=raw_text,
            )
            if args.save_prompts or args.dry_run:
                prompt_out_path.write_text(rendered_prompt, encoding="utf-8", newline="\n")

        if args.dry_run:
            action = "WOULD_RUN" if should_retry else "WOULD_REUSE"
            route_note = (
                f" tier={routing_dict['tier']} model={call_model_label} reasons={routing_dict['reasons']}"
                if routing_dict
                else f" model={call_model_label}"
            )
            print(
                f"  [dry-run] {chunk_id} ({action}) pages={pages}{route_note} "
                f"images={[p.name for p in attached_imgs]}"
            )
            continue

        retries_used = 0
        if should_retry:
            if no_llm:
                print(
                    f"  [stage3_reconstruct] normalizing {chunk_id}/{len(chunks_meta)} "
                    f"pages={pages} deterministically (--no-llm)...",
                    flush=True,
                )
                clean_text = deterministic_normalize_tex_chunk(raw_text)
                write_text_atomic(clean_path, clean_text)
                recorded_model = "deterministic-no-llm"
                recorded_routing = None
            else:
                assert runner_cfg is not None
                img_note = f" +{len(attached_imgs)} img" if attached_imgs else ""
                tier_prefix = f"[{routing_dict['tier']}] " if routing_dict else ""
                print(
                    f"  [stage3_reconstruct] running {chunk_id}/{len(chunks_meta)} "
                    f"pages={pages}{img_note} {tier_prefix}via {runner_cfg.display_name} ({call_model_label})...",
                    flush=True,
                )
                try:
                    res = invoke_gemini_cli(
                        prompt=rendered_prompt,
                        image_paths=attached_imgs,
                        gemini_cmd=runner_cfg.base_cmd,
                        runner=runner_cfg.runner,
                        model=call_model,
                        override_embedded_model=bool(routing_cfg is not None or runner_cfg.model_explicit),
                        cwd=REPO_ROOT,
                        timeout_sec=args.timeout,
                        max_retries=args.max_retries,
                    )
                except GeminiCLIError as exc:
                    raise SystemExit(str(exc)) from exc
                clean_text = res.text.replace("\r\n", "\n").strip() + "\n"
                write_text_atomic(clean_path, clean_text)
                retries_used = res.retries_used
                recorded_model = res.effective_model
                recorded_routing = routing_dict
        else:
            clean_text = clean_path.read_text(encoding="utf-8")
            prior_imgs = prior_rec.get("attached_images", [])
            attached_imgs = [Path(p) for p in prior_imgs]
            recorded_model = str(prior_rec.get("model") or call_model_label)
            recorded_routing = prior_rec.get("routing")
            chunk_warnings = list(prior_rec.get("warnings") or [])
            print(
                f"  [stage3_reconstruct] reusing cached {chunk_id} "
                f"(pages={pages}, model={recorded_model})"
            )

        models_seen.append(recorded_model)
        math_diff = compute_chunk_math_diff(raw_text, clean_text, pages)
        for tag, cnt in math_diff.epistemic_tags.items():
            epistemic_totals[tag] = epistemic_totals.get(tag, 0) + cnt
        if math_diff.anomaly_flags:
            flagged_chunks.append(chunk_id)
            print(
                f"    WARN {chunk_id}: jaccard={math_diff.token_jaccard:.2f} "
                f"flags={math_diff.anomaly_flags}"
            )

        clean_texts.append(clean_text)
        records.append(
            ChunkReconstructRecord(
                chunk_id=chunk_id,
                index=idx,
                pages=pages,
                raw_chunk_sha256=raw_sha,
                clean_filename=clean_path.name,
                clean_chunk_sha256=sha256_text(clean_text),
                attached_images=[p.as_posix() for p in attached_imgs],
                model=recorded_model,
                retries_used=retries_used,
                math_diff=math_diff,
                warnings=chunk_warnings,
                routing=recorded_routing,
            )
        )

    if args.dry_run:
        print("[stage3_reconstruct] dry-run complete; no stage3_clean.md written.")
        return None

    now = utc_now_iso()
    summary_model = _summarize_models(models_seen, default_model_label)
    ocr_engine = _infer_ocr_engine(work_root, summary_model, runner_display=runner_display)
    frontmatter = build_yaml_frontmatter(
        manifest, chunks_index, now, summary_model, ocr_engine=ocr_engine
    )
    body = stitch_clean_chunks(clean_texts)
    footer = build_qa_audit_footer(
        citekey=args.citekey,
        generated_at=now,
        total_chunks=len(records),
        flagged_chunks=flagged_chunks,
        epistemic_totals=epistemic_totals,
    )

    final_md = f"{frontmatter}\n\n{body}\n\n{footer}\n"
    out_md_path = Path(args.out) if args.out else (work_root / "stage3_clean.md")
    write_text_atomic(out_md_path, final_md)

    log = Stage3ReconstructLog(
        citekey=args.citekey,
        source_chunks_index=str(index_path.resolve()),
        output_md=str(out_md_path.resolve()),
        output_sha256=sha256_file(out_md_path),
        scan_tier=scan_tier,  # type: ignore[arg-type]
        image_attachment_policy=attach_policy,
        model=summary_model,
        run_at=now,
        pipeline_version=PIPELINE_VERSION,
        total_chunks=len(records),
        flagged_chunks=flagged_chunks,
        chunks=records,
        runner=runner_display,
        routing_policy=routing_cfg.to_policy_dict("stage3") if routing_cfg else None,
    )
    write_json(log_path, log.to_dict())

    print(f"  wrote: {out_md_path} ({len(final_md):,} chars)")
    print(f"  wrote: {log_path}")
    if flagged_chunks:
        print(
            f"  math-diff anomalies in {len(flagged_chunks)} chunk(s): {flagged_chunks} "
            f"(retry with --retry-chunks \"{','.join(flagged_chunks)}\")"
        )
    return log


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scripts.stage3_reconstruct",
        description="Stage 3: Reconstruct Stage 2 chunks via Gemini CLI, log math diffs, and stitch stage3_clean.md.",
    )
    p.add_argument("--citekey", required=True, help="Paper citekey matching work/<citekey>/.")
    p.add_argument("--work-dir", default="work", help="Base working directory (default: work).")
    p.add_argument("--manifest", default=None, help="Optional explicit path to manifest.json.")
    p.add_argument("--chunks-dir", default=None, help="Optional path to stage2_chunks directory.")
    p.add_argument("--out", default=None, help="Output path (default: work/<citekey>/stage3_clean.md).")
    p.add_argument("--prompt", default=str(DEFAULT_PROMPT_PATH), help="Path to stage3_reconstruct.txt.")
    p.add_argument(
        "--attach-images",
        choices=["tier-c", "always", "never"],
        default="tier-c",
        help="Attach page_XXX.png scans to Stage 3 LLM calls (default: tier-c).",
    )
    p.add_argument(
        "--retry-chunks",
        default=None,
        help="Comma-separated chunk numbers or IDs to re-run, e.g. '3,7' or 'chunk_003,chunk_007'.",
    )
    p.add_argument(
        "--retry-from-audit",
        default=None,
        help="Path to Stage 4 qa_queue.json; automatically retries chunks overlapping hard errors / CRITICAL / HIGH pages.",
    )
    p.add_argument(
        "--runner",
        choices=["gemini", "agy", "custom"],
        default=None,
        help="LLM CLI runner profile (default: MATH2MD_RUNNER or inferred from --gemini-cmd / gemini).",
    )
    p.add_argument(
        "--gemini-cmd",
        "--llm-cmd",
        dest="gemini_cmd",
        default=None,
        help="LLM CLI command (default: MATH2MD_LLM_CMD or runner profile command).",
    )
    p.add_argument(
        "--model",
        default=None,
        help="LLM model ID (default: MATH2MD_MODEL, embedded CLI flag, or the CLI's own default).",
    )
    p.add_argument(
        "--adaptive-models",
        default=None,
        metavar="PATH",
        help="Opt-in deterministic per-chunk model routing: path to a JSON tier-map file (see models.example.json; env: MATH2MD_ADAPTIVE_MODELS).",
    )
    p.add_argument("--timeout", type=int, default=300, help="Per-chunk timeout in seconds (default: 300).")
    p.add_argument("--max-retries", type=int, default=3, help="Max retries per chunk (default: 3).")
    p.add_argument(
        "--no-llm",
        action="store_true",
        help="Opt-in deterministic normalization without calling an LLM (TeX sources only; by default Stage 3 uses the LLM to normalize exotic LaTeX macros to SPEC.md).",
    )
    p.add_argument("--force", action="store_true", help="Re-run all chunks, ignoring cached Stage 3 outputs.")
    p.add_argument("--save-prompts", action="store_true", help="Persist rendered chunk_XXX.prompt.txt files.")
    p.add_argument("--dry-run", action="store_true", help="Render prompts and report plan without calling LLM.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_stage3(args)
    except GeminiCLIError as exc:
        raise SystemExit(str(exc)) from exc
    return 0


if __name__ == "__main__":
    sys.exit(main())
