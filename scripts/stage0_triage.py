"""Stage 0: PDF & arXiv Triage Profiler for math2md.

Usage (from repo root):
    python -m scripts.stage0_triage path/to/paper.pdf --citekey smith1984
    python -m scripts.stage0_triage path/to/paper.pdf --citekey smith1984 --pages "1-5,18-27" --arxiv-id 2301.01234
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Literal

from math2md.contracts import (
    PIPELINE_VERSION,
    PageScanMetrics,
    PaperManifest,
    ScanTier,
    TriageProfile,
    read_json,
    sha256_file,
    utc_now_iso,
    write_json,
)

OriginType = Literal["tex_source", "born_digital_pdf", "scanned_pdf"]

# arXiv ID patterns: modern (YYMM.NNNNN[vN]) or legacy (archive[.subj]/YYMMNNN[vN])
ARXIV_ID_RE = re.compile(
    r"(?:https?://arxiv\.org/(?:abs|pdf|e-print)/|arXiv:)?\s*"
    r"([a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?|\d{4}\.\d{4,5}(?:v\d+)?)",
    re.IGNORECASE,
)

TEX_CONTENT_TYPES = (
    "application/x-eprint-tar",
    "application/x-eprint",
    "application/gzip",
    "application/x-gzip",
    "application/x-tex",
    "text/x-tex",
    "text/plain",
)

PDF_METADATA_JUNK_SUBSTRINGS = (
    "tex output",
    "dvips",
    "microsoft word",
    "acrobat",
    "scanned",
    "untitled",
    "pdftex",
    "pdfwriter",
    "ghostscript",
    "latex",
)

PDF_METADATA_JUNK_EXT_RE = re.compile(
    r"\.(?:pdf|dvi|tex|ps|eps|docx?|tiff?|png|jpe?g)\s*$",
    re.IGNORECASE,
)


def _is_sane_pdf_metadata(value: str | None) -> bool:
    """Reject blank, filename-like, or TeX/scanner/editor junk PDF metadata strings."""
    if not value:
        return False
    cleaned = " ".join(str(value).split()).strip()
    if len(cleaned) < 2 or len(cleaned) > 300:
        return False
    lower = cleaned.lower()
    if any(junk in lower for junk in PDF_METADATA_JUNK_SUBSTRINGS):
        return False
    if PDF_METADATA_JUNK_EXT_RE.search(cleaned):
        return False
    if re.match(r"^[a-zA-Z]:\\", cleaned) or re.match(r"^(?:scan|img|doc|page)[-_ ]*\d+$", lower):
        return False
    return True


def _parse_authors(
    repeatable_authors: list[str] | None = None,
    semicolon_authors: str | None = None,
) -> list[str]:
    """Parse author names without splitting on commas (preserves 'Last, First' format)."""
    result: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        cleaned = " ".join(raw.split()).strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)

    for item in repeatable_authors or []:
        _add(item)
    if semicolon_authors:
        for part in semicolon_authors.split(";"):
            _add(part)
    return result


def _extract_pdf_bib_fallback(metadata: dict | None) -> tuple[str, list[str]]:
    """Conservatively extract (title, authors) fallback from PyMuPDF doc.metadata."""
    if not metadata:
        return "", []
    raw_title = metadata.get("title")
    title = " ".join(str(raw_title).split()).strip() if _is_sane_pdf_metadata(raw_title) else ""

    raw_author = metadata.get("author")
    authors: list[str] = []
    if _is_sane_pdf_metadata(raw_author):
        # Split on ';' or ' and ' only (never ',' so 'Last, First' stays intact)
        for seg in re.split(r";|\s+and\s+", str(raw_author)):
            cleaned = " ".join(seg.split()).strip()
            if _is_sane_pdf_metadata(cleaned) and cleaned not in authors:
                authors.append(cleaned)
    return title, authors


def _resolve_bibliographic_metadata(
    args: argparse.Namespace,
    pdf_metadata: dict | None,
) -> dict[str, object]:
    """Merge bibliographic fields with precedence: CLI flags > --meta-json > sane PDF metadata."""
    meta_file_data: dict = {}
    if getattr(args, "meta_json", None):
        mp = Path(args.meta_json)
        if not mp.is_file():
            raise SystemExit(f"--meta-json file not found: {mp}")
        loaded = read_json(mp)
        if not isinstance(loaded, dict):
            raise SystemExit(f"--meta-json must contain a JSON object: {mp}")
        meta_file_data = loaded

    pdf_title, pdf_authors = _extract_pdf_bib_fallback(pdf_metadata)

    # Title
    cli_title = (getattr(args, "title", None) or "").strip()
    file_title = str(meta_file_data.get("title") or "").strip()
    title = cli_title or file_title or pdf_title

    # Authors (CLI repeatable --author / semicolon --authors > meta-json > PDF fallback)
    cli_authors = _parse_authors(
        getattr(args, "author", None),
        getattr(args, "authors", None),
    )
    raw_file_authors = meta_file_data.get("authors")
    if isinstance(raw_file_authors, list):
        file_authors = _parse_authors([str(a) for a in raw_file_authors])
    elif isinstance(raw_file_authors, str):
        file_authors = _parse_authors(semicolon_authors=raw_file_authors)
    else:
        file_authors = []
    authors = cli_authors or file_authors or pdf_authors

    # Year
    cli_year = getattr(args, "year", None)
    file_year = meta_file_data.get("year")
    year: int | None = None
    if cli_year is not None:
        year = int(cli_year)
    elif file_year is not None and str(file_year).strip():
        try:
            year = int(file_year)
        except (TypeError, ValueError) as exc:
            raise SystemExit(f"Invalid year in --meta-json: {file_year!r}") from exc

    venue = (getattr(args, "venue", None) or "").strip() or str(meta_file_data.get("venue") or "").strip()
    doi = (getattr(args, "doi", None) or "").strip() or str(meta_file_data.get("doi") or "").strip()
    mr_number = (
        (getattr(args, "mr_number", None) or "").strip()
        or str(meta_file_data.get("mr_number") or "").strip()
    )
    file_arxiv = str(meta_file_data.get("arxiv_id") or meta_file_data.get("arxiv") or "").strip() or None

    return {
        "title": title,
        "authors": authors,
        "year": year,
        "venue": venue,
        "doi": doi,
        "mr_number": mr_number,
        "file_arxiv": file_arxiv,
    }


def parse_page_spec(spec: str | None, total_pages: int) -> list[int]:
    """Parse 1-indexed page ranges like '1-5,18-27' into a sorted, deduplicated list."""
    if total_pages < 1:
        raise ValueError(f"PDF reports invalid page count: {total_pages}")

    if spec is None or not spec.strip() or spec.strip().lower() == "all":
        return list(range(1, total_pages + 1))

    pages: set[int] = set()
    for raw_token in spec.split(","):
        token = raw_token.strip()
        if not token:
            continue
        if "-" in token:
            parts = token.split("-", 1)
            if len(parts) != 2 or not parts[0].strip().isdigit():
                raise ValueError(f"Invalid page range token: {token!r}")
            start = int(parts[0].strip())
            end_str = parts[1].strip().lower()
            end = total_pages if end_str in ("", "end") else int(end_str)
            if start < 1 or end > total_pages or start > end:
                raise ValueError(
                    f"Page range {token!r} out of bounds for {total_pages}-page PDF."
                )
            pages.update(range(start, end + 1))
        else:
            if not token.isdigit():
                raise ValueError(f"Invalid page number token: {token!r}")
            page_num = int(token)
            if page_num < 1 or page_num > total_pages:
                raise ValueError(
                    f"Page {page_num} out of bounds for {total_pages}-page PDF."
                )
            pages.add(page_num)

    if not pages:
        raise ValueError(f"No valid pages parsed from --pages={spec!r}")
    return sorted(pages)


def normalize_arxiv_id(raw_id: str | None) -> str | None:
    if not raw_id:
        return None
    match = ARXIV_ID_RE.search(raw_id.strip())
    if not match:
        raise ValueError(f"Could not parse arXiv identifier from {raw_id!r}")
    return match.group(1)


def check_arxiv_tex_source(
    arxiv_id: str,
    timeout: float = 15.0,
    download_dir: Path | None = None,
) -> tuple[bool, str, str]:
    """Check whether arXiv serves a TeX/source bundle (vs PDF-only) at /e-print/.

    Returns (tex_available, url, status_message).
    """
    url = f"https://arxiv.org/e-print/{arxiv_id}"
    headers = {"User-Agent": f"math2md/{PIPELINE_VERSION} (academic-pdf-triage)"}

    def _probe(method: str) -> tuple[int, str, bytes]:
        req = urllib.request.Request(url, headers=headers, method=method)
        if method == "GET" and download_dir is None:
            req.add_header("Range", "bytes=0-1023")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            body = resp.read() if download_dir is not None else resp.read(16)
            return resp.status, ctype, body

    try:
        try:
            if download_dir is not None:
                status, ctype, body = _probe("GET")
            else:
                status, ctype, body = _probe("HEAD")
        except urllib.error.HTTPError as exc:
            if exc.code == 405 and download_dir is None:
                status, ctype, body = _probe("GET")
            else:
                raise
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return False, url, f"arXiv check skipped/failed ({exc})"

    if status not in (200, 206):
        return False, url, f"arXiv returned HTTP {status}"

    if "application/pdf" in ctype or body.startswith(b"%PDF-"):
        return False, url, "arXiv e-print is PDF-only (no .tex source)"

    is_tex = any(ct in ctype for ct in TEX_CONTENT_TYPES) or (
        body.startswith(b"\x1f\x8b")  # gzipped tar or tex
    )
    if not is_tex:
        return False, url, f"arXiv returned unexpected Content-Type: {ctype!r}"

    if download_dir is not None and body:
        download_dir.mkdir(parents=True, exist_ok=True)
        ext = ".tar.gz" if ("tar" in ctype or body.startswith(b"\x1f\x8b")) else ".tex"
        safe_id = arxiv_id.replace("/", "_")
        out_path = download_dir / f"{safe_id}{ext}"
        out_path.write_bytes(body)
        return True, url, f"arXiv .tex source available and downloaded to {out_path.as_posix()}"

    return True, url, f"arXiv .tex source available (Content-Type: {ctype})"


def _compute_printable_ratio(text: str) -> tuple[int, float]:
    """Count non-whitespace chars and fraction that are clean printable Unicode."""
    non_ws = [ch for ch in text if not ch.isspace()]
    if not non_ws:
        return 0, 1.0
    good = 0
    for ch in non_ws:
        cp = ord(ch)
        # Reject replacement char, C0/C1 controls, and Private Use Area (broken ToUnicode)
        if cp == 0xFFFD or cp < 0x20 or (0x7F <= cp <= 0x9F) or (0xE000 <= cp <= 0xF8FF):
            continue
        if ch.isprintable():
            good += 1
    return len(non_ws), round(good / len(non_ws), 4)


def _profile_page(pymupdf_mod, page, page_number: int) -> PageScanMetrics:
    rect = page.rect
    page_area = max(float(rect.width * rect.height), 1.0)

    raw_text = page.get_text("text") or ""
    char_count, printable_ratio = _compute_printable_ratio(raw_text)

    # Image coverage & effective scan DPI (ignoring tiny logos < 5% page area)
    img_infos = page.get_image_info(xrefs=True)
    covered_area = 0.0
    large_dpis: list[float] = []
    for info in img_infos:
        bbox = pymupdf_mod.Rect(info["bbox"]) & rect
        if bbox.is_empty:
            continue
        area = float(bbox.width * bbox.height)
        covered_area += area
        if area / page_area >= 0.05:
            w_in = max(bbox.width / 72.0, 1e-6)
            h_in = max(bbox.height / 72.0, 1e-6)
            px_w = float(info.get("width", 0))
            px_h = float(info.get("height", 0))
            if px_w > 0 and px_h > 0:
                large_dpis.append(min(px_w / w_in, px_h / h_in))

    image_coverage = round(min(1.0, covered_area / page_area), 4)
    effective_dpi = round(min(large_dpis), 1) if large_dpis else None

    # Detect Type 3 bitmap fonts (common in 1980s-1990s dvips math PDFs)
    fonts = page.get_fonts(full=False)
    type3_count = sum(1 for f in fonts if len(f) >= 3 and str(f[2]).lower() == "type3")

    # Detect non-axis-aligned text lines (OCR skew indicator)
    skewed_lines = 0
    text_dict = page.get_text("dict")
    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            dx, dy = line.get("dir", (1.0, 0.0))
            # Axis-aligned means either |dx| ~ 1 or |dy| ~ 1
            if max(abs(dx), abs(dy)) < 0.995:
                skewed_lines += 1

    rotation = int(page.rotation) % 360
    flags: list[str] = []
    if rotation != 0:
        flags.append(f"rotated_{rotation}deg")
    if image_coverage >= 0.65:
        flags.append("full_page_raster")
    if effective_dpi is not None and effective_dpi < 200:
        flags.append("low_dpi")
    if char_count > 30 and printable_ratio < 0.90:
        flags.append("garbled_text_layer")
    if type3_count > 0:
        flags.append("type3_bitmap_fonts")
    if skewed_lines >= 3:
        flags.append("skewed_text_lines")

    return PageScanMetrics(
        page=page_number,
        width_pt=round(float(rect.width), 1),
        height_pt=round(float(rect.height), 1),
        text_char_count=char_count,
        printable_ratio=printable_ratio,
        image_count=len(img_infos),
        image_coverage_ratio=image_coverage,
        effective_dpi=effective_dpi,
        rotation_deg=rotation,
        type3_font_count=type3_count,
        skewed_text_lines=skewed_lines,
        flags=flags,
    )


def classify_pdf(
    page_metrics: list[PageScanMetrics],
    arxiv_tex_available: bool,
    has_local_tex: bool,
) -> tuple[OriginType, ScanTier, list[str]]:
    """Classify document origin and ScanTier (A/B/C) with explicit rationale."""
    reasons: list[str] = []
    n = max(len(page_metrics), 1)

    med_chars = statistics.median([p.text_char_count for p in page_metrics])
    text_pages = [p for p in page_metrics if p.text_char_count >= 30]
    med_printable = (
        statistics.median([p.printable_ratio for p in text_pages]) if text_pages else 0.0
    )
    med_img_cov = statistics.median([p.image_coverage_ratio for p in page_metrics])
    dpis = [p.effective_dpi for p in page_metrics if p.effective_dpi is not None]
    min_dpi = min(dpis) if dpis else None
    med_dpi = statistics.median(dpis) if dpis else None

    full_raster_ratio = sum(1 for p in page_metrics if p.image_coverage_ratio >= 0.60) / n
    type3_ratio = sum(1 for p in page_metrics if p.type3_font_count > 0) / n
    rotated_ratio = sum(1 for p in page_metrics if p.rotation_deg != 0) / n
    skewed_ratio = sum(1 for p in page_metrics if p.skewed_text_lines >= 3) / n

    # 1. Origin classification
    if has_local_tex or arxiv_tex_available:
        origin: OriginType = "tex_source"
        reasons.append(
            "TeX source available (local or arXiv e-print); eligible for deterministic fast path."
        )
    elif med_img_cov >= 0.55 or full_raster_ratio >= 0.50 or (med_chars < 60 and dpis):
        origin = "scanned_pdf"
        reasons.append(
            f"Scanned PDF detected (median image coverage={med_img_cov:.2f}, "
            f"full-raster pages={full_raster_ratio:.0%})."
        )
    else:
        origin = "born_digital_pdf"
        reasons.append(
            f"Born-digital PDF detected (median chars/page={med_chars:.0f}, "
            f"median image coverage={med_img_cov:.2f})."
        )

    # 2. ScanTier classification (A = clean digital/TeX, B = crisp scan / minor font issues, C = degraded/low-DPI)
    if origin == "tex_source":
        tier: ScanTier = "A"
        reasons.append("Tier A assigned because TeX source bypasses OCR degradation.")
        return origin, tier, reasons

    if origin == "born_digital_pdf":
        if type3_ratio >= 0.30:
            tier = "B"
            reasons.append(
                f"Tier B: {type3_ratio:.0%} of pages use Type 3 bitmap fonts (legacy TeX/dvips); "
                "visual OCR recommended over raw text extraction."
            )
        elif med_printable < 0.85:
            tier = "C"
            reasons.append(
                f"Tier C: broken font/ToUnicode encoding (median printable ratio={med_printable:.2f})."
            )
        elif med_printable < 0.96 or med_chars < 150:
            tier = "B"
            reasons.append(
                f"Tier B: born-digital with imperfect text layer "
                f"(printable={med_printable:.2f}, median chars={med_chars:.0f})."
            )
        else:
            tier = "A"
            reasons.append(
                f"Tier A: clean born-digital text layer (printable={med_printable:.2f})."
            )
        return origin, tier, reasons

    # Scanned PDF tiering
    if min_dpi is not None and (min_dpi < 175 or (med_dpi is not None and med_dpi < 200)):
        tier = "C"
        reasons.append(
            f"Tier C: low-resolution scan (median DPI={med_dpi:.0f}, min DPI={min_dpi:.0f}); "
            "Stage 3 should attach page PNGs."
        )
    elif rotated_ratio >= 0.15 or skewed_ratio >= 0.25:
        tier = "C"
        reasons.append(
            f"Tier C: scan geometry issues (rotated={rotated_ratio:.0%}, skewed={skewed_ratio:.0%})."
        )
    elif med_dpi is None:
        tier = "C"
        reasons.append("Tier C: scanned PDF with unknown image DPI; defaulting conservatively.")
    elif med_dpi >= 280 and (min_dpi is None or min_dpi >= 240):
        tier = "B"
        reasons.append(
            f"Tier B: clean high-DPI scan (median DPI={med_dpi:.0f}, min DPI={min_dpi:.0f})."
        )
    else:
        tier = "C"
        reasons.append(
            f"Tier C: mid-to-low DPI scan (median DPI={med_dpi:.0f}, min DPI={min_dpi:.0f}); "
            "attaching page scans during Stage 3 is recommended for dense math."
        )

    return origin, tier, reasons


_TEX_ARCHIVE_SUFFIXES = (".tar.gz", ".tgz", ".tar", ".gz")


def _is_tex_source_path(path: Path) -> bool:
    """Return True if path is a .tex file, TeX archive, or directory containing TeX files."""
    if path.is_dir():
        return True
    if not path.is_file():
        return False
    lower = path.name.lower()
    return lower.endswith(".tex") or lower.endswith(_TEX_ARCHIVE_SUFFIXES)


def _sha256_source(path: Path) -> str:
    """Compute a deterministic SHA-256 for a single file or a directory of TeX files."""
    if path.is_file():
        return sha256_file(path)
    import hashlib

    digest = hashlib.sha256()
    files = sorted(p for p in path.rglob("*") if p.is_file())
    for fp in files:
        rel = fp.relative_to(path).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(fp).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _resolve_optional_companion_file(raw: str | None, flag_name: str) -> str | None:
    if not raw:
        return None
    p = Path(raw).resolve()
    if not p.is_file():
        raise SystemExit(f"{flag_name} file not found: {p}")
    return str(p)


def run_triage(args: argparse.Namespace) -> tuple[PaperManifest, TriageProfile]:
    input_path = Path(args.pdf).resolve()
    if not input_path.exists():
        raise SystemExit(f"Input file not found: {input_path}")

    resolved_aux_path = _resolve_optional_companion_file(getattr(args, "aux", None), "--aux")
    resolved_bbl_path = _resolve_optional_companion_file(getattr(args, "bbl", None), "--bbl")
    resolved_bib_path = _resolve_optional_companion_file(getattr(args, "bib", None), "--bib")

    work_root = Path(args.work_dir) / args.citekey
    work_root.mkdir(parents=True, exist_ok=True)

    # Direct TeX-only mode: positional input is a .tex file, TeX archive, or TeX directory
    if _is_tex_source_path(input_path):
        if args.tex_path and Path(args.tex_path).resolve() != input_path:
            raise SystemExit(
                "Positional input is already a TeX source; omit --tex-path or pass a PDF as the positional input."
            )
        source_sha = _sha256_source(input_path)
        bib = _resolve_bibliographic_metadata(args, {})
        arxiv_id = normalize_arxiv_id(args.arxiv_id or bib["file_arxiv"])  # type: ignore[arg-type]
        reasons = [
            "TeX-only input provided directly (no companion PDF); bypassing PDF triage and PyMuPDF.",
            "Tier A assigned because TeX source bypasses OCR degradation.",
        ]
        if args.pages and str(args.pages).strip().lower() != "all":
            reasons.append(
                f"Note: --pages '{args.pages}' ignored for TeX-only input (TeX source has no physical PDF pages)."
            )
        final_tier: ScanTier = args.tier if args.tier else "A"
        if args.tier and args.tier != "A":
            reasons.append(f"Manual override applied: ScanTier A -> {final_tier}.")

        now = utc_now_iso()
        notes_parts = [args.notes.strip()] if args.notes else []
        notes_parts.append(" | ".join(reasons))
        combined_notes = " ; ".join(p for p in notes_parts if p)

        manifest = PaperManifest(
            citekey=args.citekey,
            source_pdf="",
            source_sha256=source_sha,
            total_pages=None,
            selected_pages=[1],
            scan_tier=final_tier,
            origin="tex_source",
            created_at=now,
            pipeline_version=PIPELINE_VERSION,
            arxiv_id=arxiv_id,
            tex_path=str(input_path),
            aux_path=resolved_aux_path,
            bbl_path=resolved_bbl_path,
            bib_path=resolved_bib_path,
            notes=combined_notes,
            title=str(bib["title"]),
            authors=list(bib["authors"]),  # type: ignore[arg-type]
            year=bib["year"],  # type: ignore[arg-type]
            venue=str(bib["venue"]),
            doi=str(bib["doi"]),
            mr_number=str(bib["mr_number"]),
        )
        profile = TriageProfile(
            citekey=args.citekey,
            source_pdf="",
            source_sha256=source_sha,
            run_at=now,
            pipeline_version=PIPELINE_VERSION,
            arxiv_id=arxiv_id,
            arxiv_tex_available=False,
            arxiv_tex_url=None,
            sampled_pages=[],
            median_chars_per_page=0.0,
            median_printable_ratio=1.0,
            median_image_coverage=0.0,
            min_effective_dpi=None,
            median_effective_dpi=None,
            type3_page_ratio=0.0,
            recommended_origin="tex_source",
            recommended_tier="A",
            reasons=reasons,
            pages=[],
        )

        manifest_path = work_root / "manifest.json"
        profile_path = work_root / "triage_profile.json"
        write_json(manifest_path, manifest.to_dict())
        write_json(profile_path, profile.to_dict())

        print(f"[stage0_triage] citekey={manifest.citekey} mode=tex-only tex_path={input_path}")
        print(f"  origin={manifest.origin}  scan_tier={manifest.scan_tier} (recommended=A)")
        for r in reasons:
            print(f"  - {r}")
        print(f"  wrote: {manifest_path}")
        print(f"  wrote: {profile_path}")
        return manifest, profile

    if not input_path.is_file():
        raise SystemExit(f"PDF not found: {input_path}")
    if not input_path.name.lower().endswith(".pdf"):
        raise SystemExit(
            f"Unsupported input file type {input_path.suffix!r}: {input_path}. "
            "Pass a .pdf file (with optional --tex-path), or pass a .tex file / directory / arXiv .tar.gz directly for TeX-only mode."
        )

    try:
        import pymupdf
    except ImportError as exc:
        raise SystemExit(
            "PyMuPDF is required for Stage 0 PDF triage. Install with: pip install pymupdf"
        ) from exc

    pdf_path = input_path
    source_sha = sha256_file(pdf_path)

    try:
        doc = pymupdf.open(str(pdf_path))
    except Exception as exc:
        raise SystemExit(f"Failed to open PDF {pdf_path}: {exc}") from exc

    with doc:
        total_pages = len(doc)
        pdf_metadata = dict(doc.metadata or {})
        selected_pages = parse_page_spec(args.pages, total_pages)

        # Optional subsampling for very large books during profiling
        if args.sample_pages and len(selected_pages) > args.sample_pages:
            step = max(len(selected_pages) // args.sample_pages, 1)
            sampled_pages = selected_pages[::step][: args.sample_pages]
        else:
            sampled_pages = selected_pages

        page_metrics = [
            _profile_page(pymupdf, doc[p - 1], p) for p in sampled_pages
        ]

    bib = _resolve_bibliographic_metadata(args, pdf_metadata)
    arxiv_id = normalize_arxiv_id(args.arxiv_id or bib["file_arxiv"])  # type: ignore[arg-type]
    arxiv_tex_available = False
    arxiv_tex_url: str | None = None
    extra_reasons: list[str] = []

    if arxiv_id and not args.offline:
        dl_dir = (work_root / "source_tex") if args.download_tex else None
        arxiv_tex_available, arxiv_tex_url, msg = check_arxiv_tex_source(
            arxiv_id, download_dir=dl_dir
        )
        extra_reasons.append(msg)
    elif arxiv_id and args.offline:
        extra_reasons.append(f"Offline mode: skipped arXiv .tex probe for {arxiv_id}.")

    has_local_tex = bool(args.tex_path and Path(args.tex_path).exists())
    if args.tex_path and not has_local_tex:
        raise SystemExit(f"--tex-path not found: {args.tex_path}")

    resolved_tex_path: str | None = None
    if has_local_tex:
        resolved_tex_path = str(Path(args.tex_path).resolve())
        extra_reasons.append(
            "Tip: passing the .tex file directly (without a PDF) is recommended—in TeX mode, "
            "Stage 5 audits directly against the source .tex rather than PDF page PNGs to avoid version/page mismatch."
        )
    elif arxiv_tex_available and args.download_tex:
        source_tex_dir = work_root / "source_tex"
        if source_tex_dir.is_dir() and any(source_tex_dir.iterdir()):
            resolved_tex_path = str(source_tex_dir.resolve())

    origin, rec_tier, reasons = classify_pdf(
        page_metrics,
        arxiv_tex_available=arxiv_tex_available and not args.ignore_arxiv_tex,
        has_local_tex=has_local_tex,
    )
    reasons = extra_reasons + reasons

    final_tier: ScanTier = args.tier if args.tier else rec_tier
    if args.tier and args.tier != rec_tier:
        reasons.append(f"Manual override applied: ScanTier {rec_tier} -> {final_tier}.")

    dpis = [p.effective_dpi for p in page_metrics if p.effective_dpi is not None]
    text_pages = [p for p in page_metrics if p.text_char_count >= 30]
    type3_ratio = round(
        sum(1 for p in page_metrics if p.type3_font_count > 0) / max(len(page_metrics), 1),
        4,
    )

    now = utc_now_iso()
    notes_parts = [args.notes.strip()] if args.notes else []
    notes_parts.append(" | ".join(reasons))
    combined_notes = " ; ".join(p for p in notes_parts if p)

    manifest = PaperManifest(
        citekey=args.citekey,
        source_pdf=str(pdf_path),
        source_sha256=source_sha,
        total_pages=total_pages,
        selected_pages=selected_pages,
        scan_tier=final_tier,
        origin=origin,
        created_at=now,
        pipeline_version=PIPELINE_VERSION,
        arxiv_id=arxiv_id,
        tex_path=resolved_tex_path,
        aux_path=resolved_aux_path,
        bbl_path=resolved_bbl_path,
        bib_path=resolved_bib_path,
        notes=combined_notes,
        title=str(bib["title"]),
        authors=list(bib["authors"]),  # type: ignore[arg-type]
        year=bib["year"],  # type: ignore[arg-type]
        venue=str(bib["venue"]),
        doi=str(bib["doi"]),
        mr_number=str(bib["mr_number"]),
    )

    profile = TriageProfile(
        citekey=args.citekey,
        source_pdf=str(pdf_path),
        source_sha256=source_sha,
        run_at=now,
        pipeline_version=PIPELINE_VERSION,
        arxiv_id=arxiv_id,
        arxiv_tex_available=arxiv_tex_available,
        arxiv_tex_url=arxiv_tex_url,
        sampled_pages=sampled_pages,
        median_chars_per_page=round(
            float(statistics.median([p.text_char_count for p in page_metrics])), 1
        ),
        median_printable_ratio=round(
            float(statistics.median([p.printable_ratio for p in text_pages]))
            if text_pages
            else 0.0,
            4,
        ),
        median_image_coverage=round(
            float(statistics.median([p.image_coverage_ratio for p in page_metrics])), 4
        ),
        min_effective_dpi=min(dpis) if dpis else None,
        median_effective_dpi=round(float(statistics.median(dpis)), 1) if dpis else None,
        type3_page_ratio=type3_ratio,
        recommended_origin=origin,
        recommended_tier=rec_tier,
        reasons=reasons,
        pages=page_metrics,
    )

    manifest_path = work_root / "manifest.json"
    profile_path = work_root / "triage_profile.json"
    write_json(manifest_path, manifest.to_dict())
    write_json(profile_path, profile.to_dict())

    print(f"[stage0_triage] citekey={manifest.citekey} pages={len(selected_pages)}/{total_pages}")
    print(f"  origin={manifest.origin}  scan_tier={manifest.scan_tier} (recommended={rec_tier})")
    if profile.median_effective_dpi is not None:
        print(
            f"  effective_dpi: median={profile.median_effective_dpi}, min={profile.min_effective_dpi}"
        )
    print(
        f"  text: median_chars={profile.median_chars_per_page}, "
        f"printable={profile.median_printable_ratio:.2%}, "
        f"img_cov={profile.median_image_coverage:.2%}"
    )
    for r in reasons:
        print(f"  - {r}")
    print(f"  wrote: {manifest_path}")
    print(f"  wrote: {profile_path}")

    return manifest, profile


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scripts.stage0_triage",
        description="Stage 0: Profile a PDF or TeX source, check optional arXiv .tex source, and emit manifest.json.",
    )
    p.add_argument(
        "pdf",
        metavar="INPUT",
        help="Path to the input PDF file, or a .tex file / directory / arXiv .tar.gz for TeX-only mode.",
    )
    p.add_argument("--citekey", required=True, help="Stable identifier (e.g., smith1984).")
    p.add_argument(
        "--pages",
        default="all",
        help="1-indexed page selection, e.g. 'all', '1-5,18-27', or '10-end' (default: all).",
    )
    p.add_argument("--arxiv-id", default=None, help="Optional arXiv ID or URL to probe for .tex source.")
    p.add_argument(
        "--download-tex",
        action="store_true",
        help="If arXiv .tex source is available, download archive into work/<citekey>/source_tex/.",
    )
    p.add_argument(
        "--ignore-arxiv-tex",
        action="store_true",
        help="Record arXiv status in profile, but classify origin from the PDF itself.",
    )
    p.add_argument(
        "--tex-path",
        default=None,
        help="Optional local .tex file or directory (forces origin='tex_source').",
    )
    p.add_argument(
        "--aux",
        default=None,
        help="Optional companion LaTeX .aux file for exact equation/theorem/citation numbering in TeX mode.",
    )
    p.add_argument(
        "--bbl",
        default=None,
        help="Optional companion LaTeX .bbl file for exact bibliography citation labels in TeX mode.",
    )
    p.add_argument(
        "--bib",
        default=None,
        help="Optional companion BibTeX .bib file for deterministic author-year citation labels in TeX mode.",
    )
    p.add_argument("--offline", action="store_true", help="Do not make network requests to arXiv.")
    p.add_argument(
        "--tier",
        choices=["A", "B", "C"],
        default=None,
        help="Override auto-classified ScanTier (A, B, or C).",
    )
    p.add_argument(
        "--sample-pages",
        type=int,
        default=0,
        help="Optional cap on number of pages profiled (0 = profile all selected pages).",
    )
    p.add_argument("--work-dir", default="work", help="Base working directory (default: work).")
    p.add_argument("--notes", default="", help="Optional user notes stored in manifest.json.")
    # Optional bibliographic metadata (populates Stage 3 YAML frontmatter)
    p.add_argument("--title", default=None, help="Paper title for YAML frontmatter.")
    p.add_argument(
        "--author",
        action="append",
        default=None,
        help="Repeatable author name (preserves 'Last, First' commas), e.g. --author 'Serre, J.-P.'.",
    )
    p.add_argument(
        "--authors",
        default=None,
        help="Semicolon-separated author list (never splits on commas), e.g. 'Smith, A.; Jones, B.'.",
    )
    p.add_argument("--year", type=int, default=None, help="Publication year for YAML frontmatter.")
    p.add_argument("--venue", default=None, help="Journal or series venue for YAML frontmatter.")
    p.add_argument("--doi", default=None, help="DOI identifier for YAML frontmatter.")
    p.add_argument("--mr-number", default=None, help="MathSciNet MR number for YAML frontmatter.")
    p.add_argument(
        "--meta-json",
        default=None,
        help="Optional JSON file with bibliographic keys (title, authors, year, venue, doi, mr_number, arxiv_id).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_triage(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
