"""Stage 1: Multi-Backend Extraction Orchestrator for math2md.

Backends:
  - tex:    Deterministic fast path via pandoc / latexml from local or arXiv .tex source.
  - mineru: Local GPU layout + formula VLM via MinerU 2.5.
  - vision: Windows CPU fallback — PyMuPDF 300-400 DPI PNGs + batched Gemini CLI OCR.

Usage (from repo root):
    python -m scripts.stage1_extract --citekey smith1984
    python -m scripts.stage1_extract --citekey smith1984 --backend vision --batch-size 2 --dpi 350
    python -m scripts.stage1_extract --citekey smith1984 --backend tex --tex-path work/smith1984/source_tex/
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any, Literal

from math2md.contracts import (
    PIPELINE_VERSION,
    PageLayoutIndex,
    PageLayoutLine,
    PageLayoutPage,
    Stage1BatchRecord,
    Stage1ExtractionLog,
    TexRefMap,
    read_json,
    sha256_file,
    sha256_text,
    utc_now_iso,
    write_json,
)
from math2md.gemini_cli import (
    GeminiCLIError,
    ResolvedRunner,
    invoke_gemini_cli,
    resolve_runner_config,
)
from math2md.model_routing import (
    ModelRoutingConfig,
    index_triage_pages,
    load_routing_config,
    route_stage1_batch,
)
from math2md import tex_preprocess as _tex_pp

BackendType = Literal["tex", "mineru", "vision"]

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROMPT_PATH = REPO_ROOT / "prompts" / "stage1_vision_ocr.txt"
PAGE_ANCHOR_RE = re.compile(r"^\s*<!--\s*p\.\s*(\d+)\s*-->\s*$", re.MULTILINE)


# ---------------------------------------------------------------------------
# Shared Helpers: Page Rendering & Delimiter Normalization
# ---------------------------------------------------------------------------

def render_selected_pages(
    pdf_path: Path,
    selected_pages: list[int],
    pages_dir: Path,
    dpi: int,
    force: bool = False,
) -> dict[int, Path]:
    """Render 1-indexed selected pages to work/<citekey>/pages/page_XXX.png via PyMuPDF."""
    try:
        import pymupdf
    except ImportError as exc:
        raise SystemExit(
            "PyMuPDF is required to render PDF pages. Install with: pip install pymupdf"
        ) from exc

    pages_dir.mkdir(parents=True, exist_ok=True)
    rendered: dict[int, Path] = {}
    zoom = dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)

    missing = [
        p for p in selected_pages
        if force or not (pages_dir / f"page_{p:03d}.png").is_file()
    ]
    if missing:
        print(
            f"[stage1_extract] rendering {len(missing)} page(s) at {dpi} DPI -> {pages_dir}"
        )
        with pymupdf.open(str(pdf_path)) as doc:
            for p in missing:
                out_path = pages_dir / f"page_{p:03d}.png"
                pix = doc[p - 1].get_pixmap(matrix=matrix, alpha=False)
                pix.save(str(out_path))

    for p in selected_pages:
        rendered[p] = pages_dir / f"page_{p:03d}.png"
    return rendered


def _clamp01(val: float) -> float:
    return round(max(0.0, min(1.0, val)), 4)


def _extract_mineru_layout_by_page(
    mineru_dir: Path,
    selected_pages: list[int],
    page_dims: dict[int, tuple[float, float]],
) -> dict[int, list[PageLayoutLine]]:
    """Extract normalized bounding boxes from MinerU *_content_list.json if available."""
    if not mineru_dir.is_dir():
        return {}
    content_lists = sorted(mineru_dir.rglob("*_content_list.json"))
    if not content_lists:
        return {}
    try:
        items = json.loads(content_lists[0].read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(items, list):
        return {}

    by_page: dict[int, list[PageLayoutLine]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        bbox = item.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        try:
            bx0, by0, bx1, by1 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        except (TypeError, ValueError):
            continue
        text = " ".join(str(item.get("text") or "").split()).strip()
        if not text:
            continue

        page_idx = int(item.get("page_idx", 0))
        real_page = (
            selected_pages[page_idx]
            if 0 <= page_idx < len(selected_pages)
            else page_idx + 1
        )
        w_pt, h_pt = page_dims.get(real_page, (1000.0, 1000.0))
        max_coord = max(bx0, by0, bx1, by1)
        if max_coord <= 1.01:
            nx0, ny0, nx1, ny1 = bx0, by0, bx1, by1
        elif max_coord > max(w_pt, h_pt) + 2.0 and max_coord <= 1005.0:
            nx0, ny0, nx1, ny1 = bx0 / 1000.0, by0 / 1000.0, bx1 / 1000.0, by1 / 1000.0
        else:
            nx0 = bx0 / max(w_pt, 1.0)
            ny0 = by0 / max(h_pt, 1.0)
            nx1 = bx1 / max(w_pt, 1.0)
            ny1 = by1 / max(h_pt, 1.0)

        by_page.setdefault(real_page, []).append(
            PageLayoutLine(
                y0=_clamp01(ny0),
                y1=_clamp01(ny1),
                x0=_clamp01(nx0),
                x1=_clamp01(nx1),
                text=text[:300],
            )
        )

    for p_lines in by_page.values():
        p_lines.sort(key=lambda ln: (round(ln.y0, 3), ln.x0))
    return by_page


def extract_page_layout(
    pdf_path: Path,
    selected_pages: list[int],
    citekey: str,
    source_sha256: str,
    out_path: Path,
    *,
    mineru_dir: Path | None = None,
) -> PageLayoutIndex:
    """Extract normalized per-page text-line bounding boxes for Stage 5 PNG auto-scroll."""
    try:
        import pymupdf
    except ImportError as exc:
        raise SystemExit(
            "PyMuPDF is required to extract PDF page layout. Install with: pip install pymupdf"
        ) from exc

    page_dims: dict[int, tuple[float, float]] = {}
    pdf_pages: dict[int, PageLayoutPage] = {}

    with pymupdf.open(str(pdf_path)) as doc:
        total = len(doc)
        for p in selected_pages:
            if not (1 <= p <= total):
                continue
            page = doc[p - 1]
            rect = page.rect
            w_pt = max(float(rect.width), 1.0)
            h_pt = max(float(rect.height), 1.0)
            page_dims[p] = (w_pt, h_pt)

            text_lines: list[PageLayoutLine] = []
            text_dict = page.get_text("dict") or {}
            for block in text_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    spans = line.get("spans") or []
                    joined = "".join(str(sp.get("text") or "") for sp in spans)
                    cleaned = " ".join(joined.split()).strip()
                    if not cleaned:
                        continue
                    bbox = line.get("bbox")
                    if not bbox or len(bbox) != 4:
                        continue
                    x0, y0, x1, y1 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
                    text_lines.append(
                        PageLayoutLine(
                            y0=_clamp01(y0 / h_pt),
                            y1=_clamp01(y1 / h_pt),
                            x0=_clamp01(x0 / w_pt),
                            x1=_clamp01(x1 / w_pt),
                            text=cleaned[:300],
                        )
                    )
            text_lines.sort(key=lambda ln: (round(ln.y0, 3), ln.x0))
            pdf_pages[p] = PageLayoutPage(
                page=p,
                width_pt=round(w_pt, 1),
                height_pt=round(h_pt, 1),
                source="pdf_text" if text_lines else "none",
                lines=text_lines,
            )

    # Supplement image-only pages with MinerU bboxes if present
    if mineru_dir is not None:
        mineru_by_page = _extract_mineru_layout_by_page(mineru_dir, selected_pages, page_dims)
        for p, m_lines in mineru_by_page.items():
            if p in pdf_pages and pdf_pages[p].source == "none" and m_lines:
                pdf_pages[p].source = "mineru"
                pdf_pages[p].lines = m_lines

    layout_index = PageLayoutIndex(
        citekey=citekey,
        source_pdf=str(pdf_path),
        source_sha256=source_sha256,
        generated_at=utc_now_iso(),
        pipeline_version=PIPELINE_VERSION,
        pages={str(p): pdf_pages[p] for p in sorted(pdf_pages)},
    )
    write_json(out_path, layout_index.to_dict())
    return layout_index


def normalize_tex_delimiters(text: str) -> str:
    """Convert \\[...\\] and \\(...\\) to SPEC.md canonical $$...$$ and $...$.

    Avoids touching Pandoc's Markdown-escaped square brackets inside reference links
    such as ``[\\[label\\]](#label){reference-type="eqref" ...}``.
    """
    # Display math \[ ... \] -> $$\n...\n$$ (never match Pandoc's [\[label\]](#label) links)
    text = re.sub(
        r"(?<!\[)(?<!\\)\\\[(.*?)(?<!\\)\\\](?!\]\()",
        lambda m: f"\n$$\n{m.group(1).strip()}\n$$\n",
        text,
        flags=re.DOTALL,
    )
    # Inline math \( ... \) -> $...$
    text = re.sub(
        r"(?<!\\)\\\((.*?)(?<!\\)\\\)",
        lambda m: f"${m.group(1).strip()}$",
        text,
        flags=re.DOTALL,
    )
    # Normalize CRLF -> LF
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _safe_extract_tar(archive_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            target = (dest_dir / member.name).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe tar member path rejected: {member.name!r}")
            if member.issym() or member.islnk():
                link_path = Path(member.linkname)
                if link_path.is_absolute():
                    raise ValueError(f"Unsafe absolute tar link rejected: {member.name!r}")
                link_target = (target.parent / link_path).resolve()
                if not link_target.is_relative_to(dest_resolved):
                    raise ValueError(f"Unsafe tar link escape rejected: {member.name!r}")
        if hasattr(tarfile, "data_filter"):
            tf.extractall(path=dest_dir, filter="data")
        else:
            tf.extractall(path=dest_dir)


def _locate_main_tex(source_path: Path, scratch_dir: Path) -> Path:
    """Locate or extract the main .tex file from a file, directory, or archive."""
    if source_path.is_file():
        lower = source_path.name.lower()
        if lower.endswith(".tex"):
            return source_path
        extract_dir = scratch_dir / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        if lower.endswith((".tar.gz", ".tgz", ".tar")):
            _safe_extract_tar(source_path, extract_dir)
            search_root = extract_dir
        elif lower.endswith(".gz"):
            out_tex = extract_dir / (source_path.stem + ".tex")
            out_tex.write_bytes(gzip.decompress(source_path.read_bytes()))
            return out_tex
        else:
            raise SystemExit(f"Unsupported --tex-path file type: {source_path}")
    elif source_path.is_dir():
        # If directory holds a downloaded arXiv tarball and no .tex yet, unpack it
        direct_tex = list(source_path.rglob("*.tex"))
        if not direct_tex:
            archives = [
                p for p in source_path.iterdir()
                if p.is_file() and p.name.lower().endswith((".tar.gz", ".tgz", ".tar", ".gz"))
            ]
            if archives:
                return _locate_main_tex(archives[0], scratch_dir)
        search_root = source_path
    else:
        raise SystemExit(f"TeX source path not found: {source_path}")

    tex_files = sorted(search_root.rglob("*.tex"))
    if not tex_files:
        raise SystemExit(f"No .tex files found under {search_root}")

    # Prefer the file declaring \documentclass and \begin{document}
    scored: list[tuple[int, int, Path]] = []
    for tf in tex_files:
        content = tf.read_text(encoding="utf-8", errors="ignore")
        score = 0
        if r"\documentclass" in content:
            score += 10
        if r"\begin{document}" in content:
            score += 10
        if tf.name.lower() in ("main.tex", "paper.tex", "ms.tex"):
            score += 3
        scored.append((score, len(content), tf))
    scored.sort(reverse=True)
    return scored[0][2]


# ---------------------------------------------------------------------------
# Backend 1: Deterministic .tex Fast Path (Pandoc / LaTeXML) + Ref/Bib Map
# ---------------------------------------------------------------------------

_NUMBERED_EQ_ENVS = _tex_pp.NUMBERED_EQ_ENVS
_MULTILINE_EQ_ENVS = _tex_pp.MULTILINE_EQ_ENVS
_PANDOC_REF_LINK_RE = _tex_pp._PANDOC_REF_LINK_RE
_PANDOC_CITE_BRACKET_RE = _tex_pp._PANDOC_CITE_BRACKET_RE

# Backwards-compatible aliases re-exported from stdlib-only math2md.tex_preprocess
_strip_tex_comments = _tex_pp.strip_tex_comments
_parse_bib_file = _tex_pp.parse_bib_file
_discover_bib_files = _tex_pp.discover_bib_files
_discover_single_companion = _tex_pp.discover_single_companion
_read_brace_group = _tex_pp.read_brace_group
_parse_aux_file = _tex_pp.parse_aux_file
_parse_bibitems = _tex_pp.parse_bibitems
_split_top_level_align_rows = _tex_pp.split_top_level_align_rows
_infer_tex_labels_from_source = _tex_pp.infer_tex_labels_from_source


def build_tex_ref_map(
    main_tex: Path,
    citekey: str,
    *,
    aux_path: Path | None = None,
    bbl_path: Path | None = None,
    bib_path: Path | None = None,
    compile_aux: bool = False,
    scratch_dir: Path | None = None,
) -> TexRefMap:
    """Build deterministic global label & citation map from .aux, .bbl, .bib, and/or .tex."""
    ref_map, _analysis, _warnings = _tex_pp.build_tex_ref_map(
        main_tex,
        citekey=citekey,
        aux_path=aux_path,
        bbl_path=bbl_path,
        bib_path=bib_path,
        compile_aux=compile_aux,
        scratch_dir=scratch_dir,
    )
    return ref_map


def _rewrite_tex_with_ref_map(tex_text: str, ref_map: TexRefMap) -> str:
    """Rewrite resolved labels/counters/tags on a temporary copy for Pandoc (never alters original .tex)."""
    rewritten, _placeholders = _tex_pp.rewrite_tex_for_pandoc(tex_text, ref_map)
    return rewritten


def _postprocess_pandoc_markdown(
    md_text: str,
    ref_map: TexRefMap,
    placeholders: _tex_pp.RewritePlaceholders | None = None,
) -> str:
    """Resolve placeholders, Pandoc citation brackets `[@Key ...]`, and residual ref-link wrappers."""
    return _tex_pp.postprocess_pandoc_markdown(md_text, ref_map, placeholders=placeholders)


def extract_via_tex(
    tex_source: Path,
    work_root: Path,
    selected_pages: list[int],
    tex_tool: str = "auto",
    citekey: str = "",
    *,
    aux_path: Path | None = None,
    bbl_path: Path | None = None,
    bib_path: Path | None = None,
    compile_aux: bool = False,
) -> tuple[str, dict[str, str | int | float | bool | None], list[str]]:
    scratch_dir = (work_root / "stage1_tex_build").resolve()
    scratch_dir.mkdir(parents=True, exist_ok=True)
    main_tex = _locate_main_tex(tex_source, scratch_dir).resolve()
    warnings: list[str] = []

    ref_map, analysis, aux_warnings = _tex_pp.build_tex_ref_map(
        main_tex,
        citekey=citekey or work_root.name,
        aux_path=aux_path,
        bbl_path=bbl_path,
        bib_path=bib_path,
        compile_aux=compile_aux,
        scratch_dir=scratch_dir,
    )
    warnings.extend(aux_warnings)
    ref_map_path = (work_root / "tex_ref_map.json").resolve()
    write_json(ref_map_path, ref_map.to_dict())

    # Prepare a temporary rewritten .tex copy inside scratch_dir so original .tex is never touched
    orig_text = main_tex.read_text(encoding="utf-8", errors="ignore")
    rewritten, placeholders = _tex_pp.rewrite_tex_for_pandoc(orig_text, ref_map, analysis=analysis)
    if rewritten != orig_text:
        resolved_tex_copy = scratch_dir / f"resolved_{main_tex.name}"
        resolved_tex_copy.write_text(rewritten, encoding="utf-8", newline="\n")
        tex_for_converter = resolved_tex_copy
    else:
        tex_for_converter = main_tex

    pandoc_bin = shutil.which("pandoc")
    latexml_bin = shutil.which("latexmlc") or shutil.which("latexml")

    chosen = tex_tool
    if chosen == "auto":
        if pandoc_bin:
            chosen = "pandoc"
        elif latexml_bin:
            chosen = "latexml"
        else:
            raise SystemExit(
                "TeX fast path requires `pandoc` or `latexml` in PATH. "
                "Install pandoc or re-run with --backend vision."
            )

    if chosen == "pandoc":
        if not pandoc_bin:
            raise SystemExit("`pandoc` not found in PATH.")
        out_md = scratch_dir / "pandoc_out.md"
        cmd = [
            pandoc_bin,
            str(tex_for_converter),
            "--from=latex",
            "--to=markdown+tex_math_dollars-raw_html",
            "--wrap=none",
            "-o",
            str(out_md),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(main_tex.parent),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise SystemExit(f"pandoc failed (exit={proc.returncode}):\n{proc.stderr}")
        if proc.stderr.strip():
            warnings.append(f"pandoc_stderr: {proc.stderr.strip()[:300]}")
        raw_md = _postprocess_pandoc_markdown(
            out_md.read_text(encoding="utf-8"), ref_map, placeholders=placeholders
        )
    elif chosen == "latexml":
        if not latexml_bin:
            raise SystemExit("`latexml` / `latexmlc` not found in PATH.")
        out_html = scratch_dir / "latexml_out.html"
        cmd = [latexml_bin, str(tex_for_converter), f"--destination={out_html}"]
        proc = subprocess.run(
            cmd,
            cwd=str(main_tex.parent),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise SystemExit(f"latexml failed (exit={proc.returncode}):\n{proc.stderr}")
        if pandoc_bin and out_html.is_file():
            out_md = scratch_dir / "latexml_pandoc.md"
            p2 = subprocess.run(
                [pandoc_bin, str(out_html), "--from=html", "--to=markdown+tex_math_dollars", "--wrap=none", "-o", str(out_md)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if p2.returncode != 0:
                raise SystemExit(f"pandoc HTML->MD failed: {p2.stderr}")
            raw_md = _postprocess_pandoc_markdown(
                out_md.read_text(encoding="utf-8"), ref_map, placeholders=placeholders
            )
        else:
            raw_md = out_html.read_text(encoding="utf-8", errors="replace")
            warnings.append("latexml_without_pandoc: raw HTML emitted; inspect before Stage 2.")
    else:
        raise SystemExit(f"Unknown --tex-tool: {chosen!r}")

    normalized = normalize_tex_delimiters(raw_md).strip()
    first_page = selected_pages[0] if selected_pages else 1
    header = (
        f"<!-- p. {first_page} -->\n"
        f"<!-- tex-source: {main_tex.name}; physical PDF page anchors require manual sync if >1 page -->\n\n"
    )
    warnings.append(
        "tex_source_single_anchor: TeX source does not encode physical PDF page breaks; "
        f"anchored at p. {first_page}."
    )
    details: dict[str, str | int | float | bool | None] = {
        "tex_tool": chosen,
        "main_tex": str(main_tex),
        "ref_map_source": ref_map.ref_map_source,
        "bib_source": ref_map.bib_source,
        "ref_map_path": str(ref_map_path),
        "compile_aux": bool(compile_aux),
        "resolved_labels_count": len(ref_map.labels),
        "resolved_citations_count": len(ref_map.citations),
    }
    return header + normalized + "\n", details, warnings


# ---------------------------------------------------------------------------
# Backend 2: Primary GPU Path (MinerU 2.5)
# ---------------------------------------------------------------------------

def _extract_subset_pdf(pdf_path: Path, selected_pages: list[int], out_pdf: Path) -> Path:
    import pymupdf

    with pymupdf.open(str(pdf_path)) as src:
        subset = pymupdf.open()
        for p in selected_pages:
            subset.insert_pdf(src, from_page=p - 1, to_page=p - 1)
        subset.save(str(out_pdf))
        subset.close()
    return out_pdf


def _assemble_from_mineru_content_list(
    content_list_path: Path,
    selected_pages: list[int],
) -> str:
    """Convert MinerU *_content_list.json into Markdown with exact <!-- p. X --> anchors."""
    items = json.loads(content_list_path.read_text(encoding="utf-8"))
    by_page: dict[int, list[str]] = {}

    for item in items:
        page_idx = int(item.get("page_idx", 0))
        real_page = (
            selected_pages[page_idx]
            if 0 <= page_idx < len(selected_pages)
            else page_idx + 1
        )
        itype = str(item.get("type", "text")).lower()
        text = str(item.get("text", "")).strip()

        if itype == "equation":
            if text and not text.startswith("$$"):
                block = f"$$\n{text.strip('$').strip()}\n$$"
            else:
                block = text
        elif itype == "table":
            block = str(item.get("table_body") or text).strip()
        elif itype == "image":
            caption = " ".join(item.get("img_caption") or []).strip()
            block = f"<!-- figure: {caption} -->" if caption else ""
        else:
            level = item.get("text_level")
            if level and isinstance(level, int) and 1 <= level <= 6 and text:
                block = f"{'#' * level} {text}"
            else:
                block = text

        if block:
            by_page.setdefault(real_page, []).append(block)

    parts: list[str] = []
    for p in selected_pages:
        parts.append(f"<!-- p. {p} -->")
        page_blocks = by_page.get(p, [])
        if page_blocks:
            parts.append("\n\n".join(page_blocks))
    return normalize_tex_delimiters("\n\n".join(parts)) + "\n"


def extract_via_mineru(
    pdf_path: Path,
    total_pages: int,
    selected_pages: list[int],
    work_root: Path,
    mineru_cmd: str = "mineru",
    mineru_backend: str | None = None,
) -> tuple[str, dict[str, str | int | float | bool | None], list[str]]:
    exe = shutil.which(mineru_cmd)
    if not exe:
        raise SystemExit(
            f"`{mineru_cmd}` not found in PATH. Install MinerU 2.5 or use --backend vision."
        )

    out_dir = work_root / "stage1_mineru"
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    is_full = selected_pages == list(range(1, total_pages + 1))
    input_pdf = (
        pdf_path
        if is_full
        else _extract_subset_pdf(pdf_path, selected_pages, out_dir / "subset_input.pdf")
    )

    cmd = [exe, "-p", str(input_pdf), "-o", str(out_dir)]
    if mineru_backend:
        cmd.extend(["-b", mineru_backend])

    print(f"[stage1_extract] running MinerU: {' '.join(cmd)}")
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise SystemExit(f"MinerU failed (exit={proc.returncode}):\n{proc.stderr}")

    content_lists = sorted(out_dir.rglob("*_content_list.json"))
    if content_lists:
        md_text = _assemble_from_mineru_content_list(content_lists[0], selected_pages)
        source_artifact = str(content_lists[0])
    else:
        md_files = sorted(out_dir.rglob("*.md"))
        if not md_files:
            raise SystemExit(f"MinerU produced no .md or *_content_list.json under {out_dir}")
        raw = normalize_tex_delimiters(md_files[0].read_text(encoding="utf-8")).strip()
        first_p = selected_pages[0] if selected_pages else 1
        md_text = f"<!-- p. {first_p} -->\n\n{raw}\n"
        source_artifact = str(md_files[0])
        warnings.append(
            "mineru_missing_content_list: fell back to flat .md without per-page anchors."
        )

    details: dict[str, str | int | float | bool | None] = {
        "mineru_cmd": exe,
        "mineru_backend": mineru_backend,
        "subset_pdf": not is_full,
        "source_artifact": source_artifact,
    }
    return md_text, details, warnings


# ---------------------------------------------------------------------------
# Backend 3: Windows CPU Fallback (PyMuPDF PNGs + Batched Gemini CLI)
# ---------------------------------------------------------------------------

def _render_vision_prompt(
    template: str,
    batch_pages: list[int],
    notation_hints: str,
) -> str:
    page_str = ", ".join(str(p) for p in batch_pages)
    hints = notation_hints.strip() or "(None provided — transcribe all symbols verbatim.)"
    # Use plain str.replace so LaTeX braces/backslashes are never interpreted
    out = template.replace("{{PAGE_NUMBERS}}", page_str)
    out = out.replace("{{NOTATION_HINTS}}", hints)
    return out


def _verify_batch_anchors(text: str, batch_pages: list[int]) -> tuple[str, list[str]]:
    warnings: list[str] = []
    found = [int(m.group(1)) for m in PAGE_ANCHOR_RE.finditer(text)]

    if len(batch_pages) == 1 and batch_pages[0] not in found:
        warnings.append(f"auto_prepended_missing_anchor:p.{batch_pages[0]}")
        text = f"<!-- p. {batch_pages[0]} -->\n\n{text.lstrip()}"
        return text, warnings

    missing = [p for p in batch_pages if p not in found]
    if missing:
        warnings.append(f"missing_page_anchors:{missing}")
    return text, warnings


def parse_retry_batches(spec: str | None) -> set[str]:
    if not spec:
        return set()
    targets: set[str] = set()
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if tok.isdigit():
            targets.add(f"batch_{int(tok):03d}")
        elif re.fullmatch(r"batch_\d+", tok, re.IGNORECASE):
            num = int(tok.split("_", 1)[1])
            targets.add(f"batch_{num:03d}")
        else:
            raise SystemExit(f"Invalid --retry-batches token: {tok!r}")
    return targets


def _summarize_models(models: list[str], fallback: str) -> tuple[str, list[str]]:
    unique: list[str] = []
    for m in models:
        if m and m not in unique:
            unique.append(m)
    if not unique:
        return fallback, []
    if len(unique) == 1:
        return unique[0], unique
    return f"adaptive ({', '.join(unique)})", unique


def _group_contiguous_pages(selected_pages: list[int], batch_size: int) -> list[list[int]]:
    """Split selected_pages into contiguous runs first, then chunk each run by batch_size.

    Ensures non-consecutive page ranges (e.g. '1-2,48' or '2-3,7-8') never mix distant
    pages in the same Vision OCR call.
    """
    if not selected_pages:
        return []
    ordered = sorted(set(selected_pages))
    runs: list[list[int]] = [[ordered[0]]]
    for p in ordered[1:]:
        if p == runs[-1][-1] + 1:
            runs[-1].append(p)
        else:
            runs.append([p])

    groups: list[list[int]] = []
    step = max(1, int(batch_size))
    for run in runs:
        for i in range(0, len(run), step):
            groups.append(run[i : i + step])
    return groups


def extract_via_vision(
    selected_pages: list[int],
    page_pngs: dict[int, Path],
    work_root: Path,
    prompt_path: Path,
    notation_hints: str,
    *,
    scan_tier: str,
    triage_pages_by_num: dict[int, dict[str, Any]],
    prior_batches_by_id: dict[str, dict[str, Any]],
    batch_size: int,
    runner_cfg: ResolvedRunner,
    routing_cfg: ModelRoutingConfig | None,
    retry_batches: set[str],
    timeout_sec: int,
    max_retries: int,
    force: bool,
    dry_run: bool,
) -> tuple[str, list[Stage1BatchRecord], dict[str, Any], list[str]]:
    if not prompt_path.is_file():
        raise SystemExit(f"Stage 1 vision prompt not found: {prompt_path}")

    template = prompt_path.read_text(encoding="utf-8")
    batches_dir = work_root / "stage1_batches"
    batches_dir.mkdir(parents=True, exist_ok=True)

    page_groups = _group_contiguous_pages(selected_pages, batch_size)

    batch_records: list[Stage1BatchRecord] = []
    stitched_parts: list[str] = []
    all_warnings: list[str] = list(runner_cfg.warnings)
    for w in runner_cfg.warnings:
        print(f"  [stage1_extract] WARN: {w}")

    models_seen: list[str] = []

    for idx, group in enumerate(page_groups, start=1):
        batch_id = f"batch_{idx:03d}"
        batch_md_path = batches_dir / f"{batch_id}.md"
        batch_prompt_path = batches_dir / f"{batch_id}.prompt.txt"
        imgs = [page_pngs[p] for p in group]
        prior_rec = prior_batches_by_id.get(batch_id) or {}

        should_run = force or (batch_id in retry_batches) or (not batch_md_path.is_file())
        is_explicit_retry = force or (batch_id in retry_batches)

        routing_dict: dict[str, Any] | None = None
        if routing_cfg is not None:
            decision = route_stage1_batch(
                batch_pages=group,
                scan_tier=scan_tier,
                triage_pages_by_num=triage_pages_by_num,
                config=routing_cfg,
                prior_batch_warnings=list(prior_rec.get("warnings") or []),
                is_retry=is_explicit_retry,
            )
            call_model: str | None = decision.model
            call_model_label = decision.model
            routing_dict = decision.to_dict()
        else:
            call_model = runner_cfg.effective_model
            call_model_label = runner_cfg.model_label

        rendered_prompt = _render_vision_prompt(template, group, notation_hints)
        batch_prompt_path.write_text(rendered_prompt, encoding="utf-8", newline="\n")

        if dry_run:
            action = "WOULD_RUN" if should_run else "WOULD_REUSE"
            route_note = (
                f" tier={routing_dict['tier']} model={call_model_label} reasons={routing_dict['reasons']}"
                if routing_dict
                else f" runner={runner_cfg.display_name} model={call_model_label}"
            )
            print(
                f"  [dry-run] {batch_id} ({action}) pages={group}{route_note} "
                f"-> wrote {batch_prompt_path} (images={[p.name for p in imgs]})"
            )
            continue

        if not should_run:
            raw_batch = batch_md_path.read_text(encoding="utf-8")
            batch_warnings = list(prior_rec.get("warnings") or [])
            recorded_model = str(prior_rec.get("model") or call_model_label)
            recorded_routing = prior_rec.get("routing")
            print(
                f"  [stage1_extract] reusing cached {batch_id} (pages={group}, model={recorded_model})"
            )
        else:
            tier_prefix = f"[{routing_dict['tier']}] " if routing_dict else ""
            print(
                f"  [stage1_extract] OCR {batch_id}/{len(page_groups)} "
                f"pages={group} {tier_prefix}via {runner_cfg.display_name} ({call_model_label})...",
                flush=True,
            )
            res = invoke_gemini_cli(
                prompt=rendered_prompt,
                image_paths=imgs,
                gemini_cmd=runner_cfg.base_cmd,
                runner=runner_cfg.runner,
                model=call_model,
                override_embedded_model=bool(routing_cfg is not None or runner_cfg.model_explicit),
                cwd=REPO_ROOT,
                timeout_sec=timeout_sec,
                max_retries=max_retries,
            )
            raw_batch = normalize_tex_delimiters(res.text).strip()
            raw_batch, batch_warnings = _verify_batch_anchors(raw_batch, group)
            batch_md_path.write_text(raw_batch + "\n", encoding="utf-8", newline="\n")
            recorded_model = res.effective_model
            recorded_routing = routing_dict

        models_seen.append(recorded_model)
        all_warnings.extend(f"{batch_id}:{w}" for w in batch_warnings)
        stitched_parts.append(raw_batch.strip())
        batch_records.append(
            Stage1BatchRecord(
                batch_id=batch_id,
                pages=group,
                filename=batch_md_path.name,
                batch_sha256=sha256_text(raw_batch + "\n"),
                attached_images=[p.as_posix() for p in imgs],
                warnings=batch_warnings,
                model=recorded_model,
                routing=recorded_routing,
            )
        )

    summary_model, unique_models = _summarize_models(models_seen, runner_cfg.model_label)
    details: dict[str, Any] = {
        "batch_size": batch_size,
        "runner": runner_cfg.display_name,
        "model": summary_model,
        "models_used": unique_models,
        "gemini_cmd": runner_cfg.base_cmd,
        "prompt_path": str(prompt_path),
        "dry_run": dry_run,
    }
    stitched = "\n\n".join(stitched_parts).strip() + ("\n" if stitched_parts else "")
    return stitched, batch_records, details, all_warnings


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _has_tex_converter(tex_tool: str = "auto") -> tuple[bool, str | None]:
    """Check whether pandoc / latexml are available in PATH for the TeX fast path."""
    pandoc_bin = shutil.which("pandoc")
    latexml_bin = shutil.which("latexmlc") or shutil.which("latexml")
    if tex_tool == "auto":
        if pandoc_bin:
            return True, "pandoc"
        if latexml_bin:
            return True, "latexml"
        return False, None
    if tex_tool == "pandoc":
        return (bool(pandoc_bin), "pandoc" if pandoc_bin else None)
    if tex_tool == "latexml":
        return (bool(latexml_bin), "latexml" if latexml_bin else None)
    return False, None


def _pick_backend(
    requested: str,
    manifest: dict,
    tex_source: Path | None,
    mineru_cmd: str,
    *,
    tex_tool: str = "auto",
    has_pdf: bool = True,
) -> tuple[BackendType, list[str]]:
    warnings: list[str] = []
    if requested != "auto":
        return requested, warnings  # type: ignore[return-value]
    if tex_source is not None and tex_source.exists():
        has_conv, _ = _has_tex_converter(tex_tool)
        if has_conv:
            return "tex", warnings
        if not has_pdf:
            raise SystemExit(
                "TeX-only source requires `pandoc` or `latexml` in PATH "
                "(no companion PDF is available for OCR fallback). Install pandoc and re-run."
            )
        warnings.append(
            "tex_tool_missing_fallback: TeX source found, but neither 'pandoc' nor 'latexml' "
            "is in PATH; falling back to PDF extraction. Install pandoc to use the TeX fast path."
        )
    elif manifest.get("origin") == "tex_source":
        if not has_pdf:
            raise SystemExit(
                "Manifest origin is 'tex_source' with no companion PDF, but no local "
                "--tex-path, manifest.tex_path, or work/<citekey>/source_tex/ was found."
            )
        warnings.append(
            "tex_source_missing_fallback: manifest origin is 'tex_source', but no local "
            "--tex-path, manifest.tex_path, or work/<citekey>/source_tex/ was found; "
            "falling back to PDF extraction."
        )
    if not has_pdf:
        raise SystemExit("No companion PDF or TeX source is available in manifest.")
    if shutil.which(mineru_cmd):
        return "mineru", warnings
    return "vision", warnings


def run_stage1(args: argparse.Namespace) -> Stage1ExtractionLog | None:
    work_root = Path(args.work_dir) / args.citekey
    manifest_path = Path(args.manifest) if args.manifest else (work_root / "manifest.json")
    if not manifest_path.is_file():
        raise SystemExit(
            f"Manifest not found: {manifest_path}. Run Stage 0 triage first."
        )

    manifest = read_json(manifest_path)
    raw_source_pdf = str(manifest.get("source_pdf") or "").strip()
    pdf_path: Path | None = Path(raw_source_pdf) if raw_source_pdf else None
    has_pdf = bool(pdf_path is not None and pdf_path.is_file())
    selected_pages: list[int] = list(manifest["selected_pages"])
    raw_total_pages = manifest.get("total_pages")
    total_pages: int | None = int(raw_total_pages) if raw_total_pages is not None else None
    scan_tier: str = str(manifest["scan_tier"])
    layout_path = work_root / "page_layout.json"

    if getattr(args, "layout_only", False):
        if not has_pdf or pdf_path is None:
            raise SystemExit(
                f"Source PDF required for --layout-only not found: {raw_source_pdf or '(TeX-only manifest)'}"
            )
        layout = extract_page_layout(
            pdf_path=pdf_path,
            selected_pages=selected_pages,
            citekey=args.citekey,
            source_sha256=str(manifest["source_sha256"]),
            out_path=layout_path,
            mineru_dir=work_root / "stage1_mineru",
        )
        matched_pages = sum(1 for pg in layout.pages.values() if pg.lines)
        print(
            f"[stage1_extract] --layout-only citekey={args.citekey} "
            f"pages_with_layout={matched_pages}/{len(layout.pages)} -> {layout_path}"
        )
        return None

    # Locate optional TeX source (CLI flag, manifest.tex_path, or Stage 0 download folder)
    tex_source: Path | None = None
    if args.tex_path:
        tex_source = Path(args.tex_path)
    elif manifest.get("tex_path") and Path(manifest["tex_path"]).exists():
        tex_source = Path(manifest["tex_path"])
    elif (work_root / "source_tex").is_dir() and any((work_root / "source_tex").iterdir()):
        tex_source = work_root / "source_tex"

    backend, pick_warnings = _pick_backend(
        args.backend,
        manifest,
        tex_source,
        args.mineru_cmd,
        tex_tool=args.tex_tool,
        has_pdf=has_pdf,
    )
    for w in pick_warnings:
        print(f"  [stage1_extract] WARN: {w}")

    # Validate backend prerequisites BEFORE rendering any page PNGs
    if backend == "tex":
        if not tex_source or not tex_source.exists():
            raise SystemExit(
                "Backend 'tex' selected, but no --tex-path or work/<citekey>/source_tex/ found."
            )
        has_conv, _ = _has_tex_converter(args.tex_tool)
        if not has_conv:
            if args.tex_tool == "pandoc":
                raise SystemExit("`pandoc` not found in PATH.")
            if args.tex_tool == "latexml":
                raise SystemExit("`latexml` / `latexmlc` not found in PATH.")
            fallback_hint = (
                " Install pandoc or re-run with --backend vision."
                if has_pdf
                else " Install pandoc (or latexml) and re-run."
            )
            raise SystemExit(
                "TeX fast path requires `pandoc` or `latexml` in PATH." + fallback_hint
            )
    elif not has_pdf or pdf_path is None:
        raise SystemExit(
            f"Source PDF required for backend '{backend}' not found: "
            f"{raw_source_pdf or '(TeX-only manifest)'}"
        )

    dpi = args.dpi if args.dpi else (400 if scan_tier == "C" else 300)
    batch_size = args.batch_size if args.batch_size else (1 if scan_tier == "C" else 2)

    pages_summary = (
        f"{len(selected_pages)}/{total_pages}"
        if total_pages is not None
        else "unpaginated (tex_source)"
    )
    print(
        f"[stage1_extract] citekey={args.citekey} backend={backend} "
        f"tier={scan_tier} pages={pages_summary}"
    )

    pages_dir = work_root / "pages"
    page_pngs: dict[int, Path] = {}
    if backend == "vision":
        need_render = True
    elif backend == "tex":
        need_render = bool(getattr(args, "render_pages", False)) and (not args.no_render_pages)
    else:
        need_render = not args.no_render_pages

    if need_render and has_pdf and pdf_path is not None:
        page_pngs = render_selected_pages(
            pdf_path=pdf_path,
            selected_pages=selected_pages,
            pages_dir=pages_dir,
            dpi=dpi,
            force=args.force_render,
        )
    elif backend == "vision":
        raise SystemExit(f"Source PDF required for vision OCR not found: {raw_source_pdf}")

    # Load notation hints if supplied
    hints_parts: list[str] = []
    if args.notation_file:
        nf = Path(args.notation_file)
        if not nf.is_file():
            raise SystemExit(f"Notation file not found: {nf}")
        hints_parts.append(nf.read_text(encoding="utf-8").strip())
    if args.notation_hints:
        hints_parts.append(args.notation_hints.strip())
    notation_hints = "\n".join(p for p in hints_parts if p)

    batches: list[Stage1BatchRecord] = []
    warnings: list[str] = []
    tool_details: dict[str, Any] = {}
    routing_policy: dict[str, Any] | None = None

    if backend == "tex":
        if not tex_source or not tex_source.exists():
            raise SystemExit(
                "Backend 'tex' selected, but no --tex-path or work/<citekey>/source_tex/ found."
            )
        aux_override = getattr(args, "aux", None) or manifest.get("aux_path")
        bbl_override = getattr(args, "bbl", None) or manifest.get("bbl_path")
        bib_override = getattr(args, "bib", None) or manifest.get("bib_path")
        aux_file = Path(aux_override).resolve() if aux_override else None
        bbl_file = Path(bbl_override).resolve() if bbl_override else None
        bib_file = Path(bib_override).resolve() if bib_override else None
        for fp, flag_lbl in ((aux_file, "--aux"), (bbl_file, "--bbl"), (bib_file, "--bib")):
            if fp is not None and not fp.is_file():
                raise SystemExit(f"{flag_lbl} file not found: {fp}")
        output_md_text, tool_details, warnings = extract_via_tex(
            tex_source=tex_source,
            work_root=work_root,
            selected_pages=selected_pages,
            tex_tool=args.tex_tool,
            citekey=args.citekey,
            aux_path=aux_file,
            bbl_path=bbl_file,
            bib_path=bib_file,
            compile_aux=bool(getattr(args, "compile_aux", False)),
        )
    elif backend == "mineru":
        assert pdf_path is not None
        output_md_text, tool_details, warnings = extract_via_mineru(
            pdf_path=pdf_path,
            total_pages=total_pages if total_pages is not None else len(selected_pages),
            selected_pages=selected_pages,
            work_root=work_root,
            mineru_cmd=args.mineru_cmd,
            mineru_backend=args.mineru_backend,
        )
    else:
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

        triage_path = work_root / "triage_profile.json"
        triage_pages = index_triage_pages(
            read_json(triage_path) if triage_path.is_file() else None
        )
        prior_log_path = work_root / "stage1_log.json"
        prior_batches_by_id: dict[str, dict[str, Any]] = {}
        if prior_log_path.is_file():
            try:
                prior_s1 = read_json(prior_log_path)
                prior_batches_by_id = {
                    b["batch_id"]: b for b in prior_s1.get("batches", [])
                }
            except Exception:
                prior_batches_by_id = {}

        retry_batches = parse_retry_batches(args.retry_batches)
        if routing_cfg is not None:
            routing_policy = routing_cfg.to_policy_dict("stage1")

        try:
            output_md_text, batches, tool_details, warnings = extract_via_vision(
                selected_pages=selected_pages,
                page_pngs=page_pngs,
                work_root=work_root,
                prompt_path=Path(args.prompt),
                notation_hints=notation_hints,
                scan_tier=scan_tier,
                triage_pages_by_num=triage_pages,
                prior_batches_by_id=prior_batches_by_id,
                batch_size=batch_size,
                runner_cfg=runner_cfg,
                routing_cfg=routing_cfg,
                retry_batches=retry_batches,
                timeout_sec=args.timeout,
                max_retries=args.max_retries,
                force=args.force,
                dry_run=args.dry_run,
            )
        except GeminiCLIError as exc:
            raise SystemExit(str(exc)) from exc
        if args.dry_run:
            print("[stage1_extract] dry-run complete; no stage1_raw.md written.")
            return None

    out_md_path = Path(args.out) if args.out else (work_root / "stage1_raw.md")
    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    out_md_path.write_text(output_md_text, encoding="utf-8", newline="\n")
    warnings = pick_warnings + warnings

    # Extract lightweight per-page text/bbox layout for Stage 5 PNG auto-scroll (0 LLM calls)
    should_extract_layout = (
        has_pdf
        and pdf_path is not None
        and (backend != "tex" or bool(page_pngs))
        and (args.force_render or args.force or not layout_path.is_file())
    )
    if should_extract_layout and pdf_path is not None:
        try:
            extract_page_layout(
                pdf_path=pdf_path,
                selected_pages=selected_pages,
                citekey=args.citekey,
                source_sha256=str(manifest["source_sha256"]),
                out_path=layout_path,
                mineru_dir=work_root / "stage1_mineru",
            )
            print(f"  wrote: {layout_path}")
        except SystemExit:
            # PyMuPDF optional for tex-only flows
            pass

    log = Stage1ExtractionLog(
        citekey=args.citekey,
        backend=backend,
        source_pdf=str(pdf_path) if pdf_path is not None else "",
        source_sha256=str(manifest["source_sha256"]),
        selected_pages=selected_pages,
        output_md=str(out_md_path.resolve()),
        output_sha256=sha256_file(out_md_path),
        pages_dir=str(pages_dir.resolve()) if page_pngs else None,
        rendered_dpi=dpi if page_pngs else None,
        run_at=utc_now_iso(),
        pipeline_version=PIPELINE_VERSION,
        tool_details=tool_details,
        batches=batches,
        warnings=warnings,
        routing_policy=routing_policy,
    )

    log_path = work_root / "stage1_log.json"
    write_json(log_path, log.to_dict())

    print(f"  wrote: {out_md_path} ({len(output_md_text):,} chars)")
    print(f"  wrote: {log_path}")
    if warnings:
        print(f"  warnings ({len(warnings)}):")
        for w in warnings:
            print(f"    - {w}")
    return log


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scripts.stage1_extract",
        description="Stage 1: Extract raw LaTeX Markdown via TeX fast path, MinerU, or Gemini CLI vision OCR.",
    )
    p.add_argument("--citekey", required=True, help="Paper citekey matching work/<citekey>/manifest.json.")
    p.add_argument("--manifest", default=None, help="Optional explicit path to manifest.json.")
    p.add_argument("--work-dir", default="work", help="Base working directory (default: work).")
    p.add_argument("--out", default=None, help="Output path (default: work/<citekey>/stage1_raw.md).")
    p.add_argument(
        "--backend",
        choices=["auto", "tex", "mineru", "vision"],
        default="auto",
        help="Extraction backend (default: auto).",
    )
    # TeX fast-path options
    p.add_argument("--tex-path", default=None, help="Local .tex file, directory, or arXiv .tar.gz.")
    p.add_argument("--aux", default=None, help="Optional companion .aux file for exact label/citation numbers.")
    p.add_argument("--bbl", default=None, help="Optional companion .bbl file for exact bibliography citation labels.")
    p.add_argument("--bib", default=None, help="Optional companion .bib file for deterministic author-year citation labels.")
    p.add_argument(
        "--compile-aux",
        action="store_true",
        help="Opt-in: run a sandboxed pdflatex draft pass (-no-shell-escape) to generate exact .aux ground truth when no .aux is present (falls back to deterministic TeX parsing on failure).",
    )
    p.add_argument(
        "--tex-tool",
        choices=["auto", "pandoc", "latexml"],
        default="auto",
        help="Converter for tex backend (default: auto).",
    )
    # MinerU options
    p.add_argument("--mineru-cmd", default="mineru", help="MinerU CLI binary name (default: mineru).")
    p.add_argument("--mineru-backend", default=None, help="Optional MinerU -b backend override.")
    # Vision OCR & rendering options
    p.add_argument(
        "--dpi",
        type=int,
        default=0,
        help="PNG render DPI (default: 400 for Tier C, 300 for Tier A/B).",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="Pages per Gemini CLI call (default: 1 for Tier C, 2 for Tier A/B).",
    )
    p.add_argument(
        "--render-pages",
        action="store_true",
        help="Render companion PDF page PNGs even when using the tex backend (skipped by default for tex).",
    )
    p.add_argument("--no-render-pages", action="store_true", help="Skip page PNG rendering for tex/mineru.")
    p.add_argument("--force-render", action="store_true", help="Re-render existing page_XXX.png files.")
    p.add_argument(
        "--layout-only",
        action="store_true",
        help="Extract work/<citekey>/page_layout.json from source PDF for Stage 5 auto-scroll and exit (0 LLM calls).",
    )
    p.add_argument("--prompt", default=str(DEFAULT_PROMPT_PATH), help="Path to stage1_vision_ocr.txt.")
    p.add_argument("--notation-hints", default="", help="Inline notation hints for {{NOTATION_HINTS}}.")
    p.add_argument("--notation-file", default=None, help="UTF-8 file with notation hints.")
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
        help="Opt-in deterministic per-batch model routing: path to a JSON tier-map file (see models.example.json; env: MATH2MD_ADAPTIVE_MODELS).",
    )
    p.add_argument(
        "--retry-batches",
        default=None,
        help="Comma-separated batch numbers or IDs to re-run, e.g. '2,4' or 'batch_002'.",
    )
    p.add_argument("--timeout", type=int, default=300, help="Per-call timeout in seconds (default: 300).")
    p.add_argument("--max-retries", type=int, default=3, help="Max retries per batch (default: 3).")
    p.add_argument("--force", action="store_true", help="Re-run cached Stage 1 batches.")
    p.add_argument("--dry-run", action="store_true", help="Write rendered batch prompts without calling LLM.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_stage1(args)
    except GeminiCLIError as exc:
        raise SystemExit(str(exc)) from exc
    return 0


if __name__ == "__main__":
    sys.exit(main())
