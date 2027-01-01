"""Stage 5: Local HTML Side-by-Side QA Viewer & Sign-Off Applier for math2md (stdlib-only).

Usage (from repo root):
  Build HTML audit viewer (primary 30-min budget):
    python -m scripts.stage5_qa_viewer build --citekey smith1984
    python -m scripts.stage5_qa_viewer --citekey smith1984 --include-overflow --open

  Apply exported qa_decisions.json to produce stamped final Markdown:
    python -m scripts.stage5_qa_viewer apply --citekey smith1984 --decisions work/smith1984/qa_decisions.json
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
import json
import math
import os
import re
import sys
import webbrowser
from pathlib import Path
from typing import Any

from math2md.contracts import (
    PIPELINE_VERSION,
    Stage5SignoffLog,
    read_json,
    sha256_file,
    sha256_text,
    utc_now_iso,
    write_json,
    write_text_atomic,
)

VALID_QA_STATUSES = ("raw", "auto-checked", "statements-verified", "full-verified")
QA_AUDIT_LOG_RE = re.compile(r"<!--\s*QA_AUDIT_LOG\b.*?-->", re.DOTALL)
FRONTMATTER_RE = re.compile(r"\A(---\r?\n.*?\r?\n---)(\r?\n|$)", re.DOTALL)
QA_STATUS_LINE_RE = re.compile(r"(?m)^(qa_status\s*:\s*).*$")
PAGE_ANCHOR_RE = re.compile(r"<!--\s*p\.\s*(\d+)\s*-->")
EPISTEMIC_TAG_RE = re.compile(r"\[(ILLEGIBLE|UNCERTAIN|SIC)(?::[^\]]*)?\]")
TAG_RE = re.compile(r"\\tag\{([^}]+)\}")
LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+|\\[^A-Za-z\s]")
MATCH_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "are", "was",
        "were", "has", "had", "not", "but", "all", "any", "can", "into", "then",
        "than", "its", "our", "out", "one", "two", "also", "such", "each", "let",
    }
)


def count_epistemic_tags(markdown_text: str) -> dict[str, int]:
    """Count remaining [ILLEGIBLE], [UNCERTAIN], and [SIC] markers in document body."""
    body = QA_AUDIT_LOG_RE.sub("", markdown_text)
    fm_match = FRONTMATTER_RE.match(body)
    if fm_match:
        body = body[fm_match.end() :]
    counts = {"ILLEGIBLE": 0, "UNCERTAIN": 0, "SIC": 0}
    for m in EPISTEMIC_TAG_RE.finditer(body):
        counts[m.group(1)] += 1
    return counts


# ---------------------------------------------------------------------------
# Context Extraction, Linked Display Equations & Image Helpers
# ---------------------------------------------------------------------------

def _unquote_line(line: str) -> str:
    return re.sub(r"^\s*>\s?", "", line)


def _count_dd(lines: list[str]) -> int:
    return sum(len(re.findall(r"(?<!\\)\$\$", _unquote_line(ln))) for ln in lines)


def _is_standalone_epistemic_line(line: str) -> bool:
    unq = _unquote_line(line).strip()
    if not unq or not EPISTEMIC_TAG_RE.search(unq):
        return False
    remainder = EPISTEMIC_TAG_RE.sub("", unq).strip()
    return remainder == ""


def _starts_with_epistemic_tag(line: str) -> bool:
    """Return True if line begins with an epistemic marker (standalone or followed by trailing prose)."""
    unq = _unquote_line(line).lstrip()
    return bool(unq and EPISTEMIC_TAG_RE.match(unq))


def find_linked_display_block(
    lines: list[str],
    target_line: int,
) -> tuple[int | None, int | None]:
    """If target_line starts with an epistemic tag immediately after $$, return (start, end)."""
    total = len(lines)
    if target_line < 1 or target_line > total:
        return None, None
    if not _starts_with_epistemic_tag(lines[target_line - 1]):
        return None, None

    # Walk upward past at most 2 blank or empty blockquote lines
    probe = target_line - 1
    skipped = 0
    while probe >= 1 and skipped <= 2:
        unq = _unquote_line(lines[probe - 1]).strip()
        if unq == "":
            probe -= 1
            skipped += 1
            continue
        break
    if probe < 1:
        return None, None

    end_unq = _unquote_line(lines[probe - 1]).strip()
    dd_end = len(re.findall(r"(?<!\\)\$\$", end_unq))
    if dd_end == 0:
        return None, None
    if dd_end >= 2 and dd_end % 2 == 0:
        # Single-line $$ ... $$
        return probe, probe

    # Walk upward to matching opening $$
    scan = probe - 1
    while scan >= 1 and (probe - scan) <= 40:
        scan_unq = _unquote_line(lines[scan - 1]).strip()
        if len(re.findall(r"(?<!\\)\$\$", scan_unq)) % 2 == 1:
            return scan, probe
        scan -= 1
    return None, None


def extract_balanced_context(
    lines: list[str],
    target_line: int,
    radius: int = 6,
    max_expand: int = 60,
    *,
    min_include_line: int | None = None,
    max_include_line: int | None = None,
) -> tuple[int, int, str]:
    """Return 1-indexed (start_line, end_line, text) around target_line, balancing $$ blocks.

    For balanced documents, guarantees both:
      1. _count_dd(lines[:start - 1]) % 2 == 0  (never starts mid-$$ or on an orphan closing $$)
      2. _count_dd(lines[start - 1 : end]) % 2 == 0  (never ends mid-$$ or on an orphan opening $$)
    """
    total = len(lines)
    if total == 0:
        return 1, 1, ""

    center = max(1, min(target_line, total))
    safe_min = max(1, min(center, min_include_line if min_include_line is not None else center))
    safe_max = min(total, max(center, max_include_line if max_include_line is not None else center))

    start = max(1, min(center - radius, safe_min))
    end = min(total, max(center + radius, safe_max))

    # Phase 1: Ensure prefix before `start` has even $$ parity.
    if _count_dd(lines[: start - 1]) % 2 == 1:
        # If the cut-off preceding $$ block closes strictly before safe_min, trim it out cleanly
        trimmed = False
        for k in range(start, safe_min):
            if _count_dd([lines[k - 1]]) % 2 == 1:
                start = k + 1
                trimmed = True
                break
        if not trimmed:
            steps = 0
            while steps < max_expand and start > 1 and _count_dd(lines[: start - 1]) % 2 == 1:
                start -= 1
                steps += 1

    # Phase 2: Ensure window itself has even $$ parity (does not end mid-$$ block).
    if _count_dd(lines[start - 1 : end]) % 2 == 1:
        # If the unclosed trailing $$ block opens strictly after safe_max, trim it out cleanly
        trimmed = False
        for k in range(end, safe_max, -1):
            if _count_dd([lines[k - 1]]) % 2 == 1:
                end = k - 1
                trimmed = True
                break
        if not trimmed:
            steps = 0
            while steps < max_expand and end < total and _count_dd(lines[start - 1 : end]) % 2 == 1:
                end += 1
                steps += 1

    snippet = "\n".join(lines[start - 1 : end])
    return start, end, snippet


def _image_src_for_html(
    img_path: Path,
    html_dir: Path,
    embed_images: bool,
) -> str:
    if embed_images:
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    try:
        rel = os.path.relpath(img_path.resolve(), html_dir.resolve())
        return rel.replace("\\", "/")
    except ValueError:
        return img_path.resolve().as_uri()


def _collect_page_images(
    pages_dir: Path,
    needed_pages: set[int],
    html_dir: Path,
    embed_images: bool,
) -> dict[str, str]:
    """Map page number string -> relative URL or data URI for needed pages (+ adjacent pages)."""
    if not pages_dir.is_dir():
        return {}

    expanded_pages: set[int] = set()
    for p in needed_pages:
        expanded_pages.add(p)
        if p > 1:
            expanded_pages.add(p - 1)
        expanded_pages.add(p + 1)

    mapping: dict[str, str] = {}
    for p in sorted(expanded_pages):
        png = pages_dir / f"page_{p:03d}.png"
        if png.is_file():
            mapping[str(p)] = _image_src_for_html(png, html_dir, embed_images)
    return mapping


def _json_for_script_tag(payload: Any) -> str:
    """Serialize JSON safely for embedding inside an HTML <script type="application/json"> block."""
    raw = json.dumps(payload, ensure_ascii=False)
    return (
        raw.replace("<", "\\u003c")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


# ---------------------------------------------------------------------------
# Deterministic PNG Scan Region Localization (0 AI Tokens, Stdlib-Only)
# ---------------------------------------------------------------------------

def _build_page_line_spans(md_lines: list[str]) -> dict[int, tuple[int, int]]:
    """Map page_num -> 1-based (start_line, end_line) inclusive inside md_lines."""
    anchors: list[tuple[int, int]] = []
    audit_start = len(md_lines) + 1
    for lno, ln in enumerate(md_lines, start=1):
        if "QA_AUDIT_LOG" in ln and "<!--" in ln:
            audit_start = lno
            break
        m = PAGE_ANCHOR_RE.search(ln)
        if m:
            anchors.append((int(m.group(1)), lno))

    spans: dict[int, tuple[int, int]] = {}
    for i, (pnum, start_l) in enumerate(anchors):
        end_l = (anchors[i + 1][1] - 1) if (i + 1 < len(anchors)) else (audit_start - 1)
        if end_l >= start_l:
            spans[pnum] = (start_l, end_l)
    return spans


def _line_visual_weight(line: str, in_display: bool) -> float:
    unq = _unquote_line(line).strip()
    if not unq:
        return 0.35
    if unq.startswith("<!--"):
        return 0.0
    if unq == "$$":
        return 0.45
    if in_display:
        bonus = 0.7 if any(tok in unq for tok in (r"\frac", r"\sum", r"\int", r"\substack", r"\begin{")) else 0.0
        return 1.8 + bonus
    if unq.startswith("#"):
        return 2.0
    if _is_standalone_epistemic_line(line):
        return 0.0
    # Strip epistemic comments & estimate wrapped printed line count (~82 chars/line)
    cleaned = EPISTEMIC_TAG_RE.sub("", unq)
    return max(1.0, len(cleaned) / 82.0)


def compute_proportional_page_region(
    md_lines: list[str],
    page_spans: dict[int, tuple[int, int]],
    page: int | None,
    target_start: int,
    target_end: int,
) -> dict[str, Any] | None:
    """Estimate vertical [y0, y1] band within a page using weighted line heights (Tier 3 fallback)."""
    if page is None or page not in page_spans:
        return None
    p_start, p_end = page_spans[page]
    in_disp = False
    cum: list[float] = [0.0]
    for lno in range(p_start, p_end + 1):
        ln = md_lines[lno - 1]
        dd = len(re.findall(r"(?<!\\)\$\$", _unquote_line(ln)))
        w = _line_visual_weight(ln, in_disp or dd > 0)
        if dd % 2 == 1:
            in_disp = not in_disp
        cum.append(cum[-1] + w)

    total_w = max(cum[-1], 1.0)
    t0 = max(p_start, min(target_start, p_end))
    t1 = max(t0, min(target_end, p_end))
    frac0 = cum[t0 - p_start] / total_w
    frac1 = cum[t1 - p_start + 1] / total_w

    # Map [0, 1] into printed body zone [0.06, 0.94]
    y0 = 0.06 + frac0 * 0.88
    y1 = 0.06 + frac1 * 0.88
    if y1 - y0 < 0.065:
        mid = (y0 + y1) / 2.0
        y0 = max(0.03, mid - 0.035)
        y1 = min(0.97, mid + 0.035)
    y0 = round(max(0.02, min(0.96, y0)), 4)
    y1 = round(max(y0 + 0.03, min(0.98, y1)), 4)
    return {
        "y0": y0,
        "y1": y1,
        "y_center": round((y0 + y1) / 2.0, 4),
        "confidence": "approx",
        "method": "proportional",
    }


def _load_tex_source_lines(
    work_root: Path,
    manifest: dict[str, Any],
) -> tuple[str | None, list[str]]:
    """Locate the original .tex file (or fallback to stage1_raw.md) for TeX-mode Stage 5 review."""
    candidates: list[tuple[Path, str]] = []

    s1_log_path = work_root / "stage1_log.json"
    if s1_log_path.is_file():
        try:
            s1_log = read_json(s1_log_path)
            main_tex = (s1_log.get("tool_details") or {}).get("main_tex")
            if main_tex:
                p = Path(str(main_tex))
                if p.is_file():
                    candidates.append((p, p.name))
        except Exception:
            pass

    if manifest.get("tex_path"):
        tp = Path(str(manifest["tex_path"]))
        if tp.is_file() and tp.suffix.lower() == ".tex":
            candidates.append((tp, tp.name))
        elif tp.is_dir():
            tex_files = sorted(tp.rglob("*.tex"))
            if tex_files:
                ranked = sorted(
                    tex_files,
                    key=lambda f: (
                        r"\begin{document}" in f.read_text(encoding="utf-8", errors="ignore"),
                        f.stat().st_size,
                    ),
                    reverse=True,
                )
                candidates.append((ranked[0], ranked[0].name))

    raw_md = work_root / "stage1_raw.md"
    if raw_md.is_file():
        candidates.append((raw_md, "stage1_raw.md"))

    for path, label in candidates:
        try:
            text = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
            return label, text.splitlines()
        except Exception:
            continue

    return None, []


def _read_balanced_braces(text: str, open_idx: int) -> tuple[str | None, int]:
    """Read a balanced `{...}` group starting at `open_idx`; return (inner, next_idx)."""
    if open_idx >= len(text) or text[open_idx] != "{":
        return None, open_idx
    depth = 0
    i = open_idx
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i], i + 1
        i += 1
    return None, open_idx


def _extract_simple_tex_macros(tex_lines: list[str]) -> list[tuple[re.Pattern[str], str]]:
    """Extract 0-argument preamble macros (e.g., \\newcommand{\\a}{\\alpha}, \\def\\b{\\beta}).

    Uses strict command-boundary matching `(?![A-Za-z])` so 1-letter macros like `\\a`
    never corrupt longer commands like `\\alpha` or `\\align`.
    """
    preamble_lines: list[str] = []
    for ln in tex_lines:
        if r"\begin{document}" in ln:
            break
        preamble_lines.append(re.split(r"(?<!\\)%", ln, maxsplit=1)[0])
    preamble = "\n".join(preamble_lines)
    if not preamble.strip():
        return []

    macros: dict[str, str] = {}

    # 1. \newcommand / \renewcommand (0-arg only, skipping [n] argument definitions)
    nc_re = re.compile(
        r"\\(?:re)?newcommand\*?\s*(?:\{\\([A-Za-z]+)\}|\\([A-Za-z]+)(?![A-Za-z]))\s*"
    )
    for m in nc_re.finditer(preamble):
        name = m.group(1) or m.group(2)
        if not name:
            continue
        rest_pos = m.end()
        if rest_pos < len(preamble) and preamble[rest_pos] == "[":
            # Takes parameters (or optional default) — skip to stay deterministic and safe
            continue
        body, _ = _read_balanced_braces(preamble, rest_pos)
        if body is None:
            continue
        body_clean = body.strip()
        if not body_clean or len(body_clean) > 80 or "#1" in body_clean:
            continue
        if re.search(rf"\\{re.escape(name)}(?![A-Za-z])", body_clean):
            continue
        macros[name] = body_clean

    # 2. \def\foo{bar} (0-arg only: immediately followed by `{`)
    def_re = re.compile(r"\\(?:g|e|x)?def\s*\\([A-Za-z]+)(?![A-Za-z])\s*")
    for m in def_re.finditer(preamble):
        name = m.group(1)
        if not name or name in macros:
            continue
        rest_pos = m.end()
        if rest_pos >= len(preamble) or preamble[rest_pos] != "{":
            continue
        body, _ = _read_balanced_braces(preamble, rest_pos)
        if body is None:
            continue
        body_clean = body.strip()
        if not body_clean or len(body_clean) > 80 or "#1" in body_clean:
            continue
        if re.search(rf"\\{re.escape(name)}(?![A-Za-z])", body_clean):
            continue
        macros[name] = body_clean

    # Sort longer names first for deterministic replacement
    compiled: list[tuple[re.Pattern[str], str]] = []
    for name in sorted(macros, key=len, reverse=True):
        compiled.append((re.compile(rf"\\{re.escape(name)}(?![A-Za-z])"), macros[name]))
    return compiled


def _expand_simple_macros_bounded(
    text: str,
    macros: list[tuple[re.Pattern[str], str]],
    max_passes: int = 3,
) -> str:
    """Expand 0-arg preamble macros in memory with a hard pass cap to prevent cycles."""
    if not macros or "\\" not in text:
        return text
    current = text
    for _ in range(max_passes):
        updated = current
        for pat, repl in macros:
            if "\\" not in updated:
                break
            updated = pat.sub(lambda _m, r=repl: r, updated)
        if updated == current:
            break
        current = updated
    return current


def _extract_tex_match_tokens(text: str) -> set[str]:
    """Extract informative prose, LaTeX command, and compact math tokens for TeX alignment."""
    toks = set(_tokenize_for_layout_match(text))
    for cmd in re.findall(r"\\([A-Za-z]{2,})", text):
        toks.add("\\" + cmd.lower())
    # Compact math structures like Q(y), P(x), H(x,y), 3/2, -3/2, c(\Lambda)
    for fn_call in re.findall(r"\b([A-Za-z]\([A-Za-z0-9,\\ ]{1,12}\))", text):
        compact = re.sub(r"\s+", "", fn_call).lower()
        if len(compact) >= 3:
            toks.add("math:" + compact)
    for frac_tok in re.findall(r"\d+/\d+", text):
        toks.add("frac:" + frac_tok)
    return toks


def _prepare_tex_source_index(tex_lines: list[str]) -> dict[str, Any]:
    """Precompute macro-expanded per-line tokens, IDF weights, and section spans for fast TeX lookup."""
    body_start = 1
    for idx, ln in enumerate(tex_lines, start=1):
        if r"\begin{document}" in ln:
            body_start = idx
            break

    macros = _extract_simple_tex_macros(tex_lines)
    expanded_lines: list[str] = []
    line_tokens: list[set[str]] = []
    df: dict[str, int] = {}
    sections: list[tuple[int, set[str]]] = []
    sec_re = re.compile(r"\\(?:sub)*section\*?\s*(?:\[[^\]]*\])?\s*\{")

    for idx, ln in enumerate(tex_lines, start=1):
        uncommented = re.split(r"(?<!\\)%", ln, maxsplit=1)[0]
        expanded = _expand_simple_macros_bounded(uncommented, macros, max_passes=3) if idx >= body_start else uncommented
        expanded_lines.append(expanded)
        toks = _extract_tex_match_tokens(expanded)
        line_tokens.append(toks)
        for t in toks:
            df[t] = df.get(t, 0) + 1

        if idx >= body_start:
            ms = sec_re.search(uncommented)
            if ms:
                title, _ = _read_balanced_braces(uncommented, ms.end() - 1)
                if title:
                    title_toks = set(_tokenize_for_layout_match(title))
                    if title_toks:
                        sections.append((idx, title_toks))

    n_lines = max(len(tex_lines), 1)
    idf: dict[str, float] = {
        tok: 1.0 / (1.0 + math.log(1.0 + cnt))
        for tok, cnt in df.items()
    }
    return {
        "body_start": body_start,
        "expanded_lines": expanded_lines,
        "line_tokens": line_tokens,
        "idf": idf,
        "sections": sections,
        "n_lines": n_lines,
    }


def _active_markdown_heading_tokens(md_lines: list[str], target_line: int) -> set[str]:
    """Return normalized tokens of the nearest Markdown `#` heading above `target_line`."""
    for idx in range(min(target_line, len(md_lines)) - 1, -1, -1):
        m = re.match(r"^\s*#{1,6}\s+(.+?)\s*$", md_lines[idx])
        if m:
            title = re.sub(r"\{#[^}]+\}\s*$", "", m.group(1)).strip()
            toks = set(_tokenize_for_layout_match(title))
            if toks:
                return toks
    return set()


def locate_tex_source_region(
    md_lines: list[str],
    tex_lines: list[str],
    tex_filename: str,
    tex_index: dict[str, Any],
    *,
    target_start: int,
    target_end: int,
    match_text: str | None = None,
    category: str = "",
    snippet_radius: int = 10,
) -> dict[str, Any] | None:
    """Locate the matching region in the original .tex file for a Stage 5 QA item."""
    if not tex_lines:
        return None

    n_tex = len(tex_lines)
    n_md = max(len(md_lines), 1)
    body_start: int = int(tex_index.get("body_start", 1))
    expanded_lines: list[str] = tex_index.get("expanded_lines") or tex_lines
    line_tokens: list[set[str]] = tex_index["line_tokens"]
    idf: dict[str, float] = tex_index["idf"]
    sections: list[tuple[int, set[str]]] = tex_index.get("sections") or []

    # Build target slice excluding synthetic Stage 3 epistemic tag lines unless nothing else exists
    raw_target_lines = [
        ln
        for ln in md_lines[target_start - 1 : target_end]
        if not _is_standalone_epistemic_line(ln)
    ]
    if not raw_target_lines:
        raw_target_lines = md_lines[target_start - 1 : target_end]
    target_slice = "\n".join(raw_target_lines)

    # Broader surrounding context (±5 non-tag, non-comment lines) so short equations anchor accurately
    ctx_lines_list: list[str] = []
    for k in range(max(1, target_start - 5), min(n_md, target_end + 5) + 1):
        if target_start <= k <= target_end:
            continue
        ln = md_lines[k - 1]
        if ln.strip().startswith("<!--") or _is_standalone_epistemic_line(ln):
            continue
        ctx_lines_list.append(ln)
    context_slice = "\n".join(ctx_lines_list)

    query_tokens = _extract_tex_match_tokens(target_slice)
    ctx_tokens = _extract_tex_match_tokens(context_slice) - query_tokens

    needles: list[str] = []
    is_flag_cat = category.startswith("flag_")
    if match_text:
        mt = match_text.strip()
        if is_flag_cat:
            # Extract quoted source excerpt from `[SIC: p.1, source prints <X>, likely <Y>]`
            m_src = re.search(r"source prints\s+(.+?)(?:,\s*likely\b|\]|$)", mt, re.IGNORECASE)
            if m_src:
                src_phrase = m_src.group(1).strip()
                query_tokens |= _extract_tex_match_tokens(src_phrase)
                # Extract parenthesized math factor if present (e.g. `(1-\beta^{-1} q^{-3/2}y)`)
                for m_fac in re.finditer(r"\([^()]{5,}\)", src_phrase):
                    needles.append(re.sub(r"\s+", "", m_fac.group(0)))
        elif mt:
            stripped_parens = mt.strip("()[]")
            if len(stripped_parens) >= 3:
                needles.append(stripped_parens)
            if len(mt) >= 3 and mt not in needles:
                needles.append(mt)
    for m_tag in re.finditer(r"\\tag\{([^}]+)\}", target_slice):
        needles.append(m_tag.group(1).strip())

    # Map active Markdown heading to matching TeX section range (soft strong bonus)
    sec_span: tuple[int, int] | None = None
    heading_toks = _active_markdown_heading_tokens(md_lines, target_start)
    if heading_toks and sections:
        best_sec_idx: int | None = None
        best_sec_ov = 0.0
        for s_idx, (_s_line, s_toks) in enumerate(sections):
            ov = len(heading_toks & s_toks) / max(len(heading_toks), 1)
            if ov > best_sec_ov and ov >= 0.5:
                best_sec_ov = ov
                best_sec_idx = s_idx
        if best_sec_idx is not None:
            s_start = sections[best_sec_idx][0]
            s_end = (
                sections[best_sec_idx + 1][0] - 1
                if best_sec_idx + 1 < len(sections)
                else n_tex
            )
            sec_span = (s_start, s_end)

    md_ratio = max(0.0, min(1.0, target_start / n_md))
    body_span = max(1, n_tex - body_start + 1)
    expected_tex_line = body_start + md_ratio * body_span

    win_size = max(1, min(6, (target_end - target_start + 1) + 2))
    search_start_idx = max(0, body_start - 1)

    best_score = -1.0
    best_start_idx = search_start_idx
    best_end_idx = min(n_tex - 1, search_start_idx + win_size - 1)

    for i in range(search_start_idx, n_tex):
        j = min(n_tex - 1, i + win_size - 1)
        win_toks: set[str] = set()
        for k in range(i, j + 1):
            win_toks |= line_tokens[k]

        overlap_q = query_tokens & win_toks
        overlap_c = ctx_tokens & win_toks
        score = sum(2.5 * idf.get(t, 0.5) for t in overlap_q) + sum(
            0.55 * idf.get(t, 0.5) for t in overlap_c
        )

        if needles:
            win_raw = "\n".join(tex_lines[i : j + 1])
            win_exp = "\n".join(expanded_lines[i : j + 1])
            win_exp_compact = re.sub(r"\s+", "", win_exp)
            for nd in needles:
                if nd in win_raw or nd in win_exp or nd in win_exp_compact:
                    score += 7.0

        if sec_span is not None and sec_span[0] <= (i + 1) <= sec_span[1]:
            score += 4.5

        dist_frac = abs((i + 1) - expected_tex_line) / max(body_span, 1)
        score -= 0.6 * dist_frac

        if score > best_score:
            best_score = score
            best_start_idx = i
            best_end_idx = j

    # Narrow best window down to the single highest-scoring lines when matching a focused formula/flag
    if best_end_idx > best_start_idx and (needles or query_tokens):
        best_line_scores: list[tuple[float, int]] = []
        for k in range(best_start_idx, best_end_idx + 1):
            ls = sum(2.5 * idf.get(t, 0.5) for t in (query_tokens & line_tokens[k]))
            if needles:
                exp_c = re.sub(r"\s+", "", expanded_lines[k])
                for nd in needles:
                    if nd in tex_lines[k] or nd in expanded_lines[k] or nd in exp_c:
                        ls += 7.0
            best_line_scores.append((ls, k))
        max_ls = max(s for s, _ in best_line_scores)
        if max_ls > 0:
            hit_ks = [k for s, k in best_line_scores if s >= max_ls * 0.45]
            if hit_ks:
                best_start_idx = min(hit_ks)
                best_end_idx = max(hit_ks)

    while best_start_idx < best_end_idx and not tex_lines[best_start_idx].strip():
        best_start_idx += 1
    while best_end_idx > best_start_idx and not tex_lines[best_end_idx].strip():
        best_end_idx -= 1

    match_start = best_start_idx + 1
    match_end = best_end_idx + 1
    ctx_s = max(1, match_start - snippet_radius)
    ctx_e = min(n_tex, match_end + snippet_radius)

    return {
        "filename": tex_filename,
        "start_line": ctx_s,
        "end_line": ctx_e,
        "match_start": match_start,
        "match_end": match_end,
        "confidence": "matched" if best_score >= 3.5 else "approx",
        "lines": tex_lines[ctx_s - 1 : ctx_e],
    }


def _tokenize_for_layout_match(text: str) -> list[str]:
    stripped = EPISTEMIC_TAG_RE.sub(" ", text)
    stripped = re.sub(r"<!--.*?-->", " ", stripped)
    stripped = LATEX_CMD_RE.sub(" ", stripped)
    tokens: list[str] = []
    for tok in MATCH_TOKEN_RE.findall(stripped.lower()):
        if len(tok) >= 3 and tok not in STOPWORDS:
            tokens.append(tok)
    return tokens


def _extract_equation_tags(text: str) -> list[str]:
    return [m.group(1).strip() for m in TAG_RE.finditer(text) if m.group(1).strip()]


def _best_layout_window(
    layout_lines: list[dict[str, Any]],
    query_tokens: list[str],
    eq_tags: list[str],
    approx_y: float,
    token_df: Counter[str],
) -> tuple[float, float, float] | None:
    """Return (score, y0, y1) for the best matching 1..3-line window in layout_lines."""
    if not layout_lines or (not query_tokens and not eq_tags):
        return None
    q_set = set(query_tokens)
    best: tuple[float, float, float] | None = None

    n = len(layout_lines)
    for i in range(n):
        for span in (1, 2, 3):
            j = i + span
            if j > n:
                break
            window = layout_lines[i:j]
            win_text = " ".join(str(ln.get("text") or "") for ln in window)
            y0 = float(window[0].get("y0", 0.0))
            y1 = float(window[-1].get("y1", y0 + 0.03))
            if y1 - y0 > 0.22:
                continue

            score = 0.0
            if eq_tags:
                for tag in eq_tags:
                    if f"({tag})" in win_text or re.search(rf"(?<!\d){re.escape(tag)}(?!\d)", win_text):
                        score += 6.0

            if q_set:
                win_tokens = set(_tokenize_for_layout_match(win_text))
                overlap = q_set & win_tokens
                for tok in overlap:
                    rarity = 1.0 / max(1, token_df.get(tok, 1))
                    score += (1.0 + min(len(tok), 8) * 0.15) * (0.6 + rarity)

            if score <= 0.0:
                continue

            # Mild positional tie-breaker favoring proximity to proportional estimate
            y_mid = (y0 + y1) / 2.0
            dist_penalty = abs(y_mid - approx_y) * 1.4
            span_penalty = (span - 1) * 0.25
            final_score = score - dist_penalty - span_penalty

            if best is None or final_score > best[0]:
                best = (final_score, y0, y1)

    return best


def _nearest_prose_text(
    md_lines: list[str],
    p_start: int,
    p_end: int,
    ref_line: int,
    direction: int,
) -> str:
    """Collect up to 2 non-display prose lines above (direction=-1) or below (+1) ref_line."""
    collected: list[str] = []
    cur = ref_line + direction
    steps = 0
    in_disp = False
    while p_start <= cur <= p_end and steps < 24 and len(collected) < 2:
        raw = md_lines[cur - 1]
        unq = _unquote_line(raw).strip()
        steps += 1
        cur += direction
        if not unq or unq.startswith("<!--") or _is_standalone_epistemic_line(raw):
            continue
        dd_cnt = len(re.findall(r"(?<!\\)\$\$", unq))
        if dd_cnt % 2 == 1:
            in_disp = not in_disp
            continue
        if in_disp or dd_cnt >= 2:
            continue
        if len(_tokenize_for_layout_match(unq)) >= 2:
            collected.append(unq)
    return " ".join(collected)


TALL_MATH_OP_RE = re.compile(
    r"\\(?:d?frac|t?frac|sum|int|iint|iiint|oint|prod|bigcup|bigcap|bigoplus|bigotimes|substack|"
    r"begin\{(?:pmatrix|bmatrix|vmatrix|Bmatrix|Vmatrix|cases|array|matrix)\})"
)


def _estimate_display_height(
    focus_slice: str,
    approx: dict[str, Any] | None,
) -> float:
    """Estimate minimum normalized page height for a display math block from its rows & tall ops."""
    body_lines: list[str] = []
    for raw_ln in focus_slice.splitlines():
        unq = _unquote_line(raw_ln).strip()
        if not unq or unq == "$$" or unq.startswith("<!--") or _is_standalone_epistemic_line(raw_ln):
            continue
        if re.fullmatch(r"\\(?:begin|end)\{[A-Za-z0-9*]+\}", unq):
            continue
        body_lines.append(unq)

    joined = "\n".join(body_lines)
    # Split on LaTeX linebreaks `\\` (excluding trailing `\\` at end of block)
    rows = [
        seg.strip()
        for seg in re.split(r"\\\\(?:\s*\[[^\]]*\])?", joined)
        if seg.strip()
    ]
    row_count = max(1, len(rows))
    tall_rows = sum(1 for r in rows if TALL_MATH_OP_RE.search(r))

    est = 0.022 + row_count * 0.036 + tall_rows * 0.022
    approx_h = (
        float(approx["y1"]) - float(approx["y0"])
        if approx and approx.get("y0") is not None and approx.get("y1") is not None
        else 0.0
    )
    return round(min(0.38, max(0.065, est, approx_h)), 4)


def compute_item_scan_region(
    md_lines: list[str],
    page_spans: dict[int, tuple[int, int]],
    page_layout: dict[str, Any] | None,
    *,
    page: int | None,
    target_start: int,
    target_end: int,
    linked_start: int | None = None,
    linked_end: int | None = None,
) -> dict[str, Any] | None:
    """Locate item's vertical band [y0, y1] on page scan (Tier 1/2 layout match -> Tier 3 proportional)."""
    focus_start = linked_start if linked_start is not None else target_start
    focus_end = max(target_end, linked_end or target_end)

    approx = compute_proportional_page_region(md_lines, page_spans, page, focus_start, focus_end)
    if page is None or not page_layout:
        return approx

    pg_entry = (page_layout.get("pages") or {}).get(str(page))
    if not pg_entry:
        return approx
    layout_lines = pg_entry.get("lines") or []
    layout_source = str(pg_entry.get("source") or "pdf_text")
    if not layout_lines:
        return approx

    p_start, p_end = page_spans.get(page, (1, len(md_lines)))
    approx_y = float(approx["y_center"]) if approx else 0.5

    # Precompute per-page token document frequency for distinctiveness weighting
    token_df: Counter[str] = Counter()
    for ln in layout_lines:
        for tok in set(_tokenize_for_layout_match(str(ln.get("text") or ""))):
            token_df[tok] += 1

    focus_slice = "\n".join(md_lines[max(1, focus_start) - 1 : min(len(md_lines), focus_end)])
    direct_tokens = _tokenize_for_layout_match(focus_slice)
    eq_tags = _extract_equation_tags(focus_slice)
    is_display_focus = ("$$" in focus_slice) or (linked_start is not None)

    direct_match = _best_layout_window(layout_lines, direct_tokens, eq_tags, approx_y, token_df)
    strong_direct = direct_match is not None and (
        direct_match[0] >= 3.2 or (eq_tags and direct_match[0] >= 4.5)
    )

    # Non-display (prose / inline math): keep tight direct match immediately
    if not is_display_focus and strong_direct:
        assert direct_match is not None
        _, y0, y1 = direct_match
        y0 = round(max(0.01, y0 - 0.015), 4)
        y1 = round(min(0.99, max(y0 + 0.055, y1 + 0.015)), 4)
        return {
            "y0": y0,
            "y1": y1,
            "y_center": round((y0 + y1) / 2.0, 4),
            "confidence": "matched",
            "method": layout_source,
        }

    # Bracket via prose above & below (essential for multi-line / tall display equations)
    above_text = _nearest_prose_text(md_lines, p_start, p_end, focus_start, -1)
    below_text = _nearest_prose_text(md_lines, p_start, p_end, focus_end, +1)
    above_match = _best_layout_window(
        layout_lines,
        _tokenize_for_layout_match(above_text),
        [],
        max(0.05, approx_y - 0.08),
        token_df,
    )
    below_match = _best_layout_window(
        layout_lines,
        _tokenize_for_layout_match(below_text),
        [],
        min(0.95, approx_y + 0.08),
        token_df,
    )

    has_prose_bracket = (
        above_match is not None
        and below_match is not None
        and above_match[0] >= 2.0
        and below_match[0] >= 2.0
        and above_match[2] <= below_match[1] + 0.03
        and (below_match[1] - above_match[2]) <= 0.42
    )

    if is_display_focus:
        expected_h = _estimate_display_height(focus_slice, approx)

        # Best case: strong direct anchor + prose above & below consistently bracketing full equation
        if has_prose_bracket:
            assert above_match is not None and below_match is not None
            by0 = above_match[2]
            by1 = below_match[1]
            if (
                strong_direct
                and direct_match is not None
                and by0 - 0.04 <= direct_match[1]
                and direct_match[2] <= by1 + 0.04
            ):
                y0 = round(max(0.01, min(by0, direct_match[1]) - 0.008), 4)
                y1 = round(min(0.99, max(y0 + 0.06, max(by1, direct_match[2]) + 0.008)), 4)
                return {
                    "y0": y0,
                    "y1": y1,
                    "y_center": round((y0 + y1) / 2.0, 4),
                    "confidence": "matched",
                    "method": layout_source,
                }
            if not strong_direct:
                y0 = round(max(0.01, by0 - 0.01), 4)
                y1 = round(min(0.99, max(y0 + 0.06, by1 + 0.01)), 4)
                return {
                    "y0": y0,
                    "y1": y1,
                    "y_center": round((y0 + y1) / 2.0, 4),
                    "confidence": "matched",
                    "method": layout_source,
                }

        # Strong direct match without a full two-sided prose bracket (e.g. top/bottom of page)
        if strong_direct and direct_match is not None:
            _, dy0, dy1 = direct_match
            has_above = above_match is not None and above_match[0] >= 2.0 and above_match[2] <= dy0 + 0.03
            has_below = below_match is not None and below_match[0] >= 2.0 and below_match[1] >= dy1 - 0.03
            upper_lim = max(0.01, above_match[2] - 0.008) if has_above and above_match is not None else 0.01
            lower_lim = min(0.99, below_match[1] + 0.008) if has_below and below_match is not None else 0.99

            y0 = max(upper_lim, dy0 - 0.02)
            y1 = min(lower_lim, dy1 + 0.02)
            if y1 - y0 < expected_h:
                deficit = expected_h - (y1 - y0)
                if has_above and not has_below:
                    y1 = min(lower_lim, y0 + expected_h)
                elif has_below and not has_above:
                    y0 = max(upper_lim, y1 - expected_h)
                else:
                    y0 = max(upper_lim, y0 - deficit * 0.25)
                    y1 = min(lower_lim, max(y1 + deficit * 0.75, y0 + expected_h))
            y0 = round(max(0.01, y0), 4)
            y1 = round(min(0.99, max(y0 + 0.055, y1)), 4)
            return {
                "y0": y0,
                "y1": y1,
                "y_center": round((y0 + y1) / 2.0, 4),
                "confidence": "matched",
                "method": layout_source,
            }
    elif has_prose_bracket:
        assert above_match is not None and below_match is not None
        y0 = round(max(0.01, above_match[2] - 0.01), 4)
        y1 = round(min(0.99, max(y0 + 0.06, below_match[1] + 0.01)), 4)
        return {
            "y0": y0,
            "y1": y1,
            "y_center": round((y0 + y1) / 2.0, 4),
            "confidence": "matched",
            "method": layout_source,
        }

    min_fallback_h = _estimate_display_height(focus_slice, approx) if is_display_focus else 0.06

    # Moderate direct match
    if direct_match is not None and direct_match[0] >= 2.0:
        _, y0, y1 = direct_match
        y0 = round(max(0.01, y0 - 0.02), 4)
        y1 = round(min(0.99, max(y0 + min_fallback_h, y1 + 0.02)), 4)
        return {
            "y0": y0,
            "y1": y1,
            "y_center": round((y0 + y1) / 2.0, 4),
            "confidence": "matched",
            "method": layout_source,
        }

    # Single-sided prose anchor fallback (anchored just below above_prose or above below_prose)
    single_span = max(0.12, min_fallback_h)
    if above_match is not None and above_match[0] >= 2.5:
        y0 = round(max(0.01, above_match[2] - 0.005), 4)
        y1 = round(min(0.99, y0 + single_span), 4)
        return {
            "y0": y0,
            "y1": y1,
            "y_center": round((y0 + y1) / 2.0, 4),
            "confidence": "matched",
            "method": layout_source,
        }
    if below_match is not None and below_match[0] >= 2.5:
        y1 = round(min(0.99, below_match[1] + 0.005), 4)
        y0 = round(max(0.01, y1 - single_span), 4)
        return {
            "y0": y0,
            "y1": y1,
            "y_center": round((y0 + y1) / 2.0, 4),
            "confidence": "matched",
            "method": layout_source,
        }

    return approx


# ---------------------------------------------------------------------------
# QA_AUDIT_LOG Formatting & Stamping
# ---------------------------------------------------------------------------

def render_qa_audit_log_block(
    *,
    citekey: str,
    qa_status: str,
    reviewer: str,
    reviewed_at: str,
    stage4_passed: bool | None,
    budget_report: dict[str, Any],
    counts_by_status: dict[str, int],
    applied_edits: int,
    included_overflow: bool,
    source_sha256: str,
    remaining_epistemic: dict[str, int] | None = None,
    notes: str = "",
) -> str:
    scheduled_by_risk = budget_report.get("scheduled_by_risk") or {}
    overflow_by_risk = budget_report.get("overflow_by_risk") or {}
    ep = remaining_epistemic or {"ILLEGIBLE": 0, "UNCERTAIN": 0, "SIC": 0}
    clean_notes = " ".join(notes.splitlines()).strip() or "none"

    def _risk_summary(d: dict[str, Any]) -> str:
        return (
            f"CRITICAL={d.get('CRITICAL', 0)}, "
            f"HIGH={d.get('HIGH', 0)}, "
            f"MEDIUM={d.get('MEDIUM', 0)}"
        )

    passed_str = (
        "true" if stage4_passed is True else ("false" if stage4_passed is False else "unknown")
    )
    lines = [
        "<!-- QA_AUDIT_LOG",
        f"pipeline_version: {PIPELINE_VERSION}",
        f"citekey: {citekey}",
        f"qa_status: {qa_status}",
        f"stage4_passed: {passed_str}",
        f"qa_budget_minutes: {budget_report.get('budget_minutes', 30.0)}",
        f"qa_primary_scheduled: {budget_report.get('scheduled_count', 0)} ({budget_report.get('scheduled_minutes', 0.0)}m; {_risk_summary(scheduled_by_risk)})",
        f"qa_overflow_remaining: {budget_report.get('overflow_count', 0)} ({budget_report.get('overflow_minutes', 0.0)}m; {_risk_summary(overflow_by_risk)})",
        f"qa_overflow_included_in_review: {'true' if included_overflow else 'false'}",
        f"qa_has_mid_to_high_overflow: {'true' if budget_report.get('has_mid_to_high_overflow') else 'false'}",
        f"stage5_pass: {counts_by_status.get('pass', 0)}",
        f"stage5_edit: {counts_by_status.get('edit', 0)}",
        f"stage5_flagged: {counts_by_status.get('flagged', 0)}",
        f"stage5_pending: {counts_by_status.get('pending', 0)}",
        f"stage5_applied_edits: {applied_edits}",
        f"remaining_epistemic_illegible: {ep.get('ILLEGIBLE', 0)}",
        f"remaining_epistemic_uncertain: {ep.get('UNCERTAIN', 0)}",
        f"remaining_epistemic_sic: {ep.get('SIC', 0)}",
        f"source_markdown_sha256: {source_sha256}",
        f"reviewer: {reviewer.strip() or 'unspecified'}",
        f"reviewed_at: {reviewed_at}",
        f"notes: {clean_notes}",
        "-->",
    ]
    return "\n".join(lines)


def update_frontmatter_qa_status(markdown_text: str, qa_status: str) -> str:
    match = FRONTMATTER_RE.match(markdown_text)
    if not match:
        return markdown_text
    fm = match.group(1)
    rest = markdown_text[match.end(1) :]
    quoted_status = f'"{qa_status}"'
    if QA_STATUS_LINE_RE.search(fm):
        new_fm = QA_STATUS_LINE_RE.sub(rf"\g<1>{quoted_status}", fm, count=1)
    else:
        new_fm = fm[:-3] + f"qa_status: {quoted_status}\n---"
    return new_fm + rest


def stamp_audit_log_footer(markdown_text: str, audit_block: str) -> str:
    clean_block = audit_block.strip()
    if QA_AUDIT_LOG_RE.search(markdown_text):
        matches = list(QA_AUDIT_LOG_RE.finditer(markdown_text))
        last = matches[-1]
        return (
            markdown_text[: last.start()]
            + clean_block
            + markdown_text[last.end() :]
        )
    return markdown_text.rstrip() + "\n\n" + clean_block + "\n"


# ---------------------------------------------------------------------------
# HTML Viewer Builder
# ---------------------------------------------------------------------------

def _katex_head_tags(katex_dir: Path | None, html_dir: Path) -> str:
    if katex_dir is not None:
        try:
            rel = os.path.relpath(katex_dir.resolve(), html_dir.resolve()).replace("\\", "/")
        except ValueError:
            rel = katex_dir.resolve().as_uri().rstrip("/")
        return (
            f'  <link rel="stylesheet" href="{rel}/katex.min.css">\n'
            f'  <script defer src="{rel}/katex.min.js"></script>\n'
            f'  <script defer src="{rel}/contrib/auto-render.min.js"></script>'
        )
    base = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist"
    return (
        f'  <link rel="stylesheet" href="{base}/katex.min.css">\n'
        f'  <script defer src="{base}/katex.min.js"></script>\n'
        f'  <script defer src="{base}/contrib/auto-render.min.js"></script>'
    )


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>math2md QA Viewer — __CITEKEY__</title>
__KATEX_TAGS__
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --panel-2: #162033;
      --border: #334155;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --focus: #2563eb;
      --ok: #22c55e;
      --warn: #f59e0b;
      --danger: #ef4444;
      --edit: #a855f7;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      height: 100vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    header {
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      padding: 9px 16px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }
    .title-group { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .title-group h1 { font-size: 16px; margin: 0; font-weight: 700; }
    .pill {
      display: inline-flex; align-items: center; gap: 4px;
      padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600;
      border: 1px solid var(--border); background: var(--panel-2);
    }
    .pill.ok { border-color: var(--ok); color: #86efac; background: rgba(34,197,94,0.12); }
    .pill.danger { border-color: var(--danger); color: #fca5a5; background: rgba(239,68,68,0.15); }
    .pill.warn { border-color: var(--warn); color: #fde68a; background: rgba(245,158,11,0.15); }
    .pill.info { border-color: var(--accent); color: #bae6fd; background: rgba(56,189,248,0.14); }
    .pill.critical { background: #7f1d1d; color: #fecaca; border-color: #ef4444; }
    .pill.high { background: #78350f; color: #fde68a; border-color: #f59e0b; }
    .pill.medium { background: #1e3a5f; color: #bae6fd; border-color: #38bdf8; }

    .banner {
      padding: 8px 16px;
      font-size: 13px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      border-bottom: 1px solid var(--border);
    }
    .banner.info { background: #172554; color: #dbeafe; }
    .banner.warn { background: #451a03; color: #fef3c7; border-bottom-color: #d97706; }
    .banner.danger { background: #450a0a; color: #fee2e2; border-bottom-color: #dc2626; }
    .banner code {
      background: rgba(0,0,0,0.35); padding: 2px 6px; border-radius: 4px; font-size: 12px;
    }

    .toolbar {
      display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
    }
    button, select, input[type="text"] {
      background: var(--panel-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 5px 10px;
      font-size: 13px;
    }
    button { cursor: pointer; font-weight: 600; }
    button:hover { border-color: var(--accent); }
    button.primary { background: #0284c7; border-color: #38bdf8; color: #fff; }
    button.toggle-on { background: #1e3a5f; border-color: var(--accent); color: #e0f2fe; }

    /* Mutually exclusive verdict segmented control */
    .verdict-group {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 3px 6px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #0f172a;
    }
    .verdict-label {
      font-size: 11px;
      font-weight: 600;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.03em;
      padding-left: 2px;
    }
    .segmented {
      display: inline-flex;
      border-radius: 6px;
      overflow: hidden;
      border: 1px solid var(--border);
    }
    .segmented button {
      border: none;
      border-right: 1px solid var(--border);
      border-radius: 0;
      padding: 5px 11px;
      font-size: 12.5px;
      background: var(--panel-2);
      color: var(--muted);
      transition: background 0.12s, color 0.12s;
    }
    .segmented button:last-child { border-right: none; }
    .segmented button:hover { color: var(--text); background: #243248; }
    .segmented button.btn-pass.active { background: #15803d; color: #ffffff; }
    .segmented button.btn-edit.active { background: #7e22ce; color: #ffffff; }
    .segmented button.btn-flag.active { background: #b91c1c; color: #ffffff; }
    .verdict-hint {
      font-size: 11.5px;
      color: var(--muted);
      padding: 0 4px;
    }

    .workspace {
      flex: 1;
      display: flex;
      min-height: 0;
      overflow: hidden;
    }
    aside {
      width: 285px;
      flex: 0 0 285px;
      border-right: 1px solid var(--border);
      background: var(--panel-2);
      display: flex;
      flex-direction: column;
      min-height: 0;
    }
    aside.collapsed { display: none; }
    .filters {
      padding: 10px;
      border-bottom: 1px solid var(--border);
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 6px;
    }
    .progress-wrap {
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
      font-size: 12px;
      color: var(--muted);
    }
    .progress-bar {
      height: 6px; background: #0f172a; border-radius: 999px; overflow: hidden; margin-top: 5px;
    }
    .progress-fill { height: 100%; background: var(--ok); width: 0%; transition: width 0.2s; }
    .queue-list {
      flex: 1;
      overflow-y: auto;
      padding: 6px;
    }
    .q-item {
      padding: 8px 10px;
      border: 1px solid transparent;
      border-radius: 6px;
      margin-bottom: 4px;
      cursor: pointer;
      background: rgba(30, 41, 59, 0.55);
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .q-item:hover { border-color: var(--border); }
    .q-item.selected { border-color: var(--accent); background: #1e293b; }
    .q-item-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; font-size: 12px; }
    .q-item-sub { font-size: 11px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

    main {
      flex: 1;
      display: flex;
      flex-direction: column;
      min-width: 0;
      min-height: 0;
      overflow: hidden;
    }
    .item-bar {
      padding: 8px 14px;
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }

    /* Resizable split container */
    .split {
      flex: 1;
      display: flex;
      min-height: 0;
      min-width: 0;
      overflow: hidden;
    }
    .pane {
      display: flex;
      flex-direction: column;
      min-height: 0;
      min-width: 240px;
      overflow: hidden;
    }
    .pane-left { flex: 0 0 50%; }
    .pane-right { flex: 1 1 0; }
    .split-resizer {
      flex: 0 0 7px;
      background: #1e293b;
      border-left: 1px solid var(--border);
      border-right: 1px solid var(--border);
      cursor: col-resize;
      position: relative;
      transition: background 0.15s;
      user-select: none;
      touch-action: none;
    }
    .split-resizer::after {
      content: "";
      position: absolute;
      top: 50%;
      left: 50%;
      transform: translate(-50%, -50%);
      width: 2px;
      height: 36px;
      border-radius: 2px;
      background: #64748b;
    }
    .split-resizer:hover,
    .split-resizer.dragging {
      background: #0284c7;
    }
    .split-resizer:hover::after,
    .split-resizer.dragging::after {
      background: #e0f2fe;
    }

    .pane-header {
      padding: 7px 12px;
      background: var(--panel-2);
      border-bottom: 1px solid var(--border);
      font-size: 12px;
      font-weight: 600;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    .preview-box {
      flex: 1;
      overflow-y: auto;
      padding: 16px;
      background: #ffffff;
      color: #0f172a;
      line-height: 1.65;
      font-size: 15px;
    }
    .preview-box blockquote {
      margin: 8px 0;
      padding: 8px 12px;
      border-left: 4px solid #64748b;
      background: #f8fafc;
    }
    .preview-box .anchor-chip {
      display: inline-block; font-size: 11px; font-family: monospace;
      padding: 1px 6px; border-radius: 4px; background: #e2e8f0; color: #334155;
      margin: 2px 0;
    }

    /* Distinct color semantics: Blue = Active Target, Muted Slate/Green = Context Epistemic Tags */
    .preview-box .target-highlight {
      background: rgba(37, 99, 235, 0.11);
      border-left: 4px solid #2563eb;
      border-radius: 0 5px 5px 0;
      padding: 3px 8px 3px 10px;
      margin: 2px 0;
    }
    .preview-box .linked-target-highlight {
      background: rgba(14, 165, 233, 0.09);
      border-left: 4px dashed #0284c7;
      border-radius: 0 5px 5px 0;
      padding: 4px 8px 4px 10px;
      margin: 4px 0;
    }
    .preview-box .linked-caption {
      font-size: 11px;
      font-weight: 700;
      color: #0369a1;
      text-transform: uppercase;
      letter-spacing: 0.03em;
      margin-bottom: 2px;
    }
    .preview-box .linked-tag-row {
      margin-top: 4px;
    }
    .preview-box .inline-target-match {
      background: rgba(37, 99, 235, 0.22);
      border-bottom: 2px solid #2563eb;
      border-radius: 3px;
      padding: 1px 3px;
    }
    .preview-box .epistemic-chip {
      display: inline-block;
      font-size: 12px;
      font-weight: 500;
      padding: 1px 6px;
      border-radius: 4px;
      background: #e2e8f0;
      color: #475569;
      border: 1px solid #cbd5e1;
      margin: 1px 2px;
    }
    .preview-box .epistemic-chip.chip-pass {
      background: #dcfce7;
      color: #166534;
      border-color: #86efac;
      opacity: 0.8;
    }
    .preview-box .epistemic-chip.chip-edit {
      background: #f3e8ff;
      color: #6b21a8;
      border-color: #d8b4fe;
      opacity: 0.88;
    }
    .preview-box .epistemic-chip.chip-flagged {
      background: #fee2e2;
      color: #991b1b;
      border-color: #fca5a5;
    }
    .preview-box .epistemic-chip.active-chip {
      background: #2563eb;
      color: #ffffff;
      border: 1px solid #1d4ed8;
      font-weight: 700;
      box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.28);
      opacity: 1;
    }
    .preview-box .chip-status-icon {
      margin-right: 4px;
      font-weight: 700;
    }

    .overlap-notice {
      padding: 5px 10px;
      border-radius: 5px;
      font-size: 12px;
      background: #172554;
      border: 1px solid #1d4ed8;
      color: #bfdbfe;
      display: none;
    }
    .editor-wrap {
      border-top: 1px solid var(--border);
      padding: 9px 12px;
      background: var(--panel-2);
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    textarea.md-editor {
      width: 100%;
      height: 145px;
      background: #0b1220;
      color: #e2e8f0;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 8px;
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 12.5px;
      resize: vertical;
      line-height: 1.45;
    }
    .note-row { display: flex; gap: 8px; align-items: center; }
    .note-row input { flex: 1; }

    .scan-stage {
      flex: 1;
      overflow: auto;
      background: #090d16;
      padding: 12px;
      text-align: center;
      position: relative;
    }
    .scan-canvas {
      position: relative;
      display: inline-block;
      max-width: 100%;
    }
    .scan-canvas img {
      display: block;
      max-width: 100%;
      height: auto;
      box-shadow: 0 6px 24px rgba(0,0,0,0.6);
      background: #fff;
    }
    .scan-band {
      position: absolute;
      left: 0;
      right: 0;
      pointer-events: none;
      transition: top 0.15s, height 0.15s;
    }
    .scan-band.matched {
      background: rgba(37, 99, 235, 0.06);
      border-top: 1px solid rgba(37, 99, 235, 0.16);
      border-bottom: 1px solid rgba(37, 99, 235, 0.16);
      border-left: 5px solid #2563eb;
    }
    .scan-band.approx {
      background: rgba(14, 165, 233, 0.045);
      border-top: 1px dashed rgba(14, 165, 233, 0.28);
      border-bottom: 1px dashed rgba(14, 165, 233, 0.28);
      border-left: 4px dashed #0284c7;
    }
    .tex-source-view {
      text-align: left;
      background: #0b1220;
      border: 1px solid var(--border);
      border-radius: 6px;
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 12.5px;
      line-height: 1.55;
      overflow-x: auto;
      padding: 8px 0;
    }
    .tex-line {
      display: flex;
      padding: 0 12px 0 0;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .tex-line.hit {
      background: rgba(37, 99, 235, 0.20);
      border-left: 4px solid #38bdf8;
    }
    .tex-line:not(.hit) {
      border-left: 4px solid transparent;
    }
    .tex-lno {
      flex: 0 0 54px;
      text-align: right;
      padding-right: 12px;
      color: #64748b;
      user-select: none;
    }
    .tex-line.hit .tex-lno {
      color: #93c5fd;
      font-weight: 700;
    }
    .tex-code {
      flex: 1;
      color: #e2e8f0;
    }
    .scan-band-tag {
      position: absolute;
      top: 2px;
      right: 4px;
      font-size: 10px;
      font-weight: 700;
      padding: 1px 5px;
      border-radius: 3px;
      background: rgba(15, 23, 42, 0.78);
      color: #e0f2fe;
      letter-spacing: 0.02em;
    }
    .scan-missing {
      padding: 36px 20px; color: var(--muted); font-size: 13px;
    }
    .empty-state {
      padding: 40px; text-align: center; color: var(--muted);
    }

    /* Export Modal */
    dialog {
      background: var(--panel);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 10px;
      max-width: 760px;
      width: 92vw;
      padding: 18px;
    }
    dialog::backdrop { background: rgba(0,0,0,0.7); }
    .modal-grid {
      display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 10px;
    }
    .modal-grid label { display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: var(--muted); }
    pre.audit-out {
      background: #0b1220; border: 1px solid var(--border); border-radius: 6px;
      padding: 10px; font-size: 12px; max-height: 260px; overflow: auto; white-space: pre-wrap;
    }
    .modal-actions {
      display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-top: 10px;
    }
  </style>
</head>
<body>
  <header>
    <div class="title-group">
      <button id="btn-toggle-sidebar" title="Toggle QA Queue Sidebar">&#9703; Queue</button>
      <h1>math2md QA Viewer: <span id="hdr-citekey"></span></h1>
      <span id="hdr-gates" class="pill"></span>
      <span id="hdr-budget" class="pill"></span>
    </div>
    <div class="toolbar">
      <span id="katex-status" class="pill">KaTeX: loading...</span>
      <button id="btn-export" class="primary">Export QA_AUDIT_LOG &amp; Decisions</button>
    </div>
  </header>

  <div id="hard-errors-banner" class="banner danger" style="display:none;"></div>
  <div id="budget-banner" class="banner info"></div>

  <div class="workspace">
    <aside id="queue-sidebar">
      <div class="filters">
        <select id="filter-queue">
          <option value="all">Queue: All</option>
          <option value="primary">Primary Only</option>
          <option value="overflow">Overflow Only</option>
        </select>
        <select id="filter-risk">
          <option value="all">Risk: All</option>
          <option value="CRITICAL">CRITICAL</option>
          <option value="HIGH">HIGH</option>
          <option value="MEDIUM">MEDIUM</option>
        </select>
        <select id="filter-status" style="grid-column: span 2;">
          <option value="all">Status: All</option>
          <option value="pending">Pending</option>
          <option value="pass">Passed</option>
          <option value="edit">Edited</option>
          <option value="flagged">Flagged / Unresolved</option>
        </select>
      </div>
      <div class="progress-wrap">
        <div id="progress-text">0 / 0 reviewed</div>
        <div class="progress-bar"><div id="progress-fill" class="progress-fill"></div></div>
      </div>
      <div id="queue-list" class="queue-list"></div>
    </aside>

    <main>
      <div class="item-bar">
        <div id="item-meta" style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;font-size:13px;"></div>
        <div class="toolbar">
          <button id="btn-prev" title="Previous (k)">&larr; Prev</button>
          <button id="btn-next" title="Next (j)">Next &rarr;</button>
          <div class="verdict-group" role="radiogroup" aria-label="Review verdict (mutually exclusive)">
            <span class="verdict-label">Verdict (pick 1):</span>
            <div class="segmented">
              <button id="btn-pass" class="btn-pass" role="radio" aria-checked="false" title="Verify as-is without editing (p)">&#10003; Pass as-is</button>
              <button id="btn-edit" class="btn-edit" role="radio" aria-checked="false" title="Keep live Markdown edits for this item (e)">&#9998; Apply Edit</button>
              <button id="btn-flag" class="btn-flag" role="radio" aria-checked="false" title="Flag as unresolved for follow-up (f)">&#9873; Flag</button>
            </div>
            <span id="verdict-hint" class="verdict-hint">Pending</span>
          </div>
          <button id="btn-reset" title="Reset item verdict to pending">Reset</button>
        </div>
      </div>

      <div id="item-reason" style="padding:6px 16px;font-size:12.5px;background:#162033;border-bottom:1px solid var(--border);color:#cbd5e1;"></div>

      <div id="split-container" class="split">
        <section id="pane-left" class="pane pane-left">
          <div class="pane-header">
            <span>Rendered KaTeX Preview (live &middot; blue = active item)</span>
            <span id="line-range-label"></span>
          </div>
          <div id="preview-box" class="preview-box"></div>
          <div class="editor-wrap">
            <div id="overlap-notice" class="overlap-notice"></div>
            <div style="display:flex;justify-content:space-between;align-items:center;font-size:12px;color:var(--muted);">
              <span>Live Markdown / LaTeX Buffer (overlapping edits merge automatically)</span>
              <button id="btn-revert-text" style="padding:2px 8px;font-size:11px;">Revert Snippet</button>
            </div>
            <textarea id="md-editor" class="md-editor" spellcheck="false" autocomplete="off"></textarea>
            <div class="note-row">
              <input id="item-note" type="text" autocomplete="off" placeholder="Reviewer note for this item (optional)...">
            </div>
          </div>
        </section>

        <div id="split-resizer" class="split-resizer" role="separator" aria-orientation="vertical" title="Drag to resize PNG viewer width (double-click to reset 50/50)"></div>

        <section id="pane-right" class="pane pane-right">
          <div class="pane-header">
            <div style="display:flex;align-items:center;gap:6px;">
              <span id="scan-label">Page Scan</span>
              <span id="scan-confidence-pill" class="pill" style="display:none;font-size:11px;padding:1px 6px;"></span>
            </div>
            <div class="toolbar" style="gap:4px;">
              <button id="btn-copy-tex" style="display:none;padding:2px 8px;font-size:11px;" title="Copy matched source .tex lines">Copy TeX</button>
              <button id="btn-scan-center" style="padding:2px 7px;font-size:11px;" title="Scroll scan to matched formula region">Center</button>
              <button id="btn-scan-band" style="padding:2px 7px;font-size:11px;" title="Toggle highlight guide band on PNG">Band: On</button>
              <button id="btn-page-prev" style="padding:2px 7px;font-size:11px;">p-1</button>
              <button id="btn-page-home" style="padding:2px 7px;font-size:11px;">Item p.</button>
              <button id="btn-page-next" style="padding:2px 7px;font-size:11px;">p+1</button>
              <select id="scan-zoom" style="padding:2px 6px;font-size:11px;">
                <option value="fit">Fit</option>
                <option value="100">100%</option>
                <option value="140">140%</option>
                <option value="180">180%</option>
                <option value="220">220%</option>
              </select>
            </div>
          </div>
          <div id="scan-stage" class="scan-stage"></div>
        </section>
      </div>
    </main>
  </div>

  <dialog id="export-dialog">
    <h2 style="margin:0 0 10px 0;font-size:16px;">Export QA Sign-Off</h2>
    <div class="modal-grid">
      <label>
        Reviewer Name
        <input id="exp-reviewer" type="text" placeholder="e.g. Jane Doe">
      </label>
      <label>
        QA Status
        <select id="exp-status">
          <option value="auto-checked">auto-checked</option>
          <option value="statements-verified" selected>statements-verified</option>
          <option value="full-verified">full-verified</option>
          <option value="raw">raw</option>
        </select>
      </label>
      <label style="grid-column: span 2;">
        Overall Sign-Off Notes
        <input id="exp-notes" type="text" placeholder="Optional notes recorded in QA_AUDIT_LOG...">
      </label>
    </div>
    <div style="font-size:12px;color:var(--muted);margin-bottom:4px;">Generated <code>&lt;!-- QA_AUDIT_LOG ... --&gt;</code> block:</div>
    <pre id="audit-preview" class="audit-out"></pre>
    <div style="font-size:12px;color:var(--muted);margin-top:8px;">
      CLI Apply command: <code id="cli-apply-cmd"></code>
    </div>
    <div class="modal-actions">
      <div class="toolbar">
        <button id="btn-copy-log" class="primary">Copy QA_AUDIT_LOG</button>
        <button id="btn-dl-log">Download qa_audit_log.txt</button>
        <button id="btn-dl-json">Download qa_decisions.json</button>
      </div>
      <button id="btn-close-modal">Close</button>
    </div>
  </dialog>

  <script id="qa-payload" type="application/json">__PAYLOAD_JSON__</script>
  <script>
    const DATA = JSON.parse(document.getElementById("qa-payload").textContent);
    const STORAGE_KEY =
      "math2md_qa_v3_" +
      DATA.citekey +
      "_" +
      (DATA.source_markdown_sha256 || "").slice(0, 12) +
      "_" +
      (DATA.queue_signature || "legacy").slice(0, 12);
    const UI_PREFS_KEY = "math2md_qa_ui_prefs_v2";

    const state = {
      decisions: {},
      liveLines: (DATA.source_lines || []).slice(),
      lineOwners: (DATA.source_lines || []).map(() => []),
      itemWindows: {},
      selectedId: null,
      viewedPage: null,
      reviewer: "",
      qa_status: "statements-verified",
      overall_notes: "",
      splitRatio: 50,
      sidebarCollapsed: false,
      showPinpointBand: true
    };

    function initWindowsFromData() {
      const wins = {};
      DATA.items.forEach(it => {
        wins[it.item_id] = {
          start: it.context_start_line,
          end: it.context_end_line,
          targetStart: it.line,
          targetEnd: it.end_line || it.line,
          linkedStart: it.linked_display_start_line || null,
          linkedEnd: it.linked_display_end_line || null,
          baseTargetStart: it.line,
          baseCategory: it.category
        };
      });
      return wins;
    }

    function loadSaved() {
      state.itemWindows = initWindowsFromData();
      try {
        const uiRaw = localStorage.getItem(UI_PREFS_KEY);
        if (uiRaw) {
          const ui = JSON.parse(uiRaw);
          if (typeof ui.splitRatio === "number" && ui.splitRatio >= 22 && ui.splitRatio <= 78) {
            state.splitRatio = ui.splitRatio;
          }
          if (typeof ui.sidebarCollapsed === "boolean") {
            state.sidebarCollapsed = ui.sidebarCollapsed;
          }
          if (typeof ui.showPinpointBand === "boolean") {
            state.showPinpointBand = ui.showPinpointBand;
          }
        }
      } catch (_) {}

      try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (!raw) return;
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === "object") {
          state.decisions = parsed.decisions || {};
          if (typeof parsed.selectedId === "string" && DATA.items.some(x => x.item_id === parsed.selectedId)) {
            state.selectedId = parsed.selectedId;
          }
          state.reviewer = parsed.reviewer || "";
          state.qa_status = parsed.qa_status || "statements-verified";
          state.overall_notes = parsed.overall_notes || "";
          if (Array.isArray(parsed.liveLines) && parsed.liveLines.length > 0) {
            state.liveLines = parsed.liveLines;
            if (Array.isArray(parsed.lineOwners) && parsed.lineOwners.length === parsed.liveLines.length) {
              state.lineOwners = parsed.lineOwners;
            } else {
              state.lineOwners = parsed.liveLines.map(() => []);
            }
          }
          if (parsed.itemWindows && typeof parsed.itemWindows === "object") {
            DATA.items.forEach(it => {
              const savedWin = parsed.itemWindows[it.item_id];
              const metaMatches =
                savedWin &&
                savedWin.baseTargetStart === it.line &&
                savedWin.baseCategory === it.category;
              if (
                metaMatches &&
                savedWin.start >= 1 &&
                savedWin.end >= savedWin.start &&
                savedWin.end <= state.liveLines.length
              ) {
                state.itemWindows[it.item_id] = savedWin;
              }
            });
          }
        }
      } catch (_) {}
    }

    function persistUiPrefs() {
      try {
        localStorage.setItem(UI_PREFS_KEY, JSON.stringify({
          splitRatio: state.splitRatio,
          sidebarCollapsed: state.sidebarCollapsed,
          showPinpointBand: state.showPinpointBand
        }));
      } catch (_) {}
    }

    function persist() {
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify({
          decisions: state.decisions,
          selectedId: state.selectedId,
          liveLines: state.liveLines,
          lineOwners: state.lineOwners,
          itemWindows: state.itemWindows,
          reviewer: state.reviewer,
          qa_status: state.qa_status,
          overall_notes: state.overall_notes
        }));
      } catch (_) {}
    }

    function getDecision(item) {
      if (!state.decisions[item.item_id]) {
        state.decisions[item.item_id] = {
          status: "pending",
          note: ""
        };
      }
      return state.decisions[item.item_id];
    }

    function getWindow(item) {
      if (!state.itemWindows[item.item_id]) {
        state.itemWindows[item.item_id] = {
          start: item.context_start_line,
          end: item.context_end_line,
          targetStart: item.line,
          targetEnd: item.end_line || item.line,
          linkedStart: item.linked_display_start_line || null,
          linkedEnd: item.linked_display_end_line || null,
          baseTargetStart: item.line,
          baseCategory: item.category
        };
      }
      return state.itemWindows[item.item_id];
    }

    function getLiveSnippet(item) {
      const win = getWindow(item);
      return state.liveLines.slice(win.start - 1, win.end).join("\n");
    }

    function getOtherWindowEditors(item) {
      const win = getWindow(item);
      const others = new Set();
      for (let i = win.start - 1; i < win.end && i < state.lineOwners.length; i++) {
        (state.lineOwners[i] || []).forEach(owner => {
          if (owner !== item.item_id) others.add(owner);
        });
      }
      return Array.from(others);
    }

    function hasOwnLiveEdits(item) {
      const win = getWindow(item);
      for (let i = win.start - 1; i < win.end && i < state.lineOwners.length; i++) {
        if ((state.lineOwners[i] || []).includes(item.item_id)) return true;
      }
      return false;
    }

    function shiftLineIndex(lineNo, wStart, wEnd, newLen, delta) {
      if (lineNo == null) return null;
      if (lineNo > wEnd) return lineNo + delta;
      if (lineNo < wStart) return lineNo;
      return Math.max(wStart, Math.min(wStart + newLen - 1, lineNo));
    }

    function applySnippetToLiveBuffer(item, newText, ownerId) {
      const win = getWindow(item);
      const wStart = win.start;
      const wEnd = win.end;
      const oldLen = wEnd - wStart + 1;
      const oldSlice = state.liveLines.slice(wStart - 1, wEnd);
      const oldOwners = state.lineOwners.slice(wStart - 1, wEnd);
      const newSlice = newText.replace(/\r\n/g, "\n").split("\n");
      const newLen = newSlice.length;
      const delta = newLen - oldLen;

      // Determine changed prefix/suffix inside the edited window so untouched lines keep exact provenance
      let pref = 0;
      while (pref < oldLen && pref < newLen && oldSlice[pref] === newSlice[pref]) pref++;
      let suff = 0;
      while (
        suff < (oldLen - pref) &&
        suff < (newLen - pref) &&
        oldSlice[oldLen - 1 - suff] === newSlice[newLen - 1 - suff]
      ) {
        suff++;
      }

      const newOwners = newSlice.map((_, idx) => {
        if (idx < pref) return (oldOwners[idx] || []).slice();
        if (idx >= newLen - suff) {
          const oldIdx = oldLen - (newLen - idx);
          return (oldOwners[oldIdx] || []).slice();
        }
        if (!ownerId) return [];
        // Preserve any prior overlapping owner in the changed middle region and add ownerId
        const merged = new Set();
        const midStart = pref;
        const midEnd = oldLen - suff;
        for (let k = midStart; k < midEnd; k++) {
          (oldOwners[k] || []).forEach(o => merged.add(o));
        }
        merged.add(ownerId);
        return Array.from(merged);
      });

      state.liveLines.splice(wStart - 1, oldLen, ...newSlice);
      state.lineOwners.splice(wStart - 1, oldLen, ...newOwners);

      // Update tracked windows and target lines for all items
      const newWEnd = wStart + newLen - 1;
      const changeStartLine = wStart + pref;
      const changeOldEndLine = wEnd - suff;

      DATA.items.forEach(other => {
        const ow = getWindow(other);
        if (other.item_id === item.item_id) {
          ow.end = newWEnd;
          // Shift target inside current item if edit happened strictly above target
          if (changeOldEndLine < ow.targetStart) {
            ow.targetStart += delta;
            ow.targetEnd += delta;
          } else {
            ow.targetStart = Math.max(ow.start, Math.min(ow.end, ow.targetStart));
            ow.targetEnd = Math.max(ow.targetStart, Math.min(ow.end, ow.targetEnd));
          }
          if (ow.linkedStart != null) {
            if (changeOldEndLine < ow.linkedStart) {
              ow.linkedStart += delta;
              ow.linkedEnd += delta;
            } else {
              ow.linkedStart = Math.max(ow.start, Math.min(ow.end, ow.linkedStart));
              ow.linkedEnd = Math.max(ow.linkedStart, Math.min(ow.end, ow.linkedEnd));
            }
          }
          return;
        }

        if (ow.start > wEnd) {
          ow.start += delta;
          ow.end += delta;
          ow.targetStart += delta;
          ow.targetEnd += delta;
          if (ow.linkedStart != null) { ow.linkedStart += delta; ow.linkedEnd += delta; }
        } else if (ow.end < wStart) {
          // Strictly above; unchanged
        } else {
          // Overlapping window: keep endpoints valid and reflect delta on trailing side
          if (ow.start > wStart) {
            ow.start = Math.max(wStart, Math.min(newWEnd, ow.start));
          }
          if (ow.end >= wEnd) {
            ow.end = Math.max(ow.start, ow.end + delta);
          } else {
            ow.end = Math.max(ow.start, Math.min(newWEnd, ow.end));
          }
          ow.targetStart = shiftLineIndex(ow.targetStart, changeStartLine, changeOldEndLine, newLen - pref - suff, delta);
          ow.targetEnd = shiftLineIndex(ow.targetEnd, changeStartLine, changeOldEndLine, newLen - pref - suff, delta);
          if (ow.targetEnd < ow.targetStart) ow.targetEnd = ow.targetStart;
          if (ow.linkedStart != null) {
            ow.linkedStart = shiftLineIndex(ow.linkedStart, changeStartLine, changeOldEndLine, newLen - pref - suff, delta);
            ow.linkedEnd = shiftLineIndex(ow.linkedEnd, changeStartLine, changeOldEndLine, newLen - pref - suff, delta);
            if (ow.linkedEnd < ow.linkedStart) ow.linkedEnd = ow.linkedStart;
          }
        }
        // Clamp against liveLines bounds
        const maxL = Math.max(1, state.liveLines.length);
        ow.start = Math.max(1, Math.min(maxL, ow.start));
        ow.end = Math.max(ow.start, Math.min(maxL, ow.end));
      });
    }

    function escapeHtml(str) {
      return str
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function countUnescapedDD(str) {
      let count = 0;
      for (let i = 0; i < str.length - 1; i++) {
        if (str[i] === "$" && str[i + 1] === "$") {
          let bs = 0;
          for (let j = i - 1; j >= 0 && str[j] === "\\"; j--) bs++;
          if (bs % 2 === 0) { count++; i++; }
        }
      }
      return count;
    }

    function findItemForEpistemicTag(rawTag, page) {
      // Match sibling/context epistemic tag to its QA item so we can show live status badge
      let match = DATA.items.find(it => it.match_text === rawTag && (page == null || it.page === page));
      if (!match) {
        match = DATA.items.find(it => it.match_text === rawTag);
      }
      return match || null;
    }

    function countPrefixDD(startLine) {
      let total = 0;
      const limit = Math.max(0, Math.min((startLine || 1) - 1, (state.liveLines || []).length));
      for (let i = 0; i < limit; i++) {
        const stripped = String(state.liveLines[i] || "").replace(/^\s*>\s?/, "");
        total += countUnescapedDD(stripped);
      }
      return total;
    }

    function formatMarkdownInlineSafe(safeHtml) {
      // Protect HTML tags, $$...$$, $...$, and escaped \* with Private Use Area placeholders
      // so bold (**...**) and italic (*...*) never corrupt math stars like $a^* + b^*$.
      const tokens = [];
      const stash = (raw) => {
        const idx = tokens.length;
        tokens.push(raw);
        return "\uE000T" + idx + "\uE001";
      };

      let work = safeHtml;
      // 1. Protect injected HTML tags (<span ...>...</span> or standalone tags)
      work = work.replace(/<[^>]+>/g, (m) => stash(m));
      // 2. Protect inline display math $$...$$
      work = work.replace(/(^|[^\\])(\$\$[\s\S]*?\$\$)/g, (_m, p1, p2) => p1 + stash(p2));
      // 3. Protect inline math $...$ (respecting escaped \$)
      work = work.replace(/\$(?:\\.|[^$\\\n])+\$/g, (m) => stash(m));
      // 4. Protect escaped asterisks \* outside math
      work = work.replace(/\\\*/g, () => stash("*"));

      // 5. Bold (**...**) then italic (*...*)
      work = work.replace(/\*\*([^\s*](?:[^*\n]*?[^\s*])?)\*\*/g, "<strong>$1</strong>");
      work = work.replace(/(^|[^*])\*([^\s*](?:[^*\n]*?[^\s*])?)\*(?!\*)/g, "$1<em>$2</em>");

      // 6. Restore stashed spans in reverse order
      for (let i = tokens.length - 1; i >= 0; i--) {
        work = work.split("\uE000T" + i + "\uE001").join(tokens[i]);
      }
      return work;
    }

    function renderMarkdownPreview(mdText, win, activeItem) {
      const startLine = win.start;
      const targetStart = win.targetStart;
      const targetEnd = win.targetEnd;
      const linkedStart = win.linkedStart;
      const linkedEnd = win.linkedEnd;
      const activeMatch = activeItem && activeItem.match_text ? activeItem.match_text : null;
      const activeIsEpistemic = activeItem && String(activeItem.category || "").startsWith("flag_");
      const escapedActiveMatch = activeMatch ? escapeHtml(activeMatch) : null;

      const lines = mdText.split("\n");
      const htmlParts = [];
      let inQuote = false;
      let inDisplay = false;
      let orphanLeadingDisplay = (countPrefixDD(startLine) % 2 === 1);
      let displayLines = [];
      let displayHasTarget = false;
      let displayHasLinked = false;
      let inLinkedGroup = false;

      const targetLineRaw = (targetStart >= startLine && targetStart < startLine + lines.length)
        ? lines[targetStart - startLine]
        : "";
      const linkedEndRaw = (linkedEnd != null && linkedEnd >= startLine && linkedEnd < startLine + lines.length)
        ? lines[linkedEnd - startLine]
        : "";
      const canGroupLinkedDisplay =
        activeIsEpistemic &&
        linkedStart != null &&
        linkedEnd != null &&
        targetStart > linkedEnd &&
        (/^\s*>\s?/.test(targetLineRaw) === /^\s*>\s?/.test(linkedEndRaw));

      function closeLinkedGroup() {
        if (inLinkedGroup) {
          htmlParts.push("</div>");
          inLinkedGroup = false;
        }
      }

      function flushDisplay() {
        if (!inDisplay && displayLines.length === 0) return;
        let cls = "display-math-block";
        // Keep the entire $$ ... $$ inside a single DOM element so renderMathInElement typesets it
        if (displayHasTarget) {
          cls += " target-highlight";
          htmlParts.push('<div class="' + cls + '">' + displayLines.join("\n") + "</div>");
        } else if (displayHasLinked && canGroupLinkedDisplay) {
          htmlParts.push('<div class="target-highlight linked-formula-group"><div class="display-math-block">' + displayLines.join("\n") + "</div>");
          inLinkedGroup = true;
        } else if (displayHasLinked) {
          htmlParts.push('<div class="display-math-block target-highlight">' + displayLines.join("\n") + "</div>");
        } else {
          htmlParts.push('<div class="' + cls + '">' + displayLines.join("\n") + "</div>");
        }
        displayLines = [];
        displayHasTarget = false;
        displayHasLinked = false;
        inDisplay = false;
      }

      function flushQuote() {
        if (inQuote) {
          flushDisplay();
          closeLinkedGroup();
          htmlParts.push("</blockquote>");
          inQuote = false;
        }
      }

      const statusIcons = { pending: "○", pass: "✓", edit: "✎", flagged: "⚑" };

      function formatProseHtml(rawText, allowTargetHighlight) {
        let safe = escapeHtml(rawText);

        // Highlight HTML page & split-display anchors
        safe = safe.replace(
          /&lt;!--\s*(p\.\s*\d+|split-display:[^-]+?)\s*--&gt;/g,
          '<span class="anchor-chip">&lt;!-- $1 --&gt;</span>'
        );

        // Highlight specific inline math target on the active line before KaTeX runs
        if (allowTargetHighlight && escapedActiveMatch && !activeIsEpistemic && !escapedActiveMatch.startsWith("[")) {
          const inlineNeedle = "$" + escapedActiveMatch + "$";
          const pos = safe.indexOf(inlineNeedle);
          if (pos !== -1) {
            safe =
              safe.slice(0, pos) +
              '<span class="inline-target-match">' + inlineNeedle + "</span>" +
              safe.slice(pos + inlineNeedle.length);
          }
        }

        // Highlight epistemic tags with clear active vs context-status styling
        safe = safe.replace(
          /\[(ILLEGIBLE|UNCERTAIN|SIC)(?::[^\]]*)?\]/g,
          (matchedEscaped) => {
            const isActiveChip =
              allowTargetHighlight &&
              activeIsEpistemic &&
              (!escapedActiveMatch || matchedEscaped === escapedActiveMatch);
            if (isActiveChip) {
              return '<span class="epistemic-chip active-chip"><span class="chip-status-icon">&#9654;</span>' + matchedEscaped + "</span>";
            }
            const tmpEl = document.createElement("textarea");
            tmpEl.innerHTML = matchedEscaped;
            const rawTag = tmpEl.value;
            const sibling = findItemForEpistemicTag(rawTag, activeItem ? activeItem.page : null);
            let cls = "epistemic-chip";
            let iconHtml = "";
            if (sibling) {
              const st = getDecision(sibling).status;
              cls += " chip-" + st;
              iconHtml = '<span class="chip-status-icon" title="' + escapeHtml(sibling.item_id + ": " + st) + '">' + (statusIcons[st] || "○") + "</span>";
            }
            return '<span class="' + cls + '">' + iconHtml + matchedEscaped + "</span>";
          }
        );

        // Safe bold & italic outside math (protects $...$, $$...$$, HTML tags, and \*)
        return formatMarkdownInlineSafe(safe);
      }

      lines.forEach((line, idx) => {
        const lineNum = startLine + idx;
        const isTarget = (lineNum >= targetStart && lineNum <= targetEnd);
        const isLinked = (linkedStart != null && lineNum >= linkedStart && lineNum <= linkedEnd);
        const quoteMatch = line.match(/^\s*>\s?(.*)$/);
        let content = line;

        if (quoteMatch) {
          if (!inQuote) {
            flushDisplay();
            closeLinkedGroup();
            htmlParts.push("<blockquote>");
            inQuote = true;
          }
          content = quoteMatch[1];
        } else {
          flushQuote();
        }

        const ddCount = countUnescapedDD(content);
        if (orphanLeadingDisplay) {
          // Guard: snippet started mid-$$ (e.g. after an overlapping edit); avoid flipping KaTeX parity
          const mutedText = escapeHtml(content).replace(/\$/g, "&#36;");
          htmlParts.push('<div style="color:var(--muted);font-family:monospace;font-size:12px;">' + (mutedText || "&nbsp;") + "</div>");
          if (ddCount % 2 === 1) {
            orphanLeadingDisplay = false;
          }
          return;
        }
        if (inDisplay) {
          displayLines.push(escapeHtml(content));
          if (isTarget) displayHasTarget = true;
          if (isLinked) displayHasLinked = true;
          if (ddCount % 2 === 1) {
            flushDisplay();
          }
          return;
        }
        if (ddCount % 2 === 1) {
          closeLinkedGroup();
          inDisplay = true;
          displayLines = [escapeHtml(content)];
          displayHasTarget = isTarget;
          displayHasLinked = isLinked;
          return;
        }

        // Single-line display math ($$...$$ on one line)
        if (ddCount >= 2 && content.trim().startsWith("$$")) {
          closeLinkedGroup();
          if (isLinked && !isTarget && canGroupLinkedDisplay) {
            htmlParts.push('<div class="target-highlight linked-formula-group"><div class="display-math-block">' + escapeHtml(content) + "</div>");
            inLinkedGroup = true;
          } else if (isLinked && !isTarget) {
            htmlParts.push('<div class="display-math-block target-highlight">' + escapeHtml(content) + "</div>");
          } else {
            const cls = isTarget ? "display-math-block target-highlight" : "display-math-block";
            htmlParts.push('<div class="' + cls + '">' + escapeHtml(content) + "</div>");
          }
          return;
        }

        // Skip empty separator line between linked $$ block and its [SIC]/[UNCERTAIN] marker
        if (inLinkedGroup && lineNum < targetStart && content.trim() === "") {
          return;
        }
        if (inLinkedGroup && lineNum > targetEnd) {
          closeLinkedGroup();
        }

        // For epistemic markers linked to a preceding $$ block, keep only the marker inside
        // the light-blue highlight box and emit any trailing prose (e.g. "and") unhighlighted below.
        if (isTarget && activeIsEpistemic && (inLinkedGroup || linkedStart != null)) {
          const trimmedLead = content.replace(/^\s+/, "");
          const tagPrefixMatch = trimmedLead.match(/^((?:\[(?:ILLEGIBLE|UNCERTAIN|SIC)(?::[^\]]*)?\]\s*)+)(.*)$/);
          if (tagPrefixMatch) {
            const allLeadTags = tagPrefixMatch[1];
            const afterTags = tagPrefixMatch[2] || "";
            let leadTagRaw = allLeadTags.trim();
            let trailingProseRaw = afterTags.trim();
            if (activeMatch && allLeadTags.indexOf(activeMatch) !== -1) {
              const idxEnd = allLeadTags.indexOf(activeMatch) + activeMatch.length;
              leadTagRaw = allLeadTags.slice(0, idxEnd).trim();
              trailingProseRaw = (allLeadTags.slice(idxEnd) + afterTags).trim();
            }
            const leadHtml = formatProseHtml(leadTagRaw, true);
            if (inLinkedGroup) {
              htmlParts.push('<div class="linked-tag-row">' + leadHtml + "</div>");
              closeLinkedGroup();
            } else {
              htmlParts.push('<div class="target-highlight">' + leadHtml + "</div>");
            }
            if (trailingProseRaw) {
              htmlParts.push("<div>" + formatProseHtml(trailingProseRaw, false) + "</div>");
            }
            return;
          }
        }

        const safe = formatProseHtml(content, isTarget);
        if (inLinkedGroup) {
          htmlParts.push('<div class="linked-tag-row">' + (safe || "&nbsp;") + "</div>");
          if (lineNum >= targetEnd) {
            closeLinkedGroup();
          }
          return;
        }
        const cls = isTarget ? ' class="target-highlight"' : "";
        htmlParts.push("<div" + cls + ">" + (safe || "&nbsp;") + "</div>");
      });
      flushDisplay();
      closeLinkedGroup();
      flushQuote();
      return htmlParts.join("\n");
    }

    function typesetPreview(el) {
      const statusEl = document.getElementById("katex-status");
      if (typeof window.renderMathInElement === "function") {
        statusEl.textContent = "KaTeX: active";
        statusEl.className = "pill ok";
        try {
          window.renderMathInElement(el, {
            delimiters: [
              { left: "$$", right: "$$", display: true },
              { left: "$", right: "$", display: false }
            ],
            throwOnError: false,
            strict: false
          });
        } catch (err) {
          console.warn("KaTeX render warning:", err);
        }
      } else {
        statusEl.textContent = "KaTeX: offline (raw LaTeX)";
        statusEl.className = "pill warn";
      }
    }

    function scrollPreviewToTarget(previewEl) {
      const target = previewEl.querySelector(".target-highlight") || previewEl.querySelector(".linked-target-highlight");
      if (target && typeof target.scrollIntoView === "function") {
        target.scrollIntoView({ block: "center", behavior: "auto" });
      }
    }

    function renderHeaderAndBanners() {
      document.getElementById("hdr-citekey").textContent = DATA.citekey;
      const gatesEl = document.getElementById("hdr-gates");
      if (DATA.passed_hard_gates) {
        gatesEl.textContent = "Stage 4 Hard Gates: PASS";
        gatesEl.className = "pill ok";
      } else {
        gatesEl.textContent = "Stage 4 Hard Gates: FAIL (" + (DATA.hard_errors || []).length + ")";
        gatesEl.className = "pill danger";
        const errBanner = document.getElementById("hard-errors-banner");
        errBanner.style.display = "flex";
        errBanner.innerHTML =
          "<strong>Hard CI Gate Failures (fix before final sign-off):</strong> " +
          escapeHtml((DATA.hard_errors || []).join(" | "));
      }

      const b = DATA.qa_budget_report || {};
      const budgetEl = document.getElementById("hdr-budget");
      budgetEl.textContent =
        "Budget: " + (b.scheduled_minutes || 0) + " / " + (b.budget_minutes || 30) + " min";
      budgetEl.className = b.overflow_count > 0 ? "pill warn" : "pill ok";

      const banner = document.getElementById("budget-banner");
      const sb = b.scheduled_by_risk || {};
      const ob = b.overflow_by_risk || {};
      const summary =
        "<strong>Primary Queue:</strong> " + (b.scheduled_count || 0) + " items (" +
        (b.scheduled_minutes || 0) + "m / " + (b.budget_minutes || 30) + "m budget — " +
        "CRIT:" + (sb.CRITICAL || 0) + " HIGH:" + (sb.HIGH || 0) + " MED:" + (sb.MEDIUM || 0) + ")";

      if ((b.overflow_count || 0) > 0) {
        banner.className = b.has_mid_to_high_overflow ? "banner danger" : "banner warn";
        const ovSummary =
          " | <strong>Overflow Alert:</strong> " + b.overflow_count + " items (" +
          (b.overflow_minutes || 0) + "m — CRIT:" + (ob.CRITICAL || 0) +
          " HIGH:" + (ob.HIGH || 0) + " MED:" + (ob.MEDIUM || 0) + "). " +
          escapeHtml(b.advisory_message || "");
        const modeHint = DATA.include_overflow
          ? ' <span class="pill ok">Overflow Loaded</span>'
          : ' <span>Run with <code>--include-overflow</code> to review overflow items here.</span>';
        banner.innerHTML = "<div>" + summary + ovSummary + "</div><div>" + modeHint + "</div>";
      } else {
        banner.className = "banner info";
        banner.innerHTML = "<div>" + summary + " | <strong>Overflow:</strong> 0 items. All flagged risks fit inside the QA budget.</div>";
      }
    }

    function filteredItems() {
      const fq = document.getElementById("filter-queue").value;
      const fr = document.getElementById("filter-risk").value;
      const fs = document.getElementById("filter-status").value;
      return DATA.items.filter(item => {
        const dec = getDecision(item);
        if (fq === "primary" && !item.in_primary_budget) return false;
        if (fq === "overflow" && item.in_primary_budget) return false;
        if (fr !== "all" && item.risk !== fr) return false;
        if (fs !== "all" && dec.status !== fs) return false;
        return true;
      });
    }

    function countStatuses() {
      const counts = { pass: 0, edit: 0, flagged: 0, pending: 0 };
      let remainingMin = 0;
      DATA.items.forEach(item => {
        const s = getDecision(item).status;
        counts[s] = (counts[s] || 0) + 1;
        if (s === "pending") remainingMin += Number(item.est_minutes || 0);
      });
      return { counts, remainingMin: Math.round(remainingMin * 10) / 10 };
    }

    function renderQueueList() {
      const list = document.getElementById("queue-list");
      const items = filteredItems();
      const { counts, remainingMin } = countStatuses();
      const reviewed = DATA.items.length - counts.pending;
      const pct = DATA.items.length ? Math.round((reviewed / DATA.items.length) * 100) : 100;
      document.getElementById("progress-text").textContent =
        reviewed + " / " + DATA.items.length + " reviewed (" + pct + "%) — est. " + remainingMin + "m left";
      document.getElementById("progress-fill").style.width = pct + "%";

      if (items.length === 0) {
        list.innerHTML = '<div class="empty-state">No items match current filter.</div>';
        return;
      }

      const iconMap = { pending: "○", pass: "✓", edit: "✎", flagged: "⚑" };
      list.innerHTML = "";
      items.forEach(item => {
        const dec = getDecision(item);
        const div = document.createElement("div");
        div.className = "q-item" + (item.item_id === state.selectedId ? " selected" : "");
        const riskCls = item.risk.toLowerCase();
        const qTag = item.in_primary_budget ? "" : " [OVF]";
        const mergedTag = (item.merged_categories && item.merged_categories.length > 1)
          ? " (+" + (item.merged_categories.length - 1) + ")"
          : "";
        div.innerHTML =
          '<div class="q-item-top">' +
            '<span><strong>' + iconMap[dec.status] + " " + escapeHtml(item.item_id) + '</strong>' + qTag + '</span>' +
            '<span class="pill ' + riskCls + '">' + escapeHtml(item.risk) + '</span>' +
          '</div>' +
          '<div class="q-item-sub">' + (DATA.source_origin === "tex_source" ? ("L" + item.line) : ("p." + (item.page ?? "?") + " · L" + item.line)) + " · " + escapeHtml(item.category) + mergedTag + "</div>";
        div.onclick = () => selectItem(item.item_id);
        list.appendChild(div);
      });
    }

    function scrollScanToRegion(imgEl, region) {
      if (!imgEl || !region) return;
      const stage = document.getElementById("scan-stage");
      const h = imgEl.clientHeight;
      if (!h) return;
      const targetY = imgEl.offsetTop + h * Number(region.y_center ?? 0.5);
      stage.scrollTop = Math.max(0, targetY - stage.clientHeight * 0.38);
    }

    function renderTexSourcePane(activeItem) {
      const stage = document.getElementById("scan-stage");
      const label = document.getElementById("scan-label");
      const confPill = document.getElementById("scan-confidence-pill");
      const region = activeItem ? activeItem.tex_source_region : null;

      if (!region || !region.lines || region.lines.length === 0) {
        label.textContent = "Source TeX";
        confPill.style.display = "none";
        stage.innerHTML =
          '<div class="scan-missing">Original <code>.tex</code> source snippet unavailable for this item.<br>' +
          'Check <code>manifest.json</code> (<code>tex_path</code>) or compare against <code>stage1_raw.md</code>.</div>';
        return;
      }

      label.textContent =
        "Source TeX — " + region.filename + " (lines " + region.match_start + "–" + region.match_end + ")";
      confPill.style.display = "inline-flex";
      if (region.confidence === "matched") {
        confPill.textContent = "Match: Exact";
        confPill.className = "pill info";
      } else {
        confPill.textContent = "Match: ~Approx";
        confPill.className = "pill warn";
      }

      const wrap = document.createElement("div");
      wrap.className = "tex-source-view";
      let firstHitEl = null;

      region.lines.forEach((rawLine, idx) => {
        const lno = region.start_line + idx;
        const isHit = lno >= region.match_start && lno <= region.match_end;
        const row = document.createElement("div");
        row.className = "tex-line" + (isHit ? " hit" : "");
        const numSpan = document.createElement("span");
        numSpan.className = "tex-lno";
        numSpan.textContent = String(lno);
        const codeSpan = document.createElement("span");
        codeSpan.className = "tex-code";
        codeSpan.textContent = rawLine.length ? rawLine : " ";
        row.appendChild(numSpan);
        row.appendChild(codeSpan);
        wrap.appendChild(row);
        if (isHit && !firstHitEl) firstHitEl = row;
      });

      stage.innerHTML = "";
      stage.appendChild(wrap);
      if (firstHitEl) {
        requestAnimationFrame(() => {
          firstHitEl.scrollIntoView({ behavior: "auto", block: "center" });
        });
      }
    }

    function renderScanImage(pageNum, activeItem, autoCenter = true) {
      if (DATA.source_origin === "tex_source") {
        renderTexSourcePane(activeItem);
        return;
      }
      const stage = document.getElementById("scan-stage");
      const label = document.getElementById("scan-label");
      const confPill = document.getElementById("scan-confidence-pill");
      const zoom = document.getElementById("scan-zoom").value;
      label.textContent = "Page Scan — p. " + (pageNum ?? "?");

      const region =
        activeItem && activeItem.page === pageNum && activeItem.scan_region
          ? activeItem.scan_region
          : null;

      if (region) {
        confPill.style.display = "inline-flex";
        if (region.confidence === "matched") {
          confPill.textContent = "Pinpoint: Matched";
          confPill.className = "pill info";
        } else {
          confPill.textContent = "Pinpoint: ~Approx";
          confPill.className = "pill warn";
        }
      } else {
        confPill.style.display = "none";
      }

      const src = pageNum != null ? DATA.page_images[String(pageNum)] : null;
      if (!src) {
        if (DATA.source_origin === "tex_source") {
          stage.innerHTML =
            '<div class="scan-missing">No rendered page scan (TeX source mode).<br>' +
            'Compare directly against the source <code>.tex</code>, or re-run Stage 1 with ' +
            '<code>--render-pages</code> if a companion PDF is available.</div>';
        } else {
          stage.innerHTML =
            '<div class="scan-missing">No rendered PNG found for page ' + escapeHtml(String(pageNum ?? "?")) +
            ".<br>Expected <code>work/" + escapeHtml(DATA.citekey) + "/pages/page_" +
            String(pageNum ?? 0).padStart(3, "0") + ".png</code>.</div>";
        }
        return;
      }

      const canvas = document.createElement("div");
      canvas.className = "scan-canvas";
      const img = document.createElement("img");
      img.src = src;
      img.alt = "Page " + pageNum + " scan";
      if (zoom === "fit") {
        canvas.style.width = "100%";
        img.style.maxWidth = "100%";
        img.style.width = "100%";
      } else {
        canvas.style.width = zoom + "%";
        canvas.style.maxWidth = "none";
        img.style.maxWidth = "none";
        img.style.width = "100%";
      }
      canvas.appendChild(img);

      if (region && state.showPinpointBand) {
        const band = document.createElement("div");
        const isMatched = region.confidence === "matched";
        band.className = "scan-band " + (isMatched ? "matched" : "approx");
        const topPct = Math.max(0, Math.min(97, Number(region.y0) * 100));
        const hPct = Math.max(3, Math.min(100 - topPct, (Number(region.y1) - Number(region.y0)) * 100));
        band.style.top = topPct.toFixed(2) + "%";
        band.style.height = hPct.toFixed(2) + "%";
        band.innerHTML = '<span class="scan-band-tag">' + (isMatched ? "Matched" : "~Approx") + "</span>";
        canvas.appendChild(band);
      }

      stage.innerHTML = "";
      stage.appendChild(canvas);

      const doScroll = () => {
        if (autoCenter && region) {
          scrollScanToRegion(img, region);
        }
      };
      if (img.complete && img.naturalHeight > 0) {
        requestAnimationFrame(doScroll);
      } else {
        img.addEventListener("load", () => requestAnimationFrame(doScroll), { once: true });
      }
    }

    function updateVerdictUI(status) {
      const btnPass = document.getElementById("btn-pass");
      const btnEdit = document.getElementById("btn-edit");
      const btnFlag = document.getElementById("btn-flag");
      btnPass.classList.toggle("active", status === "pass");
      btnEdit.classList.toggle("active", status === "edit");
      btnFlag.classList.toggle("active", status === "flagged");
      btnPass.setAttribute("aria-checked", status === "pass" ? "true" : "false");
      btnEdit.setAttribute("aria-checked", status === "edit" ? "true" : "false");
      btnFlag.setAttribute("aria-checked", status === "flagged" ? "true" : "false");

      const hintMap = {
        pending: "Pending review",
        pass: "Passed (no edit)",
        edit: "Edit will patch file",
        flagged: "Flagged for follow-up"
      };
      document.getElementById("verdict-hint").textContent = hintMap[status] || status;
    }

    function updateOverlapNotice(item) {
      const notice = document.getElementById("overlap-notice");
      const others = getOtherWindowEditors(item);
      if (others.length > 0) {
        notice.style.display = "block";
        notice.innerHTML =
          "<strong>Live buffer sync:</strong> Earlier edit(s) from <code>" +
          escapeHtml(others.join(", ")) +
          "</code> are already reflected here. Verify and click <em>Pass as-is</em>, or edit further (overlapping changes merge cleanly).";
      } else {
        notice.style.display = "none";
      }
    }

    function selectItem(itemId) {
      const item = DATA.items.find(x => x.item_id === itemId);
      if (!item) return;
      state.selectedId = itemId;
      state.viewedPage = item.page;
      const dec = getDecision(item);
      const win = getWindow(item);

      const meta = document.getElementById("item-meta");
      const riskCls = item.risk.toLowerCase();
      const catLabel = (item.merged_categories && item.merged_categories.length > 1)
        ? item.merged_categories.join(" + ")
        : item.category;
      const lineDisp = (item.end_line && item.end_line > item.line)
        ? ("lines " + item.line + "–" + item.end_line)
        : ("line " + item.line);
      const locPill = DATA.source_origin === "tex_source"
        ? lineDisp
        : ("p. " + (item.page ?? "?") + " · " + lineDisp);
      meta.innerHTML =
        '<strong>' + escapeHtml(item.item_id) + '</strong>' +
        '<span class="pill ' + riskCls + '">' + escapeHtml(item.risk) + '</span>' +
        '<span class="pill">' + escapeHtml(catLabel) + '</span>' +
        '<span class="pill">' + locPill + '</span>' +
        '<span class="pill">' + item.est_minutes + 'm</span>' +
        (item.in_primary_budget ? "" : '<span class="pill warn">Overflow</span>');

      document.getElementById("item-reason").textContent = "Flag reason: " + (item.reason || item.excerpt || "");
      document.getElementById("line-range-label").textContent =
        "Live lines " + win.start + "–" + win.end;

      const liveSnippet = getLiveSnippet(item);
      const editor = document.getElementById("md-editor");
      editor.dataset.itemId = item.item_id;
      editor.value = liveSnippet;
      document.getElementById("item-note").value = dec.note || "";
      persist();

      updateOverlapNotice(item);
      updateVerdictUI(dec.status);

      const preview = document.getElementById("preview-box");
      preview.innerHTML = renderMarkdownPreview(liveSnippet, win, item);
      typesetPreview(preview);
      requestAnimationFrame(() => scrollPreviewToTarget(preview));

      renderScanImage(state.viewedPage, item, true);
      renderQueueList();
    }

    function currentItem() {
      return DATA.items.find(x => x.item_id === state.selectedId) || null;
    }

    function revertCurrentSnippet(skipConfirm = false) {
      const item = currentItem();
      if (!item) return false;
      const others = getOtherWindowEditors(item);
      if (!skipConfirm && others.length > 0) {
        const ok = window.confirm(
          "This window overlaps edits made in " + others.join(", ") +
          ". Reverting this snippet restores the original source lines for this window (including overlapping edits). Continue?"
        );
        if (!ok) return false;
      }
      applySnippetToLiveBuffer(item, item.context_markdown, null);
      persist();
      return true;
    }

    function setStatus(newStatus, advance = false) {
      const item = currentItem();
      if (!item) return;
      const dec = getDecision(item);

      // Guard against accidentally losing edits when switching verdict away from "edit"
      if (newStatus !== "edit" && hasOwnLiveEdits(item)) {
        const others = getOtherWindowEditors(item);
        const label = newStatus === "pass" ? "Pass as-is" : "Flag";
        if (others.length === 0) {
          const ok = window.confirm(
            "You edited Markdown text for " + item.item_id +
            ". Switching verdict to \"" + label + "\" will discard your edits on this snippet. Continue?"
          );
          if (!ok) return;
          revertCurrentSnippet(true);
        } else {
          const ok = window.confirm(
            "Lines in this window were edited by both " + item.item_id + " and " + others.join(", ") +
            ". Mark " + item.item_id + " as \"" + label + "\" while keeping the shared live buffer edits?"
          );
          if (!ok) return;
          const win = getWindow(item);
          for (let i = win.start - 1; i < win.end && i < state.lineOwners.length; i++) {
            const owners = state.lineOwners[i] || [];
            if (owners.includes(item.item_id) && owners.length > 1) {
              state.lineOwners[i] = owners.filter(o => o !== item.item_id);
            }
          }
        }
      }

      dec.status = newStatus;
      dec.note = document.getElementById("item-note").value;
      persist();
      selectItem(item.item_id);
      if (advance) stepItem(1);
    }

    function stepItem(delta) {
      const items = filteredItems();
      if (!items.length) return;
      const idx = items.findIndex(x => x.item_id === state.selectedId);
      const nextIdx = idx === -1 ? 0 : Math.max(0, Math.min(items.length - 1, idx + delta));
      selectItem(items[nextIdx].item_id);
    }

    function countEpistemicInText(text) {
      // Strip frontmatter & QA_AUDIT_LOG to match Stage 5 Python count_epistemic_tags()
      let body = String(text || "").replace(/<!--\s*QA_AUDIT_LOG\b[\s\S]*?-->/g, "");
      const fm = body.match(/^---\r?\n[\s\S]*?\r?\n---(?:\r?\n|$)/);
      if (fm) body = body.slice(fm[0].length);
      const counts = { ILLEGIBLE: 0, UNCERTAIN: 0, SIC: 0 };
      const re = /\[(ILLEGIBLE|UNCERTAIN|SIC)(?::[^\]]*)?\]/g;
      let m;
      while ((m = re.exec(body)) !== null) {
        counts[m[1]] = (counts[m[1]] || 0) + 1;
      }
      return counts;
    }

    function computeRemainingEpistemic() {
      if (state.liveLines && state.liveLines.length > 0) {
        return countEpistemicInText(state.liveLines.join("\n"));
      }
      return DATA.base_epistemic || { ILLEGIBLE: 0, UNCERTAIN: 0, SIC: 0 };
    }

    // --- Minimal Non-Overlapping Document Patch Hunk Diff (Myers O(ND)) ---
    function computeDocumentPatches() {
      const orig = DATA.source_lines || [];
      const curr = state.liveLines || [];
      const nOrig = orig.length;
      const nCurr = curr.length;

      let pref = 0;
      while (pref < nOrig && pref < nCurr && orig[pref] === curr[pref]) pref++;
      let suff = 0;
      while (
        suff < (nOrig - pref) &&
        suff < (nCurr - pref) &&
        orig[nOrig - 1 - suff] === curr[nCurr - 1 - suff]
      ) {
        suff++;
      }

      if (pref + suff === nOrig && pref + suff === nCurr) {
        return [];
      }

      const a = orig.slice(pref, nOrig - suff);
      const b = curr.slice(pref, nCurr - suff);
      const N = a.length;
      const M = b.length;
      const maxD = Math.min(N + M, 500);

      function collectOwners(cStart, cEnd, oStart, oEnd) {
        const set = new Set();
        for (let i = cStart; i < cEnd && i < state.lineOwners.length; i++) {
          (state.lineOwners[i] || []).forEach(id => set.add(id));
        }
        if (set.size === 0) {
          DATA.items.forEach(it => {
            if (getDecision(it).status === "edit") {
              if (it.context_start_line <= Math.max(oStart, oEnd) && it.context_end_line >= oStart) {
                set.add(it.item_id);
              }
            }
          });
        }
        return Array.from(set);
      }

      // Myers shortest edit script
      const offset = maxD;
      const v = new Int32Array(2 * maxD + 1);
      v.fill(-1);
      v[offset + 1] = 0;
      const trace = [];
      let foundD = -1;

      for (let d = 0; d <= maxD; d++) {
        trace.push(v.slice());
        for (let k = -d; k <= d; k += 2) {
          let x;
          if (k === -d || (k !== d && v[offset + k - 1] < v[offset + k + 1])) {
            x = v[offset + k + 1];
          } else {
            x = v[offset + k - 1] + 1;
          }
          let y = x - k;
          while (x < N && y < M && a[x] === b[y]) {
            x++;
            y++;
          }
          v[offset + k] = x;
          if (x >= N && y >= M) {
            foundD = d;
            break;
          }
        }
        if (foundD !== -1) break;
      }

      if (foundD === -1) {
        // Fallback: single non-overlapping hunk spanning the changed region
        const startLine = pref + 1;
        const endLine = nOrig - suff;
        return [{
          start_line: startLine,
          end_line: endLine,
          original_lines: a,
          replacement_lines: b,
          source_item_ids: collectOwners(pref, nCurr - suff, startLine, endLine)
        }];
      }

      // Backtrack operations
      const ops = [];
      let x = N;
      let y = M;
      for (let d = foundD; d > 0; d--) {
        const prevV = trace[d];
        const k = x - y;
        let prevK;
        if (k === -d || (k !== d && prevV[offset + k - 1] < prevV[offset + k + 1])) {
          prevK = k + 1;
        } else {
          prevK = k - 1;
        }
        const prevX = prevV[offset + prevK];
        const prevY = prevX - prevK;
        while (x > prevX && y > prevY) {
          ops.push({ type: "eq", ax: x - 1, by: y - 1 });
          x--;
          y--;
        }
        if (x === prevX) {
          ops.push({ type: "ins", ax: x, by: y - 1 });
          y--;
        } else {
          ops.push({ type: "del", ax: x - 1, by: y });
          x--;
        }
      }
      while (x > 0 && y > 0) {
        ops.push({ type: "eq", ax: x - 1, by: y - 1 });
        x--;
        y--;
      }
      ops.reverse();

      // Group contiguous non-equal runs into strictly non-overlapping hunks
      const hunks = [];
      let i = 0;
      let curA = 0;
      let curB = 0;
      while (i < ops.length) {
        if (ops[i].type === "eq") {
          curA++;
          curB++;
          i++;
          continue;
        }
        const aStart = curA;
        const bStart = curB;
        while (i < ops.length && ops[i].type !== "eq") {
          if (ops[i].type === "del") curA++;
          else if (ops[i].type === "ins") curB++;
          i++;
        }
        const startLine = pref + aStart + 1;
        const endLine = pref + curA; // equals startLine - 1 for pure insertion
        hunks.push({
          start_line: startLine,
          end_line: endLine,
          original_lines: a.slice(aStart, curA),
          replacement_lines: b.slice(bStart, curB),
          source_item_ids: collectOwners(pref + bStart, pref + curB, startLine, endLine)
        });
      }
      return hunks;
    }

    function buildAuditLogText(reviewedAt) {
      const b = DATA.qa_budget_report || {};
      const sb = b.scheduled_by_risk || {};
      const ob = b.overflow_by_risk || {};
      const { counts } = countStatuses();
      const remEp = computeRemainingEpistemic();
      const patches = computeDocumentPatches();
      const editedItemIds = new Set();
      patches.forEach(h => (h.source_item_ids || []).forEach(id => editedItemIds.add(id)));
      const appliedEditCount = editedItemIds.size || patches.length;
      const cleanNotes = (state.overall_notes || "").replace(/\s+/g, " ").trim() || "none";
      const fmtRisk = d => "CRITICAL=" + (d.CRITICAL || 0) + ", HIGH=" + (d.HIGH || 0) + ", MEDIUM=" + (d.MEDIUM || 0);
      return [
        "<!-- QA_AUDIT_LOG",
        "pipeline_version: " + DATA.pipeline_version,
        "citekey: " + DATA.citekey,
        "qa_status: " + state.qa_status,
        "stage4_passed: " + (DATA.passed_hard_gates ? "true" : "false"),
        "qa_budget_minutes: " + (b.budget_minutes ?? 30.0),
        "qa_primary_scheduled: " + (b.scheduled_count ?? 0) + " (" + (b.scheduled_minutes ?? 0) + "m; " + fmtRisk(sb) + ")",
        "qa_overflow_remaining: " + (b.overflow_count ?? 0) + " (" + (b.overflow_minutes ?? 0) + "m; " + fmtRisk(ob) + ")",
        "qa_overflow_included_in_review: " + (DATA.include_overflow ? "true" : "false"),
        "qa_has_mid_to_high_overflow: " + (b.has_mid_to_high_overflow ? "true" : "false"),
        "stage5_pass: " + counts.pass,
        "stage5_edit: " + counts.edit,
        "stage5_flagged: " + counts.flagged,
        "stage5_pending: " + counts.pending,
        "stage5_applied_edits: " + appliedEditCount,
        "remaining_epistemic_illegible: " + remEp.ILLEGIBLE,
        "remaining_epistemic_uncertain: " + remEp.UNCERTAIN,
        "remaining_epistemic_sic: " + remEp.SIC,
        "source_markdown_sha256: " + DATA.source_markdown_sha256,
        "reviewer: " + ((state.reviewer || "").trim() || "unspecified"),
        "reviewed_at: " + reviewedAt,
        "notes: " + cleanNotes,
        "-->"
      ].join("\n");
    }

    function buildDecisionsPayload() {
      const now = new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
      const patches = computeDocumentPatches();
      const itemsOut = DATA.items.map(it => {
        const d = getDecision(it);
        const liveSnip = getLiveSnippet(it);
        const changed = d.status === "edit" && liveSnip !== it.context_markdown;
        return {
          item_id: it.item_id,
          risk: it.risk,
          page: it.page,
          line: it.line,
          in_primary_budget: it.in_primary_budget,
          status: d.status,
          note: d.note || "",
          context_start_line: it.context_start_line,
          context_end_line: it.context_end_line,
          context_sha256: it.context_sha256,
          edited_markdown: changed ? liveSnip : null
        };
      });
      return {
        pipeline_version: DATA.pipeline_version,
        citekey: DATA.citekey,
        source_markdown: DATA.source_markdown,
        source_markdown_sha256: DATA.source_markdown_sha256,
        include_overflow: DATA.include_overflow,
        reviewer: (state.reviewer || "").trim() || "unspecified",
        qa_status: state.qa_status,
        reviewed_at: now,
        notes: state.overall_notes || "",
        qa_audit_log_block: buildAuditLogText(now),
        document_patches: patches,
        decisions: itemsOut
      };
    }

    function downloadText(filename, content, mime) {
      const blob = new Blob([content], { type: mime });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = filename;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    }

    function refreshExportPreview() {
      state.reviewer = document.getElementById("exp-reviewer").value;
      state.qa_status = document.getElementById("exp-status").value;
      state.overall_notes = document.getElementById("exp-notes").value;
      persist();
      const now = new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
      document.getElementById("audit-preview").textContent = buildAuditLogText(now);
      document.getElementById("cli-apply-cmd").textContent =
        "python -m math2md apply --citekey " + DATA.citekey;
    }

    // --- Split Pane Resizer & Sidebar Toggle ---
    function applyLayoutPrefs() {
      const paneLeft = document.getElementById("pane-left");
      paneLeft.style.flexBasis = state.splitRatio + "%";

      const sidebar = document.getElementById("queue-sidebar");
      const toggleBtn = document.getElementById("btn-toggle-sidebar");
      sidebar.classList.toggle("collapsed", state.sidebarCollapsed);
      toggleBtn.classList.toggle("toggle-on", !state.sidebarCollapsed);

      const bandBtn = document.getElementById("btn-scan-band");
      bandBtn.textContent = state.showPinpointBand ? "Band: On" : "Band: Off";
      bandBtn.classList.toggle("toggle-on", state.showPinpointBand);

      const isTex = DATA.source_origin === "tex_source";
      ["btn-scan-center", "btn-scan-band", "btn-page-prev", "btn-page-home", "btn-page-next", "scan-zoom"].forEach(id => {
        const el = document.getElementById(id);
        if (el) el.style.display = isTex ? "none" : "";
      });
      const copyTexBtn = document.getElementById("btn-copy-tex");
      if (copyTexBtn) copyTexBtn.style.display = isTex ? "" : "none";
    }

    function initSplitResizer() {
      const resizer = document.getElementById("split-resizer");
      const container = document.getElementById("split-container");
      const paneLeft = document.getElementById("pane-left");
      let dragging = false;

      resizer.addEventListener("pointerdown", e => {
        dragging = true;
        resizer.classList.add("dragging");
        if (resizer.setPointerCapture) resizer.setPointerCapture(e.pointerId);
        e.preventDefault();
      });

      resizer.addEventListener("pointermove", e => {
        if (!dragging) return;
        const rect = container.getBoundingClientRect();
        if (rect.width <= 0) return;
        const rawPct = ((e.clientX - rect.left) / rect.width) * 100;
        const clamped = Math.max(22, Math.min(78, Math.round(rawPct * 10) / 10));
        state.splitRatio = clamped;
        paneLeft.style.flexBasis = clamped + "%";
      });

      function endDrag(e) {
        if (!dragging) return;
        dragging = false;
        resizer.classList.remove("dragging");
        if (resizer.releasePointerCapture && e && e.pointerId != null) {
          try { resizer.releasePointerCapture(e.pointerId); } catch (_) {}
        }
        persistUiPrefs();
      }

      resizer.addEventListener("pointerup", endDrag);
      resizer.addEventListener("pointercancel", endDrag);
      resizer.addEventListener("dblclick", () => {
        state.splitRatio = 50;
        paneLeft.style.flexBasis = "50%";
        persistUiPrefs();
      });
    }

    // Wire events
    document.getElementById("btn-toggle-sidebar").onclick = () => {
      state.sidebarCollapsed = !state.sidebarCollapsed;
      applyLayoutPrefs();
      persistUiPrefs();
    };
    document.getElementById("btn-scan-band").onclick = () => {
      state.showPinpointBand = !state.showPinpointBand;
      applyLayoutPrefs();
      persistUiPrefs();
      renderScanImage(state.viewedPage, currentItem(), false);
    };
    document.getElementById("btn-copy-tex").onclick = async () => {
      const it = currentItem();
      const reg = it && it.tex_source_region;
      if (!reg || !reg.lines) return;
      const startOff = Math.max(0, reg.match_start - reg.start_line);
      const endOff = Math.min(reg.lines.length, reg.match_end - reg.start_line + 1);
      const txt = reg.lines.slice(startOff, endOff).join("\n");
      const btn = document.getElementById("btn-copy-tex");
      try {
        await navigator.clipboard.writeText(txt);
        btn.textContent = "Copied!";
        setTimeout(() => (btn.textContent = "Copy TeX"), 1400);
      } catch (_) {}
    };
    document.getElementById("btn-scan-center").onclick = () => {
      const it = currentItem();
      if (!it) return;
      state.viewedPage = it.page;
      renderScanImage(state.viewedPage, it, true);
    };

    document.getElementById("filter-queue").onchange = renderQueueList;
    document.getElementById("filter-risk").onchange = renderQueueList;
    document.getElementById("filter-status").onchange = renderQueueList;
    document.getElementById("btn-prev").onclick = () => stepItem(-1);
    document.getElementById("btn-next").onclick = () => stepItem(1);
    document.getElementById("btn-pass").onclick = () => setStatus("pass", true);
    document.getElementById("btn-edit").onclick = () => setStatus("edit", false);
    document.getElementById("btn-flag").onclick = () => setStatus("flagged", true);
    document.getElementById("btn-reset").onclick = () => {
      const it = currentItem();
      if (!it) return;
      if (hasOwnLiveEdits(it)) {
        if (!revertCurrentSnippet(false)) return;
      }
      state.decisions[it.item_id] = { status: "pending", note: "" };
      persist();
      selectItem(it.item_id);
    };
    document.getElementById("btn-revert-text").onclick = () => {
      const it = currentItem();
      if (!it) return;
      if (revertCurrentSnippet(false)) {
        const dec = getDecision(it);
        if (dec.status === "edit") dec.status = "pending";
        persist();
        selectItem(it.item_id);
      }
    };
    function findForeignContextMatch(rawText, currentItemId, currentLiveSnippet, currentBaseSnippet) {
      const norm = String(rawText || "").replace(/\r\n/g, "\n");
      if (norm.length < 40) return null;
      if (norm === String(currentLiveSnippet || "").replace(/\r\n/g, "\n")) return null;
      if (norm === String(currentBaseSnippet || "").replace(/\r\n/g, "\n")) return null;
      return DATA.items.find(other =>
        other.item_id !== currentItemId &&
        String(other.context_markdown || "").replace(/\r\n/g, "\n") === norm
      ) || null;
    }

    function showEditorGuardNotice(message) {
      const notice = document.getElementById("overlap-notice");
      notice.style.display = "block";
      notice.innerHTML = "<strong>Safety guard:</strong> " + escapeHtml(message);
    }

    document.getElementById("md-editor").addEventListener("input", e => {
      const it = currentItem();
      if (!it) return;
      const liveBefore = getLiveSnippet(it);
      if (e.target.dataset.itemId && e.target.dataset.itemId !== it.item_id) {
        e.target.dataset.itemId = it.item_id;
        e.target.value = liveBefore;
        showEditorGuardNotice("Blocked stale editor input bound to another item; restored " + it.item_id + ".");
        return;
      }
      const foreign = findForeignContextMatch(e.target.value, it.item_id, liveBefore, it.context_markdown);
      if (foreign) {
        e.target.value = liveBefore;
        showEditorGuardNotice(
          "Blocked accidental overwrite of " + it.item_id + " with " + foreign.item_id + "'s snippet (e.g. from browser restore/undo)."
        );
        return;
      }
      const dec = getDecision(it);
      applySnippetToLiveBuffer(it, e.target.value, it.item_id);
      if (hasOwnLiveEdits(it)) {
        dec.status = "edit";
      } else if (dec.status === "pending") {
        dec.status = "edit";
      }
      persist();
      const win = getWindow(it);
      document.getElementById("line-range-label").textContent = "Live lines " + win.start + "–" + win.end;
      updateVerdictUI(dec.status);
      const preview = document.getElementById("preview-box");
      preview.innerHTML = renderMarkdownPreview(e.target.value, win, it);
      typesetPreview(preview);
      renderQueueList();
    });
    document.getElementById("item-note").addEventListener("input", e => {
      const it = currentItem();
      if (!it) return;
      getDecision(it).note = e.target.value;
      persist();
    });
    document.getElementById("scan-zoom").onchange = () => renderScanImage(state.viewedPage, currentItem(), true);
    function getAvailablePages() {
      return Object.keys(DATA.page_images || {})
        .map(k => Number(k))
        .filter(n => !Number.isNaN(n))
        .sort((a, b) => a - b);
    }
    document.getElementById("btn-page-prev").onclick = () => {
      if (state.viewedPage == null) return;
      const avail = getAvailablePages();
      if (avail.length > 0) {
        let prev = null;
        for (let i = avail.length - 1; i >= 0; i--) {
          if (avail[i] < state.viewedPage) { prev = avail[i]; break; }
        }
        if (prev != null) {
          state.viewedPage = prev;
          renderScanImage(state.viewedPage, currentItem(), false);
        }
      } else if (state.viewedPage > 1) {
        state.viewedPage -= 1;
        renderScanImage(state.viewedPage, currentItem(), false);
      }
    };
    document.getElementById("btn-page-home").onclick = () => {
      const it = currentItem();
      if (it) {
        state.viewedPage = it.page;
        renderScanImage(state.viewedPage, it, true);
      }
    };
    document.getElementById("btn-page-next").onclick = () => {
      if (state.viewedPage == null) return;
      const avail = getAvailablePages();
      if (avail.length > 0) {
        let next = null;
        for (let i = 0; i < avail.length; i++) {
          if (avail[i] > state.viewedPage) { next = avail[i]; break; }
        }
        if (next != null) {
          state.viewedPage = next;
          renderScanImage(state.viewedPage, currentItem(), false);
        }
      } else {
        state.viewedPage += 1;
        renderScanImage(state.viewedPage, currentItem(), false);
      }
    };

    // Export modal events
    const dlg = document.getElementById("export-dialog");
    document.getElementById("btn-export").onclick = () => {
      document.getElementById("exp-reviewer").value = state.reviewer;
      document.getElementById("exp-status").value = state.qa_status;
      document.getElementById("exp-notes").value = state.overall_notes;
      refreshExportPreview();
      dlg.showModal();
    };
    ["exp-reviewer", "exp-status", "exp-notes"].forEach(id => {
      document.getElementById(id).addEventListener("input", refreshExportPreview);
    });
    document.getElementById("btn-copy-log").onclick = async () => {
      const txt = document.getElementById("audit-preview").textContent;
      try {
        await navigator.clipboard.writeText(txt);
        document.getElementById("btn-copy-log").textContent = "Copied!";
        setTimeout(() => (document.getElementById("btn-copy-log").textContent = "Copy QA_AUDIT_LOG"), 1500);
      } catch (_) {
        downloadText("qa_audit_log.txt", txt + "\n", "text/plain");
      }
    };
    document.getElementById("btn-dl-log").onclick = () => {
      downloadText("qa_audit_log.txt", document.getElementById("audit-preview").textContent + "\n", "text/plain");
    };
    document.getElementById("btn-dl-json").onclick = () => {
      const payload = buildDecisionsPayload();
      const safeKey = String(DATA.citekey || "paper").replace(/[^A-Za-z0-9._-]+/g, "_");
      downloadText("qa_decisions_" + safeKey + ".json", JSON.stringify(payload, null, 2) + "\n", "application/json");
    };
    document.getElementById("btn-close-modal").onclick = () => dlg.close();

    // Keyboard shortcuts (ignored while typing inside inputs/textarea)
    document.addEventListener("keydown", e => {
      const tag = (document.activeElement && document.activeElement.tagName || "").toLowerCase();
      if (tag === "textarea" || tag === "input" || tag === "select" || dlg.open) return;
      if (e.key === "j") stepItem(1);
      else if (e.key === "k") stepItem(-1);
      else if (e.key === "p") setStatus("pass", true);
      else if (e.key === "e") setStatus("edit", false);
      else if (e.key === "f") setStatus("flagged", true);
    });

    // Re-sync textarea against live buffer on bfcache / browser session restore
    window.addEventListener("pageshow", () => {
      const it = currentItem();
      if (!it) return;
      const editor = document.getElementById("md-editor");
      editor.dataset.itemId = it.item_id;
      const expected = getLiveSnippet(it);
      if (editor.value !== expected) {
        editor.value = expected;
      }
    });

    // Boot
    window.addEventListener("DOMContentLoaded", () => {
      loadSaved();
      applyLayoutPrefs();
      initSplitResizer();
      renderHeaderAndBanners();
      if (DATA.items.length > 0) {
        const initialId =
          state.selectedId && DATA.items.some(x => x.item_id === state.selectedId)
            ? state.selectedId
            : DATA.items[0].item_id;
        selectItem(initialId);
      } else {
        renderQueueList();
        document.getElementById("preview-box").innerHTML =
          '<div class="empty-state"><strong>0 flagged items to review.</strong><br>Click <em>Export QA_AUDIT_LOG &amp; Decisions</em> to sign off.</div>';
        document.getElementById("scan-stage").innerHTML =
          '<div class="scan-missing">No flagged pages in queue.</div>';
      }
      setTimeout(() => {
        if (currentItem()) {
          const preview = document.getElementById("preview-box");
          typesetPreview(preview);
          scrollPreviewToTarget(preview);
        }
      }, 600);
    });
  </script>
</body>
</html>
"""


def build_viewer(args: argparse.Namespace) -> Path:
    work_root = Path(args.work_dir) / args.citekey
    qa_queue_path = Path(args.qa_queue) if args.qa_queue else (work_root / "qa_queue.json")
    md_path = Path(args.markdown) if args.markdown else (work_root / "stage3_clean.md")
    pages_dir = Path(args.pages_dir) if args.pages_dir else (work_root / "pages")
    layout_path = (
        Path(args.page_layout)
        if getattr(args, "page_layout", None)
        else (work_root / "page_layout.json")
    )
    out_html = Path(args.out) if args.out else (work_root / "qa_viewer.html")

    if not qa_queue_path.is_file():
        raise SystemExit(f"Stage 4 audit report not found: {qa_queue_path}")
    if not md_path.is_file():
        raise SystemExit(f"Stage 3 markdown not found: {md_path}")

    audit = read_json(qa_queue_path)
    md_text = md_path.read_text(encoding="utf-8")
    md_lines = md_text.splitlines()
    md_sha = sha256_file(md_path)
    page_spans = _build_page_line_spans(md_lines)
    page_layout: dict[str, Any] | None = read_json(layout_path) if layout_path.is_file() else None

    raw_items: list[dict[str, Any]] = []
    for it in audit.get("primary_queue", []):
        copy = dict(it)
        copy["in_primary_budget"] = True
        raw_items.append(copy)
    if args.include_overflow:
        for it in audit.get("overflow_queue", []):
            copy = dict(it)
            copy["in_primary_budget"] = False
            raw_items.append(copy)

    page_anchor_lines: dict[int, int] = {}
    for lno, ln in enumerate(md_lines, start=1):
        m_anchor = PAGE_ANCHOR_RE.search(ln)
        if m_anchor:
            page_anchor_lines.setdefault(int(m_anchor.group(1)), lno)

    manifest_path = work_root / "manifest.json"
    manifest_data: dict[str, Any] = {}
    source_origin = ""
    if manifest_path.is_file():
        try:
            manifest_data = read_json(manifest_path)
            source_origin = str(manifest_data.get("origin") or "")
        except Exception:
            manifest_data = {}
            source_origin = ""
    is_tex_source = source_origin == "tex_source"

    tex_filename: str | None = None
    tex_lines: list[str] = []
    tex_index: dict[str, Any] | None = None
    if is_tex_source:
        tex_filename, tex_lines = _load_tex_source_lines(work_root, manifest_data)
        if tex_lines:
            tex_index = _prepare_tex_source_index(tex_lines)

    enriched_items: list[dict[str, Any]] = []
    needed_pages: set[int] = set()
    matched_regions = 0

    for it in raw_items:
        page_val = it.get("page")
        page_int = int(page_val) if page_val is not None else None
        raw_line = int(it.get("line") or 0)
        if raw_line > 0:
            line_num = raw_line
        elif page_int is not None and page_int in page_anchor_lines:
            line_num = page_anchor_lines[page_int]
        else:
            line_num = 1

        raw_end = it.get("end_line")
        end_line_num = int(raw_end) if (raw_end is not None and int(raw_end) >= line_num) else line_num

        linked_start: int | None = None
        linked_end: int | None = None
        if str(it.get("category", "")).startswith("flag_"):
            linked_start, linked_end = find_linked_display_block(md_lines, line_num)

        start_l, end_l, snippet = extract_balanced_context(
            md_lines,
            line_num,
            radius=args.context_lines,
            min_include_line=linked_start,
            max_include_line=end_line_num,
        )

        scan_region: dict[str, Any] | None = None
        tex_source_region: dict[str, Any] | None = None
        if is_tex_source:
            if tex_index is not None and tex_filename is not None:
                tex_source_region = locate_tex_source_region(
                    md_lines=md_lines,
                    tex_lines=tex_lines,
                    tex_filename=tex_filename,
                    tex_index=tex_index,
                    target_start=linked_start or line_num,
                    target_end=linked_end or end_line_num,
                    match_text=it.get("match_text"),
                    category=str(it.get("category", "")),
                )
                if tex_source_region and tex_source_region.get("confidence") == "matched":
                    matched_regions += 1
        else:
            if page_int is not None:
                needed_pages.add(page_int)
            scan_region = compute_item_scan_region(
                md_lines=md_lines,
                page_spans=page_spans,
                page_layout=page_layout,
                page=page_int,
                target_start=line_num,
                target_end=end_line_num,
                linked_start=linked_start,
                linked_end=linked_end,
            )
            if scan_region and scan_region.get("confidence") == "matched":
                matched_regions += 1

        enriched_items.append(
            {
                "item_id": str(it["item_id"]),
                "risk": str(it["risk"]),
                "category": str(it.get("category", "general")),
                "merged_categories": list(it.get("merged_categories") or []),
                "page": page_int,
                "line": line_num,
                "end_line": end_line_num,
                "match_text": it.get("match_text"),
                "linked_display_start_line": linked_start,
                "linked_display_end_line": linked_end,
                "excerpt": str(it.get("excerpt", "")),
                "reason": str(it.get("reason", "")),
                "est_minutes": float(it.get("est_minutes", 0.5)),
                "in_primary_budget": bool(it.get("in_primary_budget", True)),
                "context_start_line": start_l,
                "context_end_line": end_l,
                "context_markdown": snippet,
                "context_sha256": sha256_text(snippet),
                "scan_region": scan_region,
                "tex_source_region": tex_source_region,
            }
        )

    out_html.parent.mkdir(parents=True, exist_ok=True)
    page_images = (
        {}
        if is_tex_source
        else _collect_page_images(
            pages_dir=pages_dir,
            needed_pages=needed_pages,
            html_dir=out_html.parent,
            embed_images=args.embed_images,
        )
    )

    queue_sig_input = json.dumps(
        {
            "include_overflow": bool(args.include_overflow),
            "items": [
                [
                    it["item_id"],
                    it["category"],
                    it["line"],
                    it["end_line"],
                    it["context_sha256"],
                ]
                for it in enriched_items
            ],
        },
        separators=(",", ":"),
        ensure_ascii=False,
    )
    queue_signature = sha256_text(queue_sig_input)

    payload = {
        "pipeline_version": PIPELINE_VERSION,
        "citekey": args.citekey,
        "source_origin": source_origin,
        "tex_source_filename": tex_filename,
        "source_markdown": str(md_path.resolve()),
        "source_markdown_sha256": md_sha,
        "queue_signature": queue_signature,
        "source_lines": md_lines,
        "passed_hard_gates": bool(audit.get("passed_hard_gates", False)),
        "hard_errors": list(audit.get("hard_errors", [])),
        "warnings": list(audit.get("warnings", [])),
        "qa_budget_report": audit.get("qa_budget_report", {}),
        "base_epistemic": count_epistemic_tags(md_text),
        "include_overflow": bool(args.include_overflow),
        "items": enriched_items,
        "page_images": page_images,
    }

    katex_dir = Path(args.katex_dir) if args.katex_dir else None
    html = HTML_TEMPLATE.replace("__CITEKEY__", args.citekey)
    html = html.replace("__KATEX_TAGS__", _katex_head_tags(katex_dir, out_html.parent))
    html = html.replace("__PAYLOAD_JSON__", _json_for_script_tag(payload))

    write_text_atomic(out_html, html)

    b = audit.get("qa_budget_report", {})
    print(
        f"[stage5_qa_viewer:build] citekey={args.citekey} items_loaded={len(enriched_items)} "
        f"(include_overflow={args.include_overflow})"
    )
    print(
        f"  budget: scheduled={b.get('scheduled_count', 0)} ({b.get('scheduled_minutes', 0)}m / "
        f"{b.get('budget_minutes', 30)}m), overflow={b.get('overflow_count', 0)} "
        f"({b.get('overflow_minutes', 0)}m)"
    )
    if b.get("has_mid_to_high_overflow") and not args.include_overflow:
        print(
            "  ALERT: Mid-to-high risk items remain in overflow! "
            "Re-run with --include-overflow to audit them."
        )
    if is_tex_source:
        print(
            f"  mode=tex_source source={tex_filename or 'unavailable'} "
            f"tex_regions_matched={matched_regions}/{len(enriched_items)}"
        )
    else:
        print(
            f"  page_images_linked={len(page_images)} (embedded={args.embed_images}) "
            f"scan_regions_matched={matched_regions}/{len(enriched_items)} "
            f"(layout={'loaded' if page_layout else 'proportional-fallback'})"
        )
    print(f"  wrote: {out_html}")

    if args.open:
        webbrowser.open(out_html.resolve().as_uri())

    return out_html


# ---------------------------------------------------------------------------
# CLI Apply Mode
# ---------------------------------------------------------------------------

def validate_patches_against_decisions(
    patches: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
) -> None:
    """Verify every document patch hunk corresponds to at least one item marked 'edit'."""
    if not patches or not decisions:
        return

    status_by_id = {
        str(d["item_id"]): str(d.get("status", "pending"))
        for d in decisions
        if d.get("item_id")
    }
    if not status_by_id:
        return

    problems: list[str] = []
    for idx, hunk in enumerate(patches, start=1):
        start = int(hunk.get("start_line", 0))
        end = int(hunk.get("end_line", 0))
        src_ids = [str(i) for i in (hunk.get("source_item_ids") or []) if str(i)]
        if not src_ids:
            problems.append(
                f"patch #{idx} (lines {start}-{end}) has empty source_item_ids (unattributed edit)"
            )
            continue
        if not any(status_by_id.get(sid) == "edit" for sid in src_ids):
            statuses = ", ".join(f"{sid}={status_by_id.get(sid, 'unknown')}" for sid in src_ids)
            problems.append(
                f"patch #{idx} (lines {start}-{end}) references only non-edit item(s) ({statuses})"
            )

    if problems:
        detail = "; ".join(problems[:5])
        if len(problems) > 5:
            detail += f"; ... (+{len(problems) - 5} more)"
        raise SystemExit(
            "Inconsistent Stage 5 decisions vs. document_patches — refusing to apply silent or "
            f"unattributed edits: {detail}. Inspect qa_decisions.json or pass --force to override."
        )


def apply_document_patches(
    markdown_text: str,
    patches: list[dict[str, Any]],
    *,
    force: bool = False,
) -> tuple[str, list[str]]:
    """Apply non-overlapping unified document patch hunks bottom-up."""
    if not patches:
        return markdown_text, []

    sorted_asc = sorted(patches, key=lambda h: (int(h["start_line"]), int(h["end_line"])))
    for prev, curr in zip(sorted_asc, sorted_asc[1:]):
        prev_start = int(prev["start_line"])
        prev_end = int(prev["end_line"])
        curr_start = int(curr["start_line"])
        prev_is_insert = prev_end == prev_start - 1
        if prev_is_insert:
            if curr_start <= prev_start and int(curr["end_line"]) == curr_start - 1:
                raise SystemExit(
                    f"Duplicate insertion patch at line {curr_start}. Resolve manually before applying."
                )
            if curr_start < prev_start:
                raise SystemExit(
                    f"Overlapping document patch hunks around line {curr_start}."
                )
        elif curr_start <= prev_end:
            raise SystemExit(
                f"Overlapping document patch hunks detected ({prev_start}-{prev_end} vs {curr_start}-{curr['end_line']})."
            )

    lines = markdown_text.splitlines()
    applied_ids: list[str] = []

    for idx, hunk in enumerate(reversed(sorted_asc), start=1):
        start = int(hunk["start_line"])
        end = int(hunk["end_line"])
        is_insert = end == start - 1
        if is_insert:
            if start < 1 or start > len(lines) + 1:
                raise SystemExit(
                    f"Patch insertion line {start} out of bounds (file has {len(lines)} lines)."
                )
            current_slice: list[str] = []
        else:
            if start < 1 or end > len(lines) or start > end:
                raise SystemExit(
                    f"Patch line range {start}-{end} out of bounds (file has {len(lines)} lines)."
                )
            current_slice = lines[start - 1 : end]

        if not force:
            if "original_lines" in hunk and hunk["original_lines"] is not None:
                expected_lines = [str(x) for x in hunk["original_lines"]]
                if current_slice != expected_lines:
                    raise SystemExit(
                        f"Patch context mismatch at lines {start}-{end}. "
                        "stage3_clean.md changed since the viewer was built; pass --force to override."
                    )
            expected_sha = hunk.get("original_sha256")
            if expected_sha and sha256_text("\n".join(current_slice)) != expected_sha:
                raise SystemExit(
                    f"Patch SHA-256 mismatch at lines {start}-{end}. "
                    "stage3_clean.md changed since the viewer was built; pass --force to override."
                )

        replacement = [
            str(x).replace("\r\n", "\n") for x in (hunk.get("replacement_lines") or [])
        ]
        if is_insert:
            lines[start - 1 : start - 1] = replacement
        else:
            lines[start - 1 : end] = replacement

        src_ids = [str(i) for i in (hunk.get("source_item_ids") or []) if str(i)]
        if src_ids:
            for sid in src_ids:
                if sid not in applied_ids:
                    applied_ids.append(sid)
        else:
            applied_ids.append(f"PATCH-{len(sorted_asc) - idx + 1:04d}")

    applied_ids.reverse()
    return "\n".join(lines) + "\n", applied_ids


def apply_line_edits(
    markdown_text: str,
    decisions: list[dict[str, Any]],
    *,
    force: bool = False,
) -> tuple[str, list[str]]:
    """Apply legacy non-overlapping per-item line-range edits from Stage 5 decisions bottom-up."""
    edits = [
        d for d in decisions
        if d.get("status") == "edit"
        and d.get("edited_markdown") is not None
        and d.get("context_start_line") is not None
        and d.get("context_end_line") is not None
    ]
    if not edits:
        return markdown_text, []

    sorted_asc = sorted(edits, key=lambda e: (int(e["context_start_line"]), int(e["context_end_line"])))
    for prev, curr in zip(sorted_asc, sorted_asc[1:]):
        if int(curr["context_start_line"]) <= int(prev["context_end_line"]):
            raise SystemExit(
                f"Overlapping edit windows detected between {prev['item_id']} "
                f"(lines {prev['context_start_line']}-{prev['context_end_line']}) and "
                f"{curr['item_id']} (lines {curr['context_start_line']}-{curr['context_end_line']}). "
                "Resolve one of the overlapping edits manually or reset one item before applying."
            )

    lines = markdown_text.splitlines()
    applied_ids: list[str] = []

    for edit in reversed(sorted_asc):
        start = int(edit["context_start_line"])
        end = int(edit["context_end_line"])
        if start < 1 or end > len(lines) or start > end:
            raise SystemExit(
                f"Edit line range {start}-{end} for {edit['item_id']} out of bounds "
                f"(file has {len(lines)} lines)."
            )

        current_slice = "\n".join(lines[start - 1 : end])
        expected_sha = edit.get("context_sha256")
        if expected_sha and not force and sha256_text(current_slice) != expected_sha:
            raise SystemExit(
                f"Context hash mismatch on {edit['item_id']} (lines {start}-{end}). "
                "stage3_clean.md changed since the viewer was built; pass --force to override."
            )

        replacement_lines = str(edit["edited_markdown"]).replace("\r\n", "\n").splitlines()
        lines[start - 1 : end] = replacement_lines
        applied_ids.append(str(edit["item_id"]))

    applied_ids.reverse()
    return "\n".join(lines) + "\n", applied_ids


def _default_downloads_dir() -> Path:
    return Path.home() / "Downloads"


def discover_decisions_file(
    work_root: Path,
    citekey: str,
    source_sha: str,
    *,
    downloads_dir: Path | None = None,
) -> tuple[Path | None, str | None]:
    """Auto-discover exported Stage 5 decisions in work/<citekey>/ or ~/Downloads/.

    Downloads candidates are only accepted when BOTH `citekey` and `source_markdown_sha256`
    match the current `stage3_clean.md`. Returns `(path, origin)` without mutating disk;
    `run_apply` archives any external file into `work/<citekey>/qa_decisions.json`.
    """
    ws_candidates = [
        p
        for p in (
            work_root / "qa_decisions.json",
            work_root / f"qa_decisions_{citekey}.json",
        )
        if p.is_file()
    ]
    if ws_candidates:
        ws_candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return ws_candidates[0], "workspace"

    dl_dir = downloads_dir if downloads_dir is not None else _default_downloads_dir()
    if dl_dir.is_dir():
        dl_candidates = sorted(
            (p for p in dl_dir.glob("qa_decisions*.json") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for cand in dl_candidates:
            try:
                payload = read_json(cand)
            except Exception:
                continue
            if (
                str(payload.get("citekey") or "") == citekey
                and str(payload.get("source_markdown_sha256") or "") == source_sha
            ):
                return cand, f"downloads:{cand}"

    return None, None


def _resolve_apply_output_path(args: argparse.Namespace) -> Path:
    """Resolve final delivered Markdown path (default: work/<citekey>/output/<citekey>.md)."""
    if args.out:
        return Path(args.out)
    if getattr(args, "out_dir", None):
        return Path(args.out_dir) / f"{args.citekey}.md"
    return Path(args.work_dir) / args.citekey / "output" / f"{args.citekey}.md"


def run_apply(args: argparse.Namespace) -> Stage5SignoffLog:
    work_root = Path(args.work_dir) / args.citekey
    md_path = Path(args.markdown) if args.markdown else (work_root / "stage3_clean.md")
    qa_queue_path = Path(args.qa_queue) if args.qa_queue else (work_root / "qa_queue.json")
    out_md_path = _resolve_apply_output_path(args)

    if not md_path.is_file():
        raise SystemExit(f"Source markdown not found: {md_path}")

    source_text = md_path.read_text(encoding="utf-8")
    source_sha = sha256_file(md_path)

    audit: dict[str, Any] = read_json(qa_queue_path) if qa_queue_path.is_file() else {}
    budget_report = audit.get("qa_budget_report", {})
    stage4_passed = audit.get("passed_hard_gates")

    decisions_list: list[dict[str, Any]] = []
    document_patches: list[dict[str, Any]] | None = None
    included_overflow = False
    reviewer = args.reviewer or "unspecified"
    qa_status = args.status or "statements-verified"
    reviewed_at = utc_now_iso()
    notes = args.notes or ""
    custom_audit_block: str | None = None

    dec_path: Path | None = None
    external_dec_source: Path | None = None
    work_root_resolved = work_root.resolve()
    if args.decisions:
        dec_path = Path(args.decisions)
        if not dec_path.is_file():
            raise SystemExit(f"Decisions JSON not found: {dec_path}")
        if not dec_path.resolve().is_relative_to(work_root_resolved):
            external_dec_source = dec_path.resolve()
    else:
        auto_dec, auto_origin = discover_decisions_file(work_root, args.citekey, source_sha)
        if auto_dec is not None:
            dec_path = auto_dec
            if auto_origin == "workspace":
                print(f"[stage5_qa_viewer:apply] auto-loaded decisions: {dec_path}")
            else:
                external_dec_source = auto_dec.resolve()
                print(f"[stage5_qa_viewer:apply] auto-discovered decisions in Downloads: {dec_path}")

    if dec_path is not None:
        dec_payload = read_json(dec_path)

        recorded_sha = dec_payload.get("source_markdown_sha256")
        if recorded_sha and recorded_sha != source_sha and not args.force:
            raise SystemExit(
                f"Source markdown SHA-256 mismatch: decisions expect {recorded_sha[:12]}..., "
                f"but {md_path.name} is {source_sha[:12]}.... Pass --force to override."
            )

        decisions_list = list(dec_payload.get("decisions", []))
        if "document_patches" in dec_payload and isinstance(dec_payload["document_patches"], list):
            document_patches = list(dec_payload["document_patches"])
        included_overflow = bool(dec_payload.get("include_overflow", False))
        reviewer = args.reviewer or str(dec_payload.get("reviewer") or "unspecified")
        qa_status = args.status or str(dec_payload.get("qa_status") or "statements-verified")
        reviewed_at = str(dec_payload.get("reviewed_at") or reviewed_at)
        notes = args.notes if args.notes is not None else str(dec_payload.get("notes") or "")

    if args.audit_log_file:
        log_file = Path(args.audit_log_file)
        if not log_file.is_file():
            raise SystemExit(f"Audit log file not found: {log_file}")
        custom_audit_block = log_file.read_text(encoding="utf-8").strip()

    if qa_status not in VALID_QA_STATUSES:
        raise SystemExit(f"Invalid qa_status {qa_status!r}; expected one of {VALID_QA_STATUSES}.")

    if document_patches is not None:
        if not args.force:
            validate_patches_against_decisions(document_patches, decisions_list)
        patched_text, applied_edit_ids = apply_document_patches(
            source_text, document_patches, force=args.force
        )
    else:
        patched_text, applied_edit_ids = apply_line_edits(
            source_text, decisions_list, force=args.force
        )

    # Re-run deterministic Stage 4 hard gates on the post-edit document before delivery
    from scripts import stage4_audit

    manifest_path = work_root / "manifest.json"
    raw_path = work_root / "stage1_raw.md"
    post_audit = stage4_audit.run_audit_text(
        patched_text,
        markdown_path=str(out_md_path),
        raw_path=raw_path if raw_path.is_file() else None,
        manifest_path=manifest_path if manifest_path.is_file() else None,
        work_root=work_root,
    )
    if not post_audit.passed_hard_gates:
        err_summary = "\n  - ".join(post_audit.hard_errors[:10])
        if not args.force:
            raise SystemExit(
                f"Post-edit Stage 4 hard gates FAILED ({len(post_audit.hard_errors)} error(s)) — "
                f"refusing to write corrupted deliverable:\n  - {err_summary}\n"
                "Fix the Stage 5 edit/decisions and re-apply (or pass --force to override)."
            )
        print(
            f"[stage5_qa_viewer:apply] WARN (--force): post-edit Stage 4 hard gates failed "
            f"({len(post_audit.hard_errors)} error(s)):\n  - {err_summary}",
            file=sys.stderr,
        )
        stage4_passed = False
    else:
        stage4_passed = True

    remaining_epistemic = count_epistemic_tags(patched_text)

    counts = {"pass": 0, "edit": 0, "flagged": 0, "pending": 0}
    for d in decisions_list:
        st = str(d.get("status", "pending"))
        counts[st] = counts.get(st, 0) + 1

    audit_block = custom_audit_block or render_qa_audit_log_block(
        citekey=args.citekey,
        qa_status=qa_status,
        reviewer=reviewer,
        reviewed_at=reviewed_at,
        stage4_passed=stage4_passed,
        budget_report=budget_report,
        counts_by_status=counts,
        applied_edits=len(applied_edit_ids),
        included_overflow=included_overflow,
        source_sha256=source_sha,
        remaining_epistemic=remaining_epistemic,
        notes=notes,
    )

    final_text = update_frontmatter_qa_status(patched_text, qa_status)
    final_text = stamp_audit_log_footer(final_text, audit_block)

    write_text_atomic(out_md_path, final_text)

    signoff = Stage5SignoffLog(
        citekey=args.citekey,
        source_markdown=str(md_path.resolve()),
        source_markdown_sha256=source_sha,
        output_markdown=str(out_md_path.resolve()),
        output_markdown_sha256=sha256_file(out_md_path),
        qa_queue_path=str(qa_queue_path.resolve()) if qa_queue_path.is_file() else None,
        qa_status=qa_status,  # type: ignore[arg-type]
        reviewer=reviewer,
        reviewed_at=reviewed_at,
        applied_at=utc_now_iso(),
        pipeline_version=PIPELINE_VERSION,
        included_overflow=included_overflow,
        counts_by_status=counts,
        applied_edit_ids=applied_edit_ids,
        notes=notes,
        remaining_epistemic=remaining_epistemic,
    )

    signoff_path = work_root / "stage5_signoff.json"
    write_json(signoff_path, signoff.to_dict())

    # Archive external decisions file into work/<citekey>/qa_decisions.json once outputs succeed
    # (always preserves the original external file).
    archived_dec_path: Path | None = None
    if external_dec_source is not None and external_dec_source.is_file():
        archived_dec_path = work_root / "qa_decisions.json"
        if archived_dec_path.resolve() != external_dec_source:
            content = external_dec_source.read_text(encoding="utf-8").replace("\r\n", "\n")
            write_text_atomic(archived_dec_path, content)

    print(f"[stage5_qa_viewer:apply] citekey={args.citekey} qa_status={qa_status} reviewer={reviewer}")
    print(f"  applied_edits={len(applied_edit_ids)} ({applied_edit_ids or 'none'})")
    print(f"  counts={counts}")
    if archived_dec_path is not None:
        print(f"  archived decisions: {archived_dec_path}")
    print(f"  final markdown ready: {out_md_path}")
    print(f"  signoff log: {signoff_path}")
    return signoff


# ---------------------------------------------------------------------------
# CLI Entrypoint (supports `build`, `apply`, or bare `--citekey ...` as build)
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scripts.stage5_qa_viewer",
        description="Stage 5: Build side-by-side HTML QA viewer or apply signed-off QA decisions.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # Subcommand: build
    pb = sub.add_parser("build", help="Generate self-contained local HTML side-by-side QA viewer.")
    pb.add_argument("--citekey", required=True, help="Paper citekey matching work/<citekey>/.")
    pb.add_argument("--work-dir", default="work", help="Base working directory (default: work).")
    pb.add_argument("--qa-queue", default=None, help="Path to Stage 4 qa_queue.json.")
    pb.add_argument("--markdown", default=None, help="Path to stage3_clean.md.")
    pb.add_argument("--pages-dir", default=None, help="Directory holding page_XXX.png scans.")
    pb.add_argument(
        "--page-layout",
        default=None,
        help="Optional path to Stage 1 page_layout.json for exact PNG auto-scroll (default: work/<citekey>/page_layout.json).",
    )
    pb.add_argument("--out", default=None, help="Output HTML path (default: work/<citekey>/qa_viewer.html).")
    pb.add_argument(
        "--include-overflow",
        action="store_true",
        help="Load overflow queue items (beyond 30-min QA budget) into the viewer.",
    )
    pb.add_argument(
        "--embed-images",
        action="store_true",
        help="Base64-embed page PNGs into the HTML for single-file portability.",
    )
    pb.add_argument(
        "--katex-dir",
        default=None,
        help="Optional local KaTeX dist/ directory for 100%% offline rendering.",
    )
    pb.add_argument(
        "--context-lines",
        type=int,
        default=6,
        help="Lines of context above/below each flagged line (default: 6).",
    )
    pb.add_argument("--open", action="store_true", help="Open generated HTML in default web browser.")

    # Subcommand: apply
    pa = sub.add_parser("apply", help="Apply exported qa_decisions.json and stamp final Markdown.")
    pa.add_argument("--citekey", required=True, help="Paper citekey matching work/<citekey>/.")
    pa.add_argument("--work-dir", default="work", help="Base working directory (default: work).")
    pa.add_argument("--markdown", default=None, help="Input stage3_clean.md path.")
    pa.add_argument("--qa-queue", default=None, help="Optional qa_queue.json for budget metadata.")
    pa.add_argument("--decisions", default=None, help="Path to exported qa_decisions.json.")
    pa.add_argument(
        "--audit-log-file",
        default=None,
        help="Optional exported qa_audit_log.txt to stamp verbatim.",
    )
    pa.add_argument(
        "--out-dir",
        default=None,
        help="Directory for final delivered Markdown (default: work/<citekey>/output/).",
    )
    pa.add_argument(
        "--out",
        "--output",
        dest="out",
        default=None,
        help="Explicit output Markdown file path (overrides --out-dir; default: work/<citekey>/output/<citekey>.md).",
    )
    pa.add_argument("--status", choices=list(VALID_QA_STATUSES), default=None, help="Override qa_status.")
    pa.add_argument("--reviewer", default=None, help="Override reviewer name.")
    pa.add_argument("--notes", default=None, help="Override sign-off notes.")
    pa.add_argument(
        "--force",
        action="store_true",
        help="Bypass SHA-256, patch/decision consistency, and post-edit Stage 4 hard-gate safety checks.",
    )

    return p


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Allow shorthand `python -m scripts.stage5_qa_viewer --citekey X` -> `build`
    if raw_argv and raw_argv[0] not in ("build", "apply", "-h", "--help"):
        raw_argv = ["build", *raw_argv]

    parser = build_parser()
    args = parser.parse_args(raw_argv)
    if args.command == "build":
        build_viewer(args)
    elif args.command == "apply":
        run_apply(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
