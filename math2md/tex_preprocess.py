"""Stdlib-only LaTeX preprocessor, counter/reference resolver, and Pandoc post-processor.

Handles:
  - Comment & conditional stripping (`%` with backslash-parity, `\\begin{comment}`, `\\iffalse...\\fi`)
  - Preamble & body counter simulation (`\\newtheorem` with parent/shared counters, `\\newtheorem*`,
    `\\numberwithin`, `\\@addtoreset`, `\\appendix`, `\\setcounter`, `\\addtocounter`)
  - Section/subsection/subsubsection heading numbering, equation/subequations tagging (both labeled
    and unlabeled, skipping `\\nonumber`/`\\notag`, brace-aware `align`/`gather` row splitting),
    table/subtable counter & caption isolation, and `thebibliography` label prefixing
  - `.aux`, `.bbl`, and `.bib` parsing plus optional opt-in sandboxed `pdflatex` `.aux` compilation
  - Pandoc Markdown post-processing for placeholders, cross-ref links, and citations
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Literal

from math2md.contracts import PIPELINE_VERSION, TexRefMap, utc_now_iso

NUMBERED_EQ_ENVS = ("equation", "align", "gather", "multline", "eqnarray", "alignat", "flalign")
MULTILINE_EQ_ENVS = ("align", "gather", "eqnarray", "alignat", "flalign")
SINGLELINE_EQ_ENVS = ("equation", "multline")

_PANDOC_REF_LINK_RE = re.compile(
    r"\[\s*(?:\\\[|\$\$)?\s*([^\[\]\n$]+?)\s*(?:\\\]|\$\$)?\s*\]"
    r"\(#([^)\s]+)\)"
    r"(?:\{[^}]*reference-type=\"([^\"]+)\"[^}]*\})?",
    re.DOTALL,
)
_PANDOC_CITE_BRACKET_RE = re.compile(
    r"\[((?:[^\[\]@]*?)@[A-Za-z0-9_.:+-]+[^\]]*)\]"
)

# Standard TeX conditionals (explicitly excludes math `\iff`!)
_TEX_IF_OPEN_RE = re.compile(
    r"\\if(?:true|false|x|num|dim|odd|vmode|hmode|mmode|inner|cat|void|hbox|vbox|"
    r"eof|case|defined|csname|pdf|xetex|luatex|@[A-Za-z@]+)?(?![A-Za-z])"
)
_TEX_IF_TOKEN_RE = re.compile(
    r"(?P<ifopen>\\if(?:true|false|x|num|dim|odd|vmode|hmode|mmode|inner|cat|void|"
    r"hbox|vbox|eof|case|defined|csname|pdf|xetex|luatex|@[A-Za-z@]+)?(?![A-Za-z]))"
    r"|(?P<else>\\else(?![A-Za-z]))"
    r"|(?P<fi>\\fi(?![A-Za-z]))"
)
_COMMENT_ENV_RE = re.compile(
    r"\\begin\{comment\}.*?\\end\{comment\}",
    re.DOTALL,
)


# ---------------------------------------------------------------------------
# Balanced Group & Comment-Masking Primitives
# ---------------------------------------------------------------------------

def read_brace_group(text: str, open_idx: int) -> tuple[str | None, int]:
    """Read a balanced `{...}` group starting at `open_idx`; return (inner, next_idx)."""
    if open_idx >= len(text) or text[open_idx] != "{":
        return None, open_idx
    depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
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


def read_bracket_group(text: str, open_idx: int) -> tuple[str | None, int]:
    """Read a balanced `[...]` group starting at `open_idx` (respecting `{...}` nesting)."""
    if open_idx >= len(text) or text[open_idx] != "[":
        return None, open_idx
    brace_depth = 0
    bracket_depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
        elif brace_depth == 0:
            if ch == "[":
                bracket_depth += 1
            elif ch == "]":
                bracket_depth -= 1
                if bracket_depth == 0:
                    return text[open_idx + 1 : i], i + 1
        i += 1
    return None, open_idx


def _mask_span_preserve_newlines(chars: list[str], start: int, end: int) -> None:
    for idx in range(start, end):
        if chars[idx] != "\n":
            chars[idx] = " "


def _find_unescaped_percent(line: str) -> int:
    """Return index of first unescaped `%` on a line (respecting backslash parity), or -1."""
    i = 0
    n = len(line)
    while i < n:
        if line[i] == "%":
            bs = 0
            j = i - 1
            while j >= 0 and line[j] == "\\":
                bs += 1
                j -= 1
            if bs % 2 == 0:
                return i
        i += 1
    return -1


def mask_tex_comments(tex: str) -> tuple[str, list[tuple[int, int]]]:
    """Mask `%` comments, `\\begin{comment}...\\end{comment}`, and `\\iffalse...\\fi`.

    Returns `(masked_text, dead_block_spans)` where `len(masked_text) == len(tex)` so every
    character offset in `masked_text` maps 1-to-1 to the original `tex`. `dead_block_spans`
    lists non-overlapping `(start, end)` intervals for `\\begin{comment}` and `\\iffalse` dead
    code blocks (so Pandoc pre-rewrites can delete them cleanly).
    """
    chars = list(tex)
    n = len(chars)

    # 1. Mask unescaped `%` line comments (preserving `\n`)
    pos = 0
    while pos < n:
        nl = tex.find("\n", pos)
        line_end = n if nl == -1 else nl
        line = tex[pos:line_end]
        pct = _find_unescaped_percent(line)
        if pct != -1:
            _mask_span_preserve_newlines(chars, pos + pct, line_end)
        pos = line_end + 1 if nl != -1 else n

    masked = "".join(chars)
    dead_spans: list[tuple[int, int]] = []

    # 2. Mask `\begin{comment}...\end{comment}` blocks (on already %-masked text)
    for m in _COMMENT_ENV_RE.finditer(masked):
        _mask_span_preserve_newlines(chars, m.start(), m.end())
        dead_spans.append((m.start(), m.end()))

    masked = "".join(chars)

    # 3. Mask balanced `\iffalse...\fi` blocks (respecting nested `\if...\fi` and top-level `\else`)
    iffalse_re = re.compile(r"\\iffalse(?![A-Za-z])")
    search_pos = 0
    while True:
        m = iffalse_re.search(masked, search_pos)
        if not m:
            break
        start = m.start()
        depth = 1
        else_end: int | None = None
        fi_start: int | None = None
        fi_end: int | None = None
        scan_pos = m.end()
        for tm in _TEX_IF_TOKEN_RE.finditer(masked, scan_pos):
            if tm.group("ifopen"):
                depth += 1
            elif tm.group("else"):
                if depth == 1 and else_end is None:
                    else_end = tm.end()
            elif tm.group("fi"):
                depth -= 1
                if depth == 0:
                    fi_start = tm.start()
                    fi_end = tm.end()
                    break
        if fi_end is None:
            # Unclosed \iffalse: mask only to end of text to avoid runaway partial parse
            _mask_span_preserve_newlines(chars, start, n)
            dead_spans.append((start, n))
            break
        if else_end is not None and fi_start is not None:
            # Active \else branch: mask \iffalse...\else and the closing \fi
            _mask_span_preserve_newlines(chars, start, else_end)
            _mask_span_preserve_newlines(chars, fi_start, fi_end)
            dead_spans.append((start, else_end))
            dead_spans.append((fi_start, fi_end))
            search_pos = else_end
        else:
            _mask_span_preserve_newlines(chars, start, fi_end)
            dead_spans.append((start, fi_end))
            search_pos = fi_end
        masked = "".join(chars)

    dead_spans.sort()
    return "".join(chars), dead_spans


def strip_tex_comments(tex: str) -> str:
    """Strip `%` comments (backslash-parity aware), `\\begin{comment}`, and `\\iffalse...\\fi`."""
    masked, _ = mask_tex_comments(tex)
    return "\n".join(ln.rstrip() for ln in masked.splitlines())


# ---------------------------------------------------------------------------
# BibTeX / .bbl / .aux Parsers
# ---------------------------------------------------------------------------

def _clean_bibtex_value(raw: str) -> str:
    s = raw.strip()
    s = re.sub(r"\\['\"`^~=.uvHcdbkt]\{?([A-Za-z])\}?", r"\1", s)
    s = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", s)
    s = s.replace("{", "").replace("}", "").replace("~", " ")
    return " ".join(s.split()).strip()


def _extract_author_surname(author_str: str) -> str:
    cleaned = _clean_bibtex_value(author_str)
    if not cleaned:
        return ""
    if "," in cleaned:
        return cleaned.split(",", 1)[0].strip()
    parts = cleaned.split()
    if len(parts) == 1:
        return parts[0]
    particles = {"de", "del", "della", "der", "di", "du", "la", "le", "van", "von", "zu", "ter"}
    idx = len(parts) - 1
    while idx > 0 and parts[idx - 1].lower() in particles:
        idx -= 1
    return " ".join(parts[idx:])


def _split_bibtex_authors(raw_authors: str) -> list[str]:
    authors: list[str] = []
    buf: list[str] = []
    depth = 0
    i = 0
    n = len(raw_authors)
    while i < n:
        ch = raw_authors[i]
        if ch == "{":
            depth += 1
            buf.append(ch)
            i += 1
        elif ch == "}":
            depth = max(0, depth - 1)
            buf.append(ch)
            i += 1
        elif depth == 0 and re.match(r"\s+and\s+", raw_authors[i:], re.IGNORECASE):
            m = re.match(r"\s+and\s+", raw_authors[i:], re.IGNORECASE)
            assert m is not None
            authors.append("".join(buf).strip())
            buf = []
            i += m.end()
        else:
            buf.append(ch)
            i += 1
    if buf:
        authors.append("".join(buf).strip())
    return [a for a in authors if a]


def _parse_bib_fields(body: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    i = 0
    n = len(body)
    while i < n:
        while i < n and (body[i].isspace() or body[i] == ","):
            i += 1
        if i >= n:
            break
        m_key = re.match(r"([A-Za-z][A-Za-z0-9_-]*)\s*=\s*", body[i:])
        if not m_key:
            nxt = body.find(",", i)
            if nxt == -1:
                break
            i = nxt + 1
            continue
        fkey = m_key.group(1).lower()
        i += m_key.end()
        if i >= n:
            break
        if body[i] == "{":
            val, next_i = read_brace_group(body, i)
            if val is None:
                break
            fields[fkey] = val
            i = next_i
        elif body[i] == '"':
            j = i + 1
            depth = 0
            while j < n:
                ch = body[j]
                if ch == "\\" and j + 1 < n:
                    j += 2
                    continue
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth = max(0, depth - 1)
                elif ch == '"' and depth == 0:
                    break
                j += 1
            fields[fkey] = body[i + 1 : j]
            i = j + 1
        else:
            j = i
            while j < n and body[j] not in ",\r\n}":
                j += 1
            fields[fkey] = body[i:j].strip()
            i = j
    return fields


def parse_bib_file(bib_path: Path) -> dict[str, str]:
    """Parse a BibTeX `.bib` file into deterministic author-year labels."""
    if not bib_path.is_file():
        return {}
    text = bib_path.read_text(encoding="utf-8", errors="ignore")
    citations: dict[str, str] = {}
    n = len(text)
    i = 0
    entry_re = re.compile(r"@([A-Za-z]+)\s*([{(])")

    while i < n:
        m = entry_re.search(text, i)
        if not m:
            break
        etype = m.group(1).lower()
        open_ch = m.group(2)
        close_ch = "}" if open_ch == "{" else ")"
        start_body = m.end()

        depth = 1
        j = start_body
        while j < n and depth > 0:
            ch = text[j]
            if ch == "\\" and j + 1 < n:
                j += 2
                continue
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
            j += 1
        if depth != 0:
            break

        inner = text[start_body : j - 1]
        i = j
        if etype in ("comment", "preamble", "string"):
            continue
        comma_idx = inner.find(",")
        if comma_idx == -1:
            continue
        ckey = inner[:comma_idx].strip()
        if not ckey:
            continue

        fields = _parse_bib_fields(inner[comma_idx + 1 :])
        raw_people = fields.get("author") or fields.get("editor") or ""
        surnames = [
            sn for sn in (_extract_author_surname(a) for a in _split_bibtex_authors(raw_people))
            if sn
        ]
        m_year = re.search(r"\b(\d{4})\b", fields.get("year") or "")
        year_str = m_year.group(1) if m_year else ""

        if len(surnames) == 1:
            who = surnames[0]
        elif len(surnames) == 2:
            who = f"{surnames[0]}-{surnames[1]}"
        elif len(surnames) >= 3:
            who = f"{surnames[0]} et al."
        else:
            who = ""

        if who and year_str:
            citations[ckey] = f"{who} {year_str}"
        elif who:
            citations[ckey] = who
        else:
            citations[ckey] = ckey

    return citations


def discover_bib_files(main_tex: Path, tex_text: str, explicit_bib: Path | None) -> list[Path]:
    """Locate `.bib` files from explicit `--bib`, `\\bibliography`/`\\addbibresource`, or sibling dir."""
    if explicit_bib is not None:
        return [explicit_bib] if explicit_bib.is_file() else []

    uncommented = strip_tex_comments(tex_text)
    found: list[Path] = []
    seen: set[Path] = set()

    def _add(cand: Path) -> None:
        if cand.is_file():
            res = cand.resolve()
            if res not in seen:
                seen.add(res)
                found.append(res)

    for m in re.finditer(r"\\bibliography\s*\{([^}]+)\}", uncommented):
        for raw_name in m.group(1).split(","):
            name = raw_name.strip()
            if not name:
                continue
            p = main_tex.parent / name
            if p.suffix.lower() != ".bib":
                p = p.with_suffix(".bib")
            _add(p)

    for m in re.finditer(r"\\addbibresource\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}", uncommented):
        name = m.group(1).strip()
        if not name:
            continue
        p = main_tex.parent / name
        if p.suffix.lower() != ".bib" and not p.is_file():
            p = p.with_suffix(".bib")
        _add(p)

    if found:
        return found

    same_stem = main_tex.with_suffix(".bib")
    if same_stem.is_file():
        _add(same_stem)
    else:
        for cand in sorted(main_tex.parent.glob("*.bib")):
            _add(cand)
    return found


def discover_single_companion(
    main_tex: Path,
    suffix: str,
    explicit_path: Path | None,
) -> Path | None:
    if explicit_path is not None:
        return explicit_path if explicit_path.is_file() else None
    same_stem = main_tex.with_suffix(suffix)
    if same_stem.is_file():
        return same_stem
    siblings = sorted(main_tex.parent.glob(f"*{suffix}"))
    if len(siblings) == 1:
        return siblings[0]
    return None


def parse_aux_file(aux_path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Extract exact label->number and citekey->label maps from a LaTeX `.aux` file."""
    labels: dict[str, str] = {}
    citations: dict[str, str] = {}
    if not aux_path.is_file():
        return labels, citations
    text = aux_path.read_text(encoding="utf-8", errors="ignore")

    for m in re.finditer(r"\\newlabel\{([^}]+)\}", text):
        key = m.group(1).strip()
        pos = m.end()
        outer, _ = read_brace_group(text, pos)
        if outer is None:
            continue
        num, _ = read_brace_group(outer.lstrip(), 0)
        if num is not None:
            clean_num = num.strip()
            if clean_num:
                labels[key] = clean_num

    for m in re.finditer(r"\\bibcite\{([^}]+)\}", text):
        key = m.group(1).strip()
        lbl, _ = read_brace_group(text, m.end())
        if lbl is not None:
            clean_lbl = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", lbl).strip()
            if clean_lbl:
                citations[key] = clean_lbl

    return labels, citations


def _clean_bibitem_opt_label(opt: str) -> str:
    clean_opt = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", opt)
    clean_opt = clean_opt.replace("{", "").replace("}", "").strip()
    return clean_opt


def parse_bibitems(text: str) -> dict[str, str]:
    """Extract citekey->label from active `\\bibitem[opt]{key}` or sequential `\\bibitem{key}`.

    Strips `%` comments, `\\begin{comment}...\\end{comment}`, and `\\iffalse...\\fi` first so
    commented-out `\\bibitem` lines never shift citation numbers.
    """
    masked, _ = mask_tex_comments(text)
    citations: dict[str, str] = {}
    counter = 0
    i = 0
    n = len(masked)
    bib_re = re.compile(r"\\bibitem(?![A-Za-z])")
    while i < n:
        m = bib_re.search(masked, i)
        if not m:
            break
        pos = m.end()
        while pos < n and masked[pos].isspace():
            pos += 1
        opt: str | None = None
        if pos < n and masked[pos] == "[":
            opt, pos = read_bracket_group(masked, pos)
            while pos < n and masked[pos].isspace():
                pos += 1
        if pos < n and masked[pos] == "{":
            key_raw, next_pos = read_brace_group(masked, pos)
            if key_raw is not None:
                counter += 1
                key = key_raw.strip()
                if key:
                    if opt is not None and opt.strip():
                        citations[key] = _clean_bibitem_opt_label(opt) or str(counter)
                    else:
                        citations[key] = str(counter)
                i = next_pos
                continue
        i = m.end()
    return citations


# ---------------------------------------------------------------------------
# Optional Opt-In Sandboxed LaTeX .aux Compiler (Option B Layer)
# ---------------------------------------------------------------------------

def compile_tex_for_aux(
    main_tex: Path,
    scratch_dir: Path,
    *,
    timeout_sec: int = 30,
) -> tuple[Path | None, str]:
    """Opt-in sandboxed `pdflatex` pass to produce exact `.aux` ground truth.

    Runs strictly with `-no-shell-escape -interaction=nonstopmode -halt-on-error`,
    `stdin=subprocess.DEVNULL`, output isolated to `scratch_dir/aux_compile/`, and
    MiKTeX auto-installer disabled when MiKTeX is detected. Never writes to `main_tex.parent`.
    Returns `(aux_path_or_none, status_message)`.
    """
    engine = shutil.which("pdflatex") or shutil.which("lualatex") or shutil.which("xelatex")
    if not engine:
        return None, "compile_aux_skipped: no pdflatex/lualatex/xelatex found in PATH"

    aux_dir = (scratch_dir / "aux_compile").resolve()
    aux_dir.mkdir(parents=True, exist_ok=True)
    aux_path = aux_dir / f"{main_tex.stem}.aux"

    cmd = [
        engine,
        "-no-shell-escape",
        "-interaction=nonstopmode",
        "-halt-on-error",
        f"-output-directory={aux_dir}",
    ]
    if "miktex" in engine.lower():
        cmd.append("--disable-installer")
    # Draft mode avoids PDF output overhead on pdflatex/lualatex
    if Path(engine).stem.lower() in ("pdflatex", "lualatex"):
        cmd.append("-draftmode")
    cmd.append(str(main_tex))

    for pass_num in (1, 2):
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(main_tex.parent),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return None, f"compile_aux_timeout: {Path(engine).name} exceeded {timeout_sec}s on pass {pass_num}"
        except OSError as exc:
            return None, f"compile_aux_error: failed to launch {Path(engine).name} ({exc})"

        if proc.returncode != 0:
            snippet = (proc.stderr or proc.stdout or "").strip().splitlines()
            tail = snippet[-1][:180] if snippet else f"exit={proc.returncode}"
            return None, f"compile_aux_failed (pass {pass_num}, exit={proc.returncode}): {tail}"
        if not aux_path.is_file():
            return None, f"compile_aux_no_output: {Path(engine).name} produced no .aux file"

    aux_labels, aux_cites = parse_aux_file(aux_path)
    if not aux_labels and not aux_cites:
        return None, "compile_aux_empty: compiled .aux contained no \\newlabel or \\bibcite entries"
    return aux_path, f"compile_aux_ok ({Path(engine).name}, labels={len(aux_labels)}, cites={len(aux_cites)})"


# ---------------------------------------------------------------------------
# Brace-Aware & Environment-Aware Align/Gather Row Splitter
# ---------------------------------------------------------------------------

def _is_row_spacing_bracket(env_body: str, open_bracket_idx: int) -> int | None:
    """If `env_body[open_bracket_idx]` starts a valid `\\\\[dim]` spacing arg, return end index."""
    if open_bracket_idx >= len(env_body) or env_body[open_bracket_idx] != "[":
        return None
    end_br = env_body.find("]", open_bracket_idx + 1)
    if end_br == -1:
        return None
    inner = env_body[open_bracket_idx + 1 : end_br]
    if "\n" in inner or len(inner) > 32:
        return None
    if re.search(r"\\(?:begin|end|nonumber|notag|label|tag)(?![A-Za-z])", inner):
        return None
    return end_br + 1


def split_top_level_align_row_spans(env_body: str) -> list[tuple[int, int]]:
    """Split a multi-line equation body on top-level `\\\\`, tracking both envs and `{...}` braces.

    Returns `(start, end)` character offsets into `env_body` so `\\\\` inside `\\substack{... \\\\ ...}`,
    `\\text{...}`, or nested `\\begin{...}...\\end{...}` never splits an `align`/`gather` row.
    """
    spans: list[tuple[int, int]] = []
    env_depth = 0
    brace_depth = 0
    row_start = 0
    i = 0
    n = len(env_body)

    while i < n:
        ch = env_body[i]
        if ch == "\\":
            if env_body.startswith(r"\begin{", i):
                env_depth += 1
                i += 7
                continue
            if env_body.startswith(r"\end{", i):
                env_depth = max(0, env_depth - 1)
                i += 5
                continue
            if env_depth == 0 and brace_depth == 0 and env_body.startswith(r"\\", i):
                j = i + 2
                if j < n and env_body[j] == "*":
                    j += 1
                if j < n and env_body[j] == "[":
                    sp_end = _is_row_spacing_bracket(env_body, j)
                    if sp_end is not None:
                        j = sp_end
                spans.append((row_start, j))
                row_start = j
                i = j
                continue
            # Skip escaped single char like `\{`, `\}`, `\%`, `\\` inside nested scopes
            if i + 1 < n and not env_body[i + 1].isalpha():
                i += 2
                continue
            i += 1
            continue

        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
        i += 1

    if row_start < n or not spans:
        spans.append((row_start, n))
    return spans


def split_top_level_align_rows(env_body: str) -> list[str]:
    """Split a multi-line equation body on top-level `\\\\`, ignoring nested envs and `{...}`."""
    return [env_body[s:e] for s, e in split_top_level_align_row_spans(env_body)]


def _extract_intertext_stripped(row: str) -> str:
    out = row
    for cmd in (r"\shortintertext", r"\intertext"):
        idx = out.find(cmd)
        while idx != -1:
            brace_pos = out.find("{", idx + len(cmd))
            if brace_pos == -1:
                break
            _, end_pos = read_brace_group(out, brace_pos)
            if end_pos == brace_pos:
                break
            out = out[:idx] + out[end_pos:]
            idx = out.find(cmd)
    return out


# ---------------------------------------------------------------------------
# Preamble Counter Declarations & Unified Document Walker (Option A Core)
# ---------------------------------------------------------------------------

@dataclass
class TheoremDecl:
    env: str
    title: str
    is_starred: bool
    shared_counter: str | None = None
    parent_counter: str | None = None
    decl_start: int = 0
    decl_end: int = 0


@dataclass
class HeadingRewrite:
    title_inner_start: int
    number_str: str


@dataclass
class TheoremRewrite:
    open_end: int
    opt_start: int | None
    opt_end: int | None
    opt_text: str | None
    number_str: str


@dataclass
class EquationRowTag:
    row_start: int
    row_end: int
    tag_str: str
    has_label: bool


@dataclass
class EquationRewrite:
    env_name: str
    inner_start: int
    inner_end: int
    row_tags: list[EquationRowTag]


@dataclass
class SubtableSlice:
    start: int
    end: int
    body_start: int
    body_end: int
    letter: str


@dataclass
class TableSubtableRewrite:
    start: int
    end: int
    table_num: str
    outer_caption: str | None
    subtables: list[SubtableSlice]


@dataclass
class BibRewrite:
    env_open_start: int
    env_open_end: int
    env_close_start: int
    env_close_end: int
    has_preceding_refs_heading: bool
    items: list[tuple[int, int, str, str]]  # (cmd_start, cmd_end, key, fallback_label)


@dataclass
class TexDocumentAnalysis:
    labels: dict[str, str] = field(default_factory=dict)
    unresolved_labels: list[str] = field(default_factory=list)
    bib_citations: dict[str, str] = field(default_factory=dict)
    dead_block_spans: list[tuple[int, int]] = field(default_factory=list)
    preamble_thm_rewrites: list[TheoremDecl] = field(default_factory=list)
    heading_rewrites: list[HeadingRewrite] = field(default_factory=list)
    theorem_rewrites: list[TheoremRewrite] = field(default_factory=list)
    equation_rewrites: list[EquationRewrite] = field(default_factory=list)
    table_rewrites: list[TableSubtableRewrite] = field(default_factory=list)
    bib_rewrites: list[BibRewrite] = field(default_factory=list)


def _skip_ws(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos].isspace():
        pos += 1
    return pos


def _parse_preamble(
    masked: str,
    orig: str,
    preamble_end: int,
) -> tuple[dict[str, TheoremDecl], dict[str, str], dict[str, int]]:
    """Parse `\\newtheorem`, `\\numberwithin`, `\\@addtoreset`, and preamble `\\setcounter`."""
    thm_decls: dict[str, TheoremDecl] = {}
    parent_of: dict[str, str] = {}
    initial_counters: dict[str, int] = {}

    # 1. \newtheorem[*]{env}[shared]{Title}[parent]
    nt_re = re.compile(r"\\newtheorem(?P<star>\*?)(?![A-Za-z])")
    pos = 0
    n = len(masked)
    while pos < n:
        m = nt_re.search(masked, pos)
        if not m:
            break
        decl_start = m.start()
        starred = bool(m.group("star"))
        cur = _skip_ws(masked, m.end())
        env_raw, cur = read_brace_group(masked, cur)
        if env_raw is None:
            pos = m.end()
            continue
        env_name = env_raw.strip()
        cur = _skip_ws(masked, cur)

        shared: str | None = None
        if not starred and cur < n and masked[cur] == "[":
            shared_raw, cur = read_bracket_group(masked, cur)
            if shared_raw is not None:
                shared = shared_raw.strip()
            cur = _skip_ws(masked, cur)

        title_open = cur
        title_raw, cur = read_brace_group(masked, cur)
        if title_raw is None:
            pos = m.end()
            continue
        # Extract original (unmasked) title text for Pandoc rewrite
        orig_title_raw, _ = read_brace_group(orig, title_open)
        title_str = (orig_title_raw if orig_title_raw is not None else title_raw).strip()

        parent: str | None = None
        after_title = _skip_ws(masked, cur)
        if not starred and shared is None and after_title < n and masked[after_title] == "[":
            parent_raw, next_cur = read_bracket_group(masked, after_title)
            if parent_raw is not None:
                parent = parent_raw.strip()
                cur = next_cur

        decl = TheoremDecl(
            env=env_name,
            title=title_str,
            is_starred=starred,
            shared_counter=shared,
            parent_counter=parent,
            decl_start=decl_start,
            decl_end=cur,
        )
        thm_decls[env_name] = decl
        if parent:
            parent_of[env_name] = parent
        pos = cur

    # 2. \numberwithin{counter}{parent} and \@addtoreset{counter}{parent}
    nw_re = re.compile(r"\\(?:numberwithin|@addtoreset)\s*\{([^}]+)\}\s*\{([^}]+)\}")
    for m in nw_re.finditer(masked):
        cnt = m.group(1).strip()
        par = m.group(2).strip()
        if cnt and par:
            parent_of[cnt] = par

    # 3. Preamble \setcounter / \addtocounter (before \begin{document})
    sc_re = re.compile(r"\\(setcounter|addtocounter)\s*\{([^}]+)\}\s*\{([+-]?\d+)\}")
    for m in sc_re.finditer(masked[:preamble_end]):
        op, cnt, val_str = m.group(1), m.group(2).strip(), m.group(3)
        val = int(val_str)
        if op == "setcounter":
            initial_counters[cnt] = val
        else:
            initial_counters[cnt] = initial_counters.get(cnt, 0) + val

    return thm_decls, parent_of, initial_counters


def _find_matching_end_env(masked: str, env_name: str, search_start: int) -> tuple[int, int] | None:
    """Find matching `\\end{env_name}` starting at `search_start`, respecting nested same-name envs."""
    pat = re.compile(
        rf"\\(?P<kind>begin|end)\{{{re.escape(env_name)}\}}"
    )
    depth = 1
    for m in pat.finditer(masked, search_start):
        if m.group("kind") == "begin":
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                return m.start(), m.end()
    return None


def _extract_top_level_labels(masked_slice: str) -> list[str]:
    """Return `\\label{...}` keys in `masked_slice` that are NOT inside nested `\\begin...\\end`."""
    labels: list[str] = []
    depth = 0
    pat = re.compile(
        r"\\begin\{[^}]+\}|\\end\{[^}]+\}|\\label\{([^}]+)\}"
    )
    for m in pat.finditer(masked_slice):
        tok = m.group(0)
        if tok.startswith(r"\begin{"):
            depth += 1
        elif tok.startswith(r"\end{"):
            depth = max(0, depth - 1)
        elif depth == 0 and m.group(1) is not None:
            key = m.group(1).strip()
            if key:
                labels.append(key)
    return labels


def _parse_trailing_int(num_str: str) -> int | None:
    m = re.search(r"(\d+)\s*$", num_str)
    return int(m.group(1)) if m else None


def _format_alpha(n: int, *, upper: bool = True) -> str:
    if 1 <= n <= 26:
        base = ord("A") if upper else ord("a")
        return chr(base + n - 1)
    return str(n)


def analyze_tex_document(
    tex_text: str,
    *,
    aux_labels: dict[str, str] | None = None,
) -> TexDocumentAnalysis:
    """Walk comment-masked LaTeX once to compute all labels, counters, and rewrite plans."""
    masked, dead_spans = mask_tex_comments(tex_text)
    doc_match = re.search(r"\\begin\{document\}", masked)
    body_start = doc_match.end() if doc_match else 0
    end_doc_match = re.search(r"\\end\{document\}", masked[body_start:])
    body_end = body_start + end_doc_match.start() if end_doc_match else len(masked)

    thm_decls, parent_of, initial_counters = _parse_preamble(masked, tex_text, body_start)

    # Resolve root counter group for every theorem env (e.g. lemma -> theorem)
    def _root_group(env: str) -> str:
        seen: set[str] = set()
        cur = env
        while cur in thm_decls and thm_decls[cur].shared_counter:
            nxt = thm_decls[cur].shared_counter
            assert nxt is not None
            if nxt in seen:
                break
            seen.add(cur)
            cur = nxt
        return cur

    # Build parent->children reset map
    children_of: dict[str, list[str]] = {
        "chapter": ["section", "subsection", "subsubsection"],
        "section": ["subsection", "subsubsection"],
        "subsection": ["subsubsection"],
        "subsubsection": [],
    }
    for cnt, par in parent_of.items():
        grp = _root_group(cnt) if cnt in thm_decls else cnt
        children_of.setdefault(par, [])
        if grp not in children_of[par]:
            children_of[par].append(grp)

    counters: dict[str, int] = {
        "chapter": 0,
        "section": 0,
        "subsection": 0,
        "subsubsection": 0,
        "equation": 0,
        "table": 0,
        "figure": 0,
    }
    for env, decl in thm_decls.items():
        if not decl.is_starred:
            counters.setdefault(_root_group(env), 0)
    for k, v in initial_counters.items():
        grp = _root_group(k) if k in thm_decls else k
        counters[grp] = v

    in_appendix = False
    subeq_active = False
    subeq_parent_str = ""
    subeq_num = 0
    aux_map = aux_labels or {}

    def _reset_descendants(parent_cnt: str) -> None:
        stack = list(children_of.get(parent_cnt, []))
        visited: set[str] = set()
        while stack:
            child = stack.pop()
            if child in visited:
                continue
            visited.add(child)
            counters[child] = 0
            stack.extend(children_of.get(child, []))

    def _fmt_counter(cnt: str) -> str:
        val = counters.get(cnt, 0)
        if cnt == "chapter":
            return _format_alpha(val, upper=True) if in_appendix else str(val)
        if cnt == "section":
            sec_s = _format_alpha(val, upper=True) if in_appendix else str(val)
            if counters.get("chapter", 0) > 0:
                return f"{_fmt_counter('chapter')}.{sec_s}"
            return sec_s
        if cnt == "subsection":
            return f"{_fmt_counter('section')}.{val}"
        if cnt == "subsubsection":
            return f"{_fmt_counter('subsection')}.{val}"
        par = parent_of.get(cnt)
        if par and counters.get(par, 0) > 0:
            return f"{_fmt_counter(par)}.{val}"
        return str(val)

    def _sync_counter_from_aux(cnt: str, aux_num: str) -> None:
        parsed = _parse_trailing_int(aux_num)
        if parsed is not None:
            counters[cnt] = parsed

    analysis = TexDocumentAnalysis(
        dead_block_spans=dead_spans,
        preamble_thm_rewrites=[
            d for d in thm_decls.values() if not d.is_starred
        ],
    )
    labels = analysis.labels

    # Build unified body token regex
    numbered_thm_envs = sorted(
        (e for e, d in thm_decls.items() if not d.is_starred),
        key=len,
        reverse=True,
    )
    eq_alt = "|".join(NUMBERED_EQ_ENVS)
    thm_alt = "|".join(re.escape(e) for e in numbered_thm_envs)
    thm_branch = rf"|\\begin\{{(?P<thm>{thm_alt})\}}" if thm_alt else ""

    token_re = re.compile(
        r"(?P<appendix>\\appendix(?![A-Za-z]))"
        r"|\\(?P<cntop>setcounter|addtocounter)\s*\{(?P<cntname>[^}]+)\}\s*\{(?P<cntval>[+-]?\d+)\}"
        r"|\\(?P<sec>chapter|section|subsection|subsubsection)(?P<star>\*?)(?![A-Za-z])"
        r"|\\begin\{(?P<subeq_open>subequations)\}"
        r"|\\end\{(?P<subeq_close>subequations)\}"
        rf"|\\begin\{{(?P<eq>{eq_alt})\}}"
        r"|\\begin\{(?P<float>table|figure)\}"
        r"|\\begin\{(?P<bib>thebibliography)\}"
        + thm_branch
    )

    pos = body_start
    while pos < body_end:
        m = token_re.search(masked, pos, body_end)
        if not m:
            break

        # 1. \appendix
        if m.group("appendix"):
            in_appendix = True
            counters["section"] = 0
            _reset_descendants("section")
            pos = m.end()
            continue

        # 2. \setcounter / \addtocounter
        if m.group("cntop"):
            op = m.group("cntop")
            raw_cnt = m.group("cntname").strip()
            val = int(m.group("cntval"))
            grp = _root_group(raw_cnt) if raw_cnt in thm_decls else raw_cnt
            if op == "setcounter":
                counters[grp] = val
            else:
                counters[grp] = counters.get(grp, 0) + val
            pos = m.end()
            continue

        # 3. \chapter / \section / \subsection / \subsubsection
        if m.group("sec"):
            kind = m.group("sec")
            starred = bool(m.group("star"))
            cur = _skip_ws(masked, m.end())
            if cur < body_end and masked[cur] == "[":
                _, cur = read_bracket_group(masked, cur)
                cur = _skip_ws(masked, cur)
            if cur >= body_end or masked[cur] != "{":
                pos = m.end()
                continue
            title_open = cur
            title_inner, after_title = read_brace_group(masked, title_open)
            if title_inner is None:
                pos = m.end()
                continue
            if not starred:
                counters[kind] = counters.get(kind, 0) + 1
                _reset_descendants(kind)
                sec_num_str = _fmt_counter(kind)

                # Collect \label inside {Title} AND immediately after {Title}
                sec_labels: list[str] = [
                    ml.group(1).strip()
                    for ml in re.finditer(r"\\label\{([^}]+)\}", title_inner)
                    if ml.group(1).strip()
                ]
                after_ws = _skip_ws(masked, after_title)
                m_post_lbl = re.match(r"\\label\{([^}]+)\}", masked[after_ws : min(body_end, after_ws + 160)])
                if m_post_lbl:
                    lbl_k = m_post_lbl.group(1).strip()
                    if lbl_k:
                        sec_labels.append(lbl_k)

                for lbl_k in sec_labels:
                    if lbl_k in aux_map:
                        sec_num_str = aux_map[lbl_k]
                        _sync_counter_from_aux(kind, sec_num_str)
                        break
                for lbl_k in sec_labels:
                    labels[lbl_k] = aux_map.get(lbl_k, sec_num_str)

                analysis.heading_rewrites.append(
                    HeadingRewrite(
                        title_inner_start=title_open + 1,
                        number_str=sec_num_str,
                    )
                )
            pos = after_title
            continue

        # 4. \begin{subequations} / \end{subequations}
        if m.group("subeq_open"):
            counters["equation"] = counters.get("equation", 0) + 1
            subeq_parent_str = _fmt_counter("equation")
            subeq_active = True
            subeq_num = 0
            after_ws = _skip_ws(masked, m.end())
            m_lbl = re.match(r"\\label\{([^}]+)\}", masked[after_ws : min(body_end, after_ws + 160)])
            if m_lbl:
                lbl_k = m_lbl.group(1).strip()
                if lbl_k:
                    if lbl_k in aux_map:
                        subeq_parent_str = aux_map[lbl_k]
                        _sync_counter_from_aux("equation", subeq_parent_str)
                    labels[lbl_k] = aux_map.get(lbl_k, subeq_parent_str)
            pos = m.end()
            continue

        if m.group("subeq_close"):
            subeq_active = False
            pos = m.end()
            continue

        # 5. Numbered equation environments
        if m.group("eq"):
            env = m.group("eq")
            inner_start = m.end()
            if env == "alignat":
                # Skip mandatory `{cols}` argument of \begin{alignat}{N}
                cur = _skip_ws(masked, inner_start)
                if cur < body_end and masked[cur] == "{":
                    _, inner_start = read_brace_group(masked, cur)
            end_pair = _find_matching_end_env(masked, env, inner_start)
            if end_pair is None:
                pos = m.end()
                continue
            inner_end, env_close_end = end_pair
            masked_body = masked[inner_start:inner_end]

            def _next_eq_num() -> str:
                nonlocal subeq_num
                if subeq_active:
                    subeq_num += 1
                    return f"{subeq_parent_str}{_format_alpha(subeq_num, upper=False)}"
                counters["equation"] = counters.get("equation", 0) + 1
                return _fmt_counter("equation")

            row_tags: list[EquationRowTag] = []
            if env in SINGLELINE_EQ_ENVS:
                has_notag = bool(re.search(r"\\(?:nonumber|notag)(?![A-Za-z])", masked_body))
                m_tag = re.search(r"\\tag\*?\{([^}]+)\}", masked_body)
                row_lbls = [ml.group(1).strip() for ml in re.finditer(r"\\label\{([^}]+)\}", masked_body)]
                if m_tag:
                    num_str = m_tag.group(1).strip()
                    for lbl_k in row_lbls:
                        labels[lbl_k] = aux_map.get(lbl_k, num_str)
                elif not has_notag:
                    num_str = _next_eq_num()
                    for lbl_k in row_lbls:
                        if lbl_k in aux_map:
                            num_str = aux_map[lbl_k]
                            if not subeq_active:
                                _sync_counter_from_aux("equation", num_str)
                            break
                    for lbl_k in row_lbls:
                        labels[lbl_k] = aux_map.get(lbl_k, num_str)
                    row_tags.append(
                        EquationRowTag(
                            row_start=0,
                            row_end=len(masked_body),
                            tag_str=num_str,
                            has_label=bool(row_lbls),
                        )
                    )
            else:
                row_spans = split_top_level_align_row_spans(masked_body)
                for rs, re_idx in row_spans:
                    row_masked = masked_body[rs:re_idx]
                    math_part = _extract_intertext_stripped(row_masked)
                    cleaned_row = re.sub(r"\\\\\*?(?:\[[^\]]*\])?", "", math_part).strip()
                    if not cleaned_row:
                        continue
                    has_notag = bool(re.search(r"\\(?:nonumber|notag)(?![A-Za-z])", math_part))
                    m_tag = re.search(r"\\tag\*?\{([^}]+)\}", math_part)
                    row_lbls = [ml.group(1).strip() for ml in re.finditer(r"\\label\{([^}]+)\}", math_part)]
                    if m_tag:
                        num_str = m_tag.group(1).strip()
                        for lbl_k in row_lbls:
                            labels[lbl_k] = aux_map.get(lbl_k, num_str)
                    elif not has_notag:
                        num_str = _next_eq_num()
                        for lbl_k in row_lbls:
                            if lbl_k in aux_map:
                                num_str = aux_map[lbl_k]
                                if not subeq_active:
                                    _sync_counter_from_aux("equation", num_str)
                                break
                        for lbl_k in row_lbls:
                            labels[lbl_k] = aux_map.get(lbl_k, num_str)
                        row_tags.append(
                            EquationRowTag(
                                row_start=rs,
                                row_end=re_idx,
                                tag_str=num_str,
                                has_label=bool(row_lbls),
                            )
                        )

            if row_tags:
                analysis.equation_rewrites.append(
                    EquationRewrite(
                        env_name=env,
                        inner_start=inner_start,
                        inner_end=inner_end,
                        row_tags=row_tags,
                    )
                )
            pos = env_close_end
            continue

        # 6. \begin{table} / \begin{figure} (including subtable / subfigure)
        if m.group("float"):
            flt = m.group("float")
            sub_env = "subtable" if flt == "table" else "subfigure"
            end_pair = _find_matching_end_env(masked, flt, m.end())
            if end_pair is None:
                pos = m.end()
                continue
            flt_inner_end, flt_close_end = end_pair
            flt_masked = masked[m.end() : flt_inner_end]
            flt_base = m.end()

            # Locate any nested subtable / subfigure blocks inside this float
            sub_slices: list[SubtableSlice] = []
            sub_open_re = re.compile(rf"\\begin\{{{sub_env}\}}")
            s_pos = 0
            sub_idx = 0
            while True:
                sm = sub_open_re.search(flt_masked, s_pos)
                if not sm:
                    break
                sub_end_pair = _find_matching_end_env(flt_masked, sub_env, sm.end())
                if sub_end_pair is None:
                    break
                sub_idx += 1
                sub_inner_end, sub_close_end = sub_end_pair
                # Skip optional [pos] and required {width} args after \begin{subtable}
                b_cur = _skip_ws(flt_masked, sm.end())
                if b_cur < sub_inner_end and flt_masked[b_cur] == "[":
                    _, b_cur = read_bracket_group(flt_masked, b_cur)
                    b_cur = _skip_ws(flt_masked, b_cur)
                if b_cur < sub_inner_end and flt_masked[b_cur] == "{":
                    _, b_cur = read_brace_group(flt_masked, b_cur)
                sub_slices.append(
                    SubtableSlice(
                        start=flt_base + sm.start(),
                        end=flt_base + sub_close_end,
                        body_start=flt_base + b_cur,
                        body_end=flt_base + sub_inner_end,
                        letter=_format_alpha(sub_idx, upper=False),
                    )
                )
                s_pos = sub_close_end

            # Extract outer text (excluding subtable/subfigure regions)
            outer_parts: list[str] = []
            cursor = flt_base
            for sl in sub_slices:
                outer_parts.append(masked[cursor : sl.start])
                cursor = sl.end
            outer_parts.append(masked[cursor:flt_inner_end])
            outer_masked = "".join(outer_parts)

            has_outer_caption = bool(re.search(r"\\caption(?![A-Za-z])", outer_masked))
            outer_lbls = [
                ml.group(1).strip()
                for ml in re.finditer(r"\\label\{([^}]+)\}", outer_masked)
                if ml.group(1).strip()
            ]
            if has_outer_caption or outer_lbls or sub_slices:
                counters[flt] = counters.get(flt, 0) + 1
                flt_num = _fmt_counter(flt)
                for lbl_k in outer_lbls:
                    if lbl_k in aux_map:
                        flt_num = aux_map[lbl_k]
                        _sync_counter_from_aux(flt, flt_num)
                        break
                for lbl_k in outer_lbls:
                    labels[lbl_k] = aux_map.get(lbl_k, flt_num)

                # Subtable/subfigure labels map to `<flt_num><letter>`
                for sl in sub_slices:
                    sub_m = masked[sl.body_start : sl.body_end]
                    for ml in re.finditer(r"\\label\{([^}]+)\}", sub_m):
                        sk = ml.group(1).strip()
                        if sk:
                            labels[sk] = aux_map.get(sk, f"{flt_num}{sl.letter}")

                # Record rewrite for tables containing subtables (Pandoc clobbers sibling captions)
                if flt == "table" and sub_slices:
                    outer_cap_text: str | None = None
                    # Find outer \caption{...} in original text outside subtables
                    cap_re = re.compile(r"\\caption(?![A-Za-z])")
                    scan_start = flt_base
                    for seg_start, seg_end in (
                        [(flt_base, sub_slices[0].start)]
                        + [(sub_slices[idx].end, sub_slices[idx + 1].start) for idx in range(len(sub_slices) - 1)]
                        + [(sub_slices[-1].end, flt_inner_end)]
                    ):
                        cm = cap_re.search(masked, seg_start, seg_end)
                        if cm:
                            cc = _skip_ws(masked, cm.end())
                            if cc < seg_end and masked[cc] == "[":
                                _, cc = read_bracket_group(masked, cc)
                                cc = _skip_ws(masked, cc)
                            if cc < seg_end and masked[cc] == "{":
                                cap_orig, _ = read_brace_group(tex_text, cc)
                                if cap_orig is not None:
                                    # Strip any \label{...} inside the outer caption
                                    outer_cap_text = re.sub(r"\\label\{[^}]*\}", "", cap_orig).strip()
                                    break
                        scan_start = seg_end
                    _ = scan_start
                    analysis.table_rewrites.append(
                        TableSubtableRewrite(
                            start=m.start(),
                            end=flt_close_end,
                            table_num=flt_num,
                            outer_caption=outer_cap_text,
                            subtables=sub_slices,
                        )
                    )

            pos = flt_close_end
            continue

        # 7. \begin{thebibliography}{width} ... \end{thebibliography}
        if m.group("bib"):
            env_open_start = m.start()
            cur = _skip_ws(masked, m.end())
            env_open_end = m.end()
            if cur < body_end and masked[cur] == "{":
                _, env_open_end = read_brace_group(masked, cur)
            end_pair = _find_matching_end_env(masked, "thebibliography", env_open_end)
            if end_pair is None:
                pos = m.end()
                continue
            env_close_start, env_close_end = end_pair

            # Check if a References heading already precedes \begin{thebibliography}
            lookback = masked[max(body_start, env_open_start - 160) : env_open_start]
            has_refs_heading = bool(
                re.search(r"\\(?:section|subsection)\*?\{[^}]*(?:reference|bibliograph)", lookback, re.IGNORECASE)
            )

            bib_items: list[tuple[int, int, str, str]] = []
            bib_re = re.compile(r"\\bibitem(?![A-Za-z])")
            b_pos = env_open_end
            b_counter = 0
            while b_pos < env_close_start:
                bm = bib_re.search(masked, b_pos, env_close_start)
                if not bm:
                    break
                b_cur = _skip_ws(masked, bm.end())
                opt_lbl: str | None = None
                if b_cur < env_close_start and masked[b_cur] == "[":
                    opt_raw, b_cur = read_bracket_group(masked, b_cur)
                    if opt_raw is not None:
                        opt_lbl = opt_raw
                    b_cur = _skip_ws(masked, b_cur)
                if b_cur < env_close_start and masked[b_cur] == "{":
                    key_raw, next_b = read_brace_group(masked, b_cur)
                    if key_raw is not None:
                        b_counter += 1
                        key = key_raw.strip()
                        if opt_lbl is not None and opt_lbl.strip():
                            lbl_val = _clean_bibitem_opt_label(opt_lbl) or str(b_counter)
                        else:
                            lbl_val = str(b_counter)
                        if key:
                            analysis.bib_citations[key] = lbl_val
                        bib_items.append((bm.start(), next_b, key, lbl_val))
                        b_pos = next_b
                        continue
                b_pos = bm.end()

            analysis.bib_rewrites.append(
                BibRewrite(
                    env_open_start=env_open_start,
                    env_open_end=env_open_end,
                    env_close_start=env_close_start,
                    env_close_end=env_close_end,
                    has_preceding_refs_heading=has_refs_heading,
                    items=bib_items,
                )
            )
            pos = env_close_end
            continue

        # 8. Declared numbered theorem environments
        if thm_alt and m.group("thm"):
            thm_env = m.group("thm")
            grp = _root_group(thm_env)
            counters[grp] = counters.get(grp, 0) + 1
            thm_num_str = _fmt_counter(grp)

            open_end = m.end()
            cur = _skip_ws(masked, open_end)
            opt_start: int | None = None
            opt_end: int | None = None
            opt_text: str | None = None
            if cur < body_end and masked[cur] == "[":
                opt_m, next_cur = read_bracket_group(masked, cur)
                if opt_m is not None:
                    opt_orig, _ = read_bracket_group(tex_text, cur)
                    opt_start = cur
                    opt_end = next_cur
                    opt_text = opt_orig if opt_orig is not None else opt_m
                    cur = next_cur

            # Scan depth-0 \label{...} inside the theorem (never steals inner equation/list labels)
            end_pair = _find_matching_end_env(masked, thm_env, cur)
            thm_inner_end = end_pair[0] if end_pair else min(body_end, cur + 300)
            thm_lbls = _extract_top_level_labels(masked[cur:thm_inner_end])
            for lbl_k in thm_lbls:
                if lbl_k in aux_map:
                    thm_num_str = aux_map[lbl_k]
                    _sync_counter_from_aux(grp, thm_num_str)
                    break
            for lbl_k in thm_lbls:
                labels[lbl_k] = aux_map.get(lbl_k, thm_num_str)

            analysis.theorem_rewrites.append(
                TheoremRewrite(
                    open_end=open_end,
                    opt_start=opt_start,
                    opt_end=opt_end,
                    opt_text=opt_text,
                    number_str=thm_num_str,
                )
            )
            # Advance ONLY past \begin{thm}[opt] so inner equations/tables are still visited!
            pos = cur
            continue

        pos = m.end()

    # Merge any remaining aux_labels not encountered in the body walk (e.g., from \input files)
    for k, v in aux_map.items():
        labels.setdefault(k, v)

    all_body_labels = [
        ml.group(1).strip()
        for ml in re.finditer(r"\\label\{([^}]+)\}", masked[body_start:body_end])
        if ml.group(1).strip()
    ]
    analysis.unresolved_labels = [lbl for lbl in dict.fromkeys(all_body_labels) if lbl not in labels]
    return analysis


def infer_tex_labels_from_source(tex_text: str) -> tuple[dict[str, str], list[str]]:
    """Deterministically infer section, equation, declared theorem, and float labels from `.tex`."""
    analysis = analyze_tex_document(tex_text)
    return analysis.labels, analysis.unresolved_labels


# ---------------------------------------------------------------------------
# Reference Map Builder
# ---------------------------------------------------------------------------

def build_tex_ref_map(
    main_tex: Path,
    citekey: str,
    *,
    aux_path: Path | None = None,
    bbl_path: Path | None = None,
    bib_path: Path | None = None,
    compile_aux: bool = False,
    scratch_dir: Path | None = None,
) -> tuple[TexRefMap, TexDocumentAnalysis, list[str]]:
    """Build deterministic global label & citation map plus document rewrite analysis."""
    warnings: list[str] = []
    resolved_aux = discover_single_companion(main_tex, ".aux", aux_path)
    resolved_bbl = discover_single_companion(main_tex, ".bbl", bbl_path)
    tex_text = main_tex.read_text(encoding="utf-8", errors="ignore")

    compiled_aux = False
    if resolved_aux is None and compile_aux:
        aux_scratch = scratch_dir if scratch_dir is not None else (main_tex.parent / ".math2md_aux_tmp")
        cand_aux, status_msg = compile_tex_for_aux(main_tex, aux_scratch)
        if cand_aux is not None:
            resolved_aux = cand_aux
            compiled_aux = True
        else:
            warnings.append(status_msg)

    aux_labels, aux_cites = parse_aux_file(resolved_aux) if resolved_aux else ({}, {})
    analysis = analyze_tex_document(tex_text, aux_labels=aux_labels if aux_labels else None)

    labels = dict(analysis.labels)
    unresolved_labels = list(analysis.unresolved_labels)
    ref_map_source: Literal["aux_exact", "tex_inferred", "none"] = "none"
    if aux_labels:
        ref_map_source = "aux_exact"
    elif labels:
        ref_map_source = "tex_inferred"

    if compiled_aux:
        warnings.append(f"aux_compiled: used pdflatex-compiled .aux ({resolved_aux.name})")

    citations: dict[str, str] = {}
    bib_source: Literal["aux_exact", "bbl", "bib", "tex_thebibliography", "none"] = "none"
    if aux_cites and not (bbl_path is not None and aux_path is None):
        citations = aux_cites
        bib_source = "aux_exact"
    elif resolved_bbl is not None and resolved_bbl.is_file():
        bbl_cites = parse_bibitems(resolved_bbl.read_text(encoding="utf-8", errors="ignore"))
        if bbl_cites:
            citations = bbl_cites
            bib_source = "bbl"
    if not citations and bib_path is None and analysis.bib_citations:
        citations = dict(analysis.bib_citations)
        bib_source = "tex_thebibliography"
    if not citations:
        bib_files = discover_bib_files(main_tex, tex_text, bib_path)
        merged_bib: dict[str, str] = {}
        for bf in bib_files:
            for k, v in parse_bib_file(bf).items():
                merged_bib.setdefault(k, v)
        if merged_bib:
            citations = merged_bib
            bib_source = "bib"
    if not citations and analysis.bib_citations:
        citations = dict(analysis.bib_citations)
        bib_source = "tex_thebibliography"

    ref_map = TexRefMap(
        citekey=citekey,
        main_tex=str(main_tex),
        ref_map_source=ref_map_source,
        bib_source=bib_source,
        generated_at=utc_now_iso(),
        pipeline_version=PIPELINE_VERSION,
        labels=labels,
        citations=citations,
        unresolved_labels=unresolved_labels,
    )
    return ref_map, analysis, warnings


# ---------------------------------------------------------------------------
# Pandoc-Safe TeX Pre-Rewriter & Post-Processor
# ---------------------------------------------------------------------------

@dataclass
class RewritePlaceholders:
    sec: dict[int, str] = field(default_factory=dict)
    thm: dict[int, str] = field(default_factory=dict)
    bib: dict[int, str] = field(default_factory=dict)


def _insert_tag_safely(prefix: str, tag_str: str) -> str:
    """Append `\\tag{tag_str}` to `prefix` without placing it inside a trailing `%` comment."""
    stripped = prefix.rstrip()
    trailing = prefix[len(stripped) :]
    last_nl = stripped.rfind("\n")
    last_line = stripped[last_nl + 1 :]
    if _find_unescaped_percent(last_line) != -1:
        return f"{stripped}\n\\tag{{{tag_str}}}{trailing}"
    return f"{stripped} \\tag{{{tag_str}}}{trailing}"


def _rewrite_equation_segment(seg: str, tag_str: str, has_label: bool, is_multiline: bool) -> str:
    """Inject `\\tag{tag_str}` into an equation or multi-line row (labeled or unlabeled)."""
    if re.search(r"\\tag\*?\{", seg):
        return seg
    if has_label:
        tagged = False

        def _lbl_sub(lm: re.Match[str]) -> str:
            nonlocal tagged
            if not tagged:
                tagged = True
                return f"\\tag{{{tag_str}}}"
            return ""

        return re.sub(r"\\label\{[^}]+\}", _lbl_sub, seg)

    # Unlabeled numbered equation/row: insert \tag{tag_str} right before trailing \\ (or end of segment)
    if is_multiline:
        m_br = re.search(r"(\\\\\*?(?:\[[^\]]*\])?\s*)$", seg)
        if m_br:
            prefix = seg[: m_br.start()]
            suffix = m_br.group(1)
            return f"{_insert_tag_safely(prefix, tag_str)} {suffix}"
    # Single-line equation or final row without trailing \\
    return _insert_tag_safely(seg, tag_str)


def _rewrite_subtable_block(
    orig_tex: str,
    tbl: TableSubtableRewrite,
) -> str:
    """Hoist outer caption & isolate each `subtable` into its own `table` so Pandoc keeps distinct captions."""
    parts: list[str] = []
    if tbl.outer_caption:
        parts.append(f"\\par\\noindent\\textbf{{Table {tbl.table_num}:}} {tbl.outer_caption}\\par")
    else:
        parts.append(f"\\par\\noindent\\textbf{{Table {tbl.table_num}.}}\\par")

    cap_re = re.compile(r"\\caption(?![A-Za-z])")
    for sl in tbl.subtables:
        body = orig_tex[sl.body_start : sl.body_end]
        # Remove \label{...} inside subtable (already resolved in Phase 2)
        body = re.sub(r"\\label\{[^}]*\}", "", body)
        # Prefix inner \caption{...} with `(a) `, `(b) `, ...
        cm = cap_re.search(body)
        if cm:
            cur = _skip_ws(body, cm.end())
            if cur < len(body) and body[cur] == "[":
                _, cur = read_bracket_group(body, cur)
                cur = _skip_ws(body, cur)
            if cur < len(body) and body[cur] == "{":
                body = body[: cur + 1] + f"({sl.letter}) " + body[cur + 1 :]
        else:
            body = body.rstrip() + f"\n\\caption{{({sl.letter})}}\n"
        parts.append(f"\\begin{{table}}[ht]\n{body.strip()}\n\\end{{table}}")

    return "\n\n".join(parts)


def rewrite_tex_for_pandoc(
    tex_text: str,
    ref_map: TexRefMap,
    analysis: TexDocumentAnalysis | None = None,
) -> tuple[str, RewritePlaceholders]:
    """Rewrite a temporary copy of `.tex` for Pandoc (never alters original `.tex`).

    Phase 1: Apply non-overlapping structural edits (delete dead comment blocks, convert
      numbered `\\newtheorem` to `\\newtheorem*`, insert heading/theorem/bib placeholders,
      inject `\\tag{...}` on all numbered equations/rows, isolate `subtable` floats).
    Phase 2: Resolve `\\eqref{k}` -> `(num)` and `\\ref{k}` -> `num` outside `%` comments.
    """
    if analysis is None:
        analysis = analyze_tex_document(tex_text, aux_labels=ref_map.labels or None)

    placeholders = RewritePlaceholders()
    edits: list[tuple[int, int, str]] = []

    # 1. Delete dead `\begin{comment}` and `\iffalse` blocks
    for s, e in analysis.dead_block_spans:
        edits.append((s, e, ""))

    # 2. Convert numbered `\newtheorem{env}...` to `\newtheorem*{env}{Title}` so Pandoc keeps
    #    div classes (`::: theorem`) without injecting wrong global theorem numbers
    for decl in analysis.preamble_thm_rewrites:
        edits.append((decl.decl_start, decl.decl_end, f"\\newtheorem*{{{decl.env}}}{{{decl.title}}}"))

    # 3. Prefix unstarred section/subsection/subsubsection titles with placeholder
    for idx, hw in enumerate(analysis.heading_rewrites):
        placeholders.sec[idx] = hw.number_str
        edits.append((hw.title_inner_start, hw.title_inner_start, f"QQM2MSEC{idx}QQ "))

    # 4. Inject theorem number placeholder into `\begin{<thm>}[opt]`
    for idx, tw in enumerate(analysis.theorem_rewrites):
        placeholders.thm[idx] = tw.number_str
        if tw.opt_start is not None and tw.opt_end is not None and tw.opt_text is not None:
            edits.append(
                (tw.opt_start, tw.opt_end, f"[QQM2MTHM{idx}QQQQM2MOPTQQ{tw.opt_text}]")
            )
        else:
            edits.append((tw.open_end, tw.open_end, f"[QQM2MTHM{idx}QQ]"))

    # 5. Inject `\tag{...}` on all numbered equations & multi-line rows (labeled and unlabeled)
    for eqw in analysis.equation_rewrites:
        orig_inner = tex_text[eqw.inner_start : eqw.inner_end]
        is_multi = eqw.env_name in MULTILINE_EQ_ENVS
        buf: list[str] = []
        cursor = 0
        for rt in eqw.row_tags:
            buf.append(orig_inner[cursor : rt.row_start])
            seg = orig_inner[rt.row_start : rt.row_end]
            buf.append(_rewrite_equation_segment(seg, rt.tag_str, rt.has_label, is_multi))
            cursor = rt.row_end
        buf.append(orig_inner[cursor:])
        edits.append((eqw.inner_start, eqw.inner_end, "".join(buf)))

    # 6. Isolate `subtable` blocks inside `table` floats
    for tbl in analysis.table_rewrites:
        edits.append((tbl.start, tbl.end, _rewrite_subtable_block(tex_text, tbl)))

    # 7. Normalize `thebibliography` (strip width arg `99`, add heading if needed, prefix active `\bibitem`s)
    bib_idx = 0
    for bw in analysis.bib_rewrites:
        open_rep = "\n\n" if bw.has_preceding_refs_heading else "\n\n\\section*{References}\n\n"
        edits.append((bw.env_open_start, bw.env_open_end, open_rep))
        for cmd_s, cmd_e, bkey, fallback_lbl in bw.items:
            lbl = ref_map.citations.get(bkey, fallback_lbl) if bkey else fallback_lbl
            placeholders.bib[bib_idx] = lbl
            edits.append((cmd_s, cmd_e, f"\n\nQQM2MBIB{bib_idx}QQ "))
            bib_idx += 1
        edits.append((bw.env_close_start, bw.env_close_end, "\n"))

    # Filter out any edit strictly nested inside an earlier wider block edit (e.g. dead block or subtable)
    # Sort ascending by (start, -end) so wider blocks come first
    edits.sort(key=lambda item: (item[0], -item[1]))
    non_overlapping: list[tuple[int, int, str]] = []
    last_end = -1
    for s, e, rep in edits:
        if s < last_end:
            continue
        non_overlapping.append((s, e, rep))
        last_end = e

    # Apply Phase 1 edits in reverse order
    out_parts: list[str] = []
    cursor = 0
    for s, e, rep in non_overlapping:
        out_parts.append(tex_text[cursor:s])
        out_parts.append(rep)
        cursor = e
    out_parts.append(tex_text[cursor:])
    phase1 = "".join(out_parts)

    # Phase 2: Replace resolved `\eqref{k}` and `\ref{k}` outside `%` comments (in document body)
    labels = ref_map.labels
    if not labels:
        return phase1, placeholders

    doc_match = re.search(r"\\begin\{document\}", phase1)
    preamble = phase1[: doc_match.end()] if doc_match else ""
    body = phase1[doc_match.end() :] if doc_match else phase1

    def _rewrite_refs_line(line: str) -> str:
        pct = _find_unescaped_percent(line)
        code = line if pct == -1 else line[:pct]
        comment = "" if pct == -1 else line[pct:]
        code = re.sub(
            r"\\eqref\{([^}]+)\}",
            lambda m: f"({labels[m.group(1).strip()]})"
            if m.group(1).strip() in labels
            else m.group(0),
            code,
        )
        code = re.sub(
            r"\\ref\{([^}]+)\}",
            lambda m: labels[m.group(1).strip()]
            if m.group(1).strip() in labels
            else m.group(0),
            code,
        )
        return code + comment

    rewritten_body = "\n".join(_rewrite_refs_line(ln) for ln in body.splitlines())
    if body.endswith("\n") and not rewritten_body.endswith("\n"):
        rewritten_body += "\n"
    return preamble + rewritten_body, placeholders


def postprocess_pandoc_markdown(
    md_text: str,
    ref_map: TexRefMap,
    placeholders: RewritePlaceholders | None = None,
) -> str:
    """Resolve placeholders, Pandoc citation brackets `[@Key ...]`, and residual ref-links."""
    labels = ref_map.labels
    citations = ref_map.citations

    # 1. Restore integer-indexed placeholders cleanly
    if placeholders is not None:
        if placeholders.sec:
            md_text = re.sub(
                r"QQM2MSEC(\d+)QQ\s?",
                lambda m: f"{placeholders.sec[int(m.group(1))]}. "
                if int(m.group(1)) in placeholders.sec
                else m.group(0),
                md_text,
            )

        if placeholders.thm:
            # With optional attribution: `**Theorem** (QQM2MTHM0QQQQM2MOPTQQTitle)` -> `**Theorem 1.1** (Title)`
            md_text = re.sub(
                r"(\*{1,2})([^\n*]+?)\1\s*\(QQM2MTHM(\d+)QQQQM2MOPTQQ",
                lambda m: f"{m.group(1)}{m.group(2)} {placeholders.thm[int(m.group(3))]}{m.group(1)} ("
                if int(m.group(3)) in placeholders.thm
                else m.group(0),
                md_text,
            )
            # Without optional attribution: `**Theorem** (QQM2MTHM0QQ)` -> `**Theorem 1.1**`
            md_text = re.sub(
                r"(\*{1,2})([^\n*]+?)\1\s*\(QQM2MTHM(\d+)QQ\)",
                lambda m: f"{m.group(1)}{m.group(2)} {placeholders.thm[int(m.group(3))]}{m.group(1)}"
                if int(m.group(3)) in placeholders.thm
                else m.group(0),
                md_text,
            )
            # Variant where Pandoc bolds/italicizes across parens: `**Theorem (QQM2MTHM0QQ)**`
            md_text = re.sub(
                r"(\*{1,2})([^\n*]+?)\s*\(QQM2MTHM(\d+)QQ\)\1",
                lambda m: f"{m.group(1)}{m.group(2)} {placeholders.thm[int(m.group(3))]}{m.group(1)}"
                if int(m.group(3)) in placeholders.thm
                else m.group(0),
                md_text,
            )
            # Fallback so no placeholder ever leaks verbatim
            md_text = re.sub(
                r"QQM2MTHM(\d+)QQQQM2MOPTQQ",
                lambda m: f"{placeholders.thm[int(m.group(1))]} "
                if int(m.group(1)) in placeholders.thm
                else "",
                md_text,
            )
            md_text = re.sub(
                r"QQM2MTHM(\d+)QQ",
                lambda m: placeholders.thm[int(m.group(1))]
                if int(m.group(1)) in placeholders.thm
                else "",
                md_text,
            )

        if placeholders.bib:
            md_text = re.sub(
                r"QQM2MBIB(\d+)QQ\s?",
                lambda m: f"[{placeholders.bib[int(m.group(1))]}] "
                if int(m.group(1)) in placeholders.bib
                else m.group(0),
                md_text,
            )

    # 2. Clean Pandoc cross-ref links: [\[key\]](#key){reference-type="eqref" reference="key"}
    def _clean_ref_link(m: re.Match[str]) -> str:
        inner_txt = m.group(1).strip()
        target_key = m.group(2).strip()
        ref_type = (m.group(3) or "").strip().lower()
        if target_key in labels:
            num = labels[target_key]
            return f"({num})" if ref_type == "eqref" else num
        # Only fall back to Pandoc's inner number if target_key is unmapped
        if inner_txt != target_key and re.fullmatch(r"[A-Za-z0-9.]+", inner_txt):
            return f"({inner_txt})" if ref_type == "eqref" else inner_txt
        return f"({target_key})" if ref_type == "eqref" else f"[{target_key}]"

    md_text = _PANDOC_REF_LINK_RE.sub(_clean_ref_link, md_text)

    # 3. Resolve Pandoc citeproc brackets [@Key], [@Key1; @Key2], [@Key Theorem 2]
    def _resolve_cite_group(m: re.Match[str]) -> str:
        inner = m.group(1)
        entries = [e.strip() for e in inner.split(";")]
        resolved_entries: list[str] = []
        for entry in entries:
            me = re.match(r"^([^@]*?)@([A-Za-z0-9_.:+-]+)(.*)$", entry)
            if not me:
                return m.group(0)
            prefix = me.group(1).strip()
            ckey = me.group(2)
            note = me.group(3).strip()
            if prefix and not re.search(
                r"(?:^|\s)(?:see|cf\.?|e\.g\.?,?|compare|also)\s*$", prefix, re.IGNORECASE
            ):
                return m.group(0)
            lbl = citations.get(ckey, ckey)
            if note:
                sep = "" if note.startswith((",", ";", ".", ":")) else ", "
                body_part = f"{lbl}{sep}{note}"
            else:
                body_part = lbl
            resolved_entries.append(f"{prefix} {body_part}".strip() if prefix else body_part)
        return "[" + "; ".join(resolved_entries) + "]"

    md_text = _PANDOC_CITE_BRACKET_RE.sub(_resolve_cite_group, md_text)

    return md_text
