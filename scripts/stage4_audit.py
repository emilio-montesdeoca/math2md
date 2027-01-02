"""Stage 4: Deterministic CI Sanity Gate & Budgeted QA Risk Scorer.

Validates a reconstructed Stage 3 Markdown paper against the math2md Output
Contract, checks for silent truncation/corruption against Stage 1 raw output
(when provided), scores formulas into CRITICAL / HIGH / MEDIUM risk tiers,
packs a primary human-QA queue up to a configurable time budget (default 30 min),
and explicitly warns if additional mid-to-high risk flags remain in overflow.

Usage (from repository root):
    python -m scripts.stage4_audit work/paper/stage3_clean.md \
        --raw work/paper/stage1_raw.md \
        --manifest work/paper/manifest.json \
        --out work/paper/qa_queue.json \
        --qa-budget-min 30
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import sys
from typing import Any

from math2md.contracts import (
    AuditReport,
    DEFAULT_QA_BUDGET_MINUTES,
    QABudgetReport,
    QARiskItem,
    RISK_ESTIMATED_MINUTES,
    RISK_PRIORITY,
    RiskLevel,
    read_json,
    sha256_file,
    sha256_text,
    utc_now_iso,
    write_json,
)

# --- Compiled Patterns -------------------------------------------------------

PAGE_ANCHOR_RE = re.compile(r"<!--\s*p\.\s*(\d+)\s*-->")
SPLIT_DISPLAY_RE = re.compile(r"<!--\s*split-display:\s*([^>]+?)\s*-->")
FLAG_RE = re.compile(r"\[(ILLEGIBLE|UNCERTAIN|SIC)(?::\s*([^\]]*))?\]")
TAG_RE = re.compile(r"\\tag\{([^}]+)\}")
THEOREM_RE = re.compile(
    r"^>\s*\*\*(Theorem|Lemma|Proposition|Corollary|Definition)\s+([A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*'?)\*\*",
    re.MULTILINE,
)
ENV_TOKEN_RE = re.compile(r"\\(begin|end)\{([A-Za-z0-9*]+)\}")
FRAKTUR_RE = re.compile(r"\\(mathfrak|mathscr|mathcal)\{([A-Za-z]+)\}")
HIGH_RISK_MATH_RE = re.compile(
    r"(\\mathfrak|\\mathscr|'\s*|\\top|\^T|\^\{\\top\}|\\overline|\\bar\b"
    r"|\^\{?\s*-|\\frac\{1\}\{2\}|2\\pi|\\pi/2|\\sqrt)"
)
STACKED_SCRIPT_RE = re.compile(r"(_\{[^}]+\}\^\{[^}]+\}|\^\{[^}]+\}_\{[^}]+\})")
UNICODE_MATH_LEAK_RE = re.compile(r"[\ufffd\U0001D400-\U0001D7FF]")
UNICODE_MINUS_RE = re.compile(r"\u2212")
# Raw Unicode math glyphs inside LaTeX math spans (Greek, letterlike, arrows, math operators, Latin-1 ops; excludes U+2212)
UNICODE_MATH_SYMBOL_RE = re.compile(
    r"[\u00AC\u00B1\u00B7\u00D7\u00F7\u0391-\u03C9\u2100-\u214F\u2190-\u2211\u2213-\u22FF]"
)
ENV_REF_RE = re.compile(
    r"\b(Theorem|Lemma|Proposition|Corollary|Definition)\s+([0-9]+(?:\.[0-9]+)+|[0-9]+)(?![.\w])"
)
EQ_REF_RE = re.compile(
    r"\b(?:Eqs?\.?|Equation|Formula)\s*\(([0-9]+(?:\.[0-9]+)*)\)",
    re.IGNORECASE,
)
EXTERNAL_CITE_AFTER_RE = re.compile(
    r"^\s+(?:of|in|from)\s+(?:\[|[A-Z][a-z]+)"
)
TEX_REF_CMD_RE = re.compile(r"\\(?:eq|page)?ref\{([^}]+)\}|\\label\{([^}]+)\}")
TEX_CUSTOM_MACRO_DEF_RE = re.compile(
    r"\\(?:(?:re)?newcommand\*?|DeclareMathOperator\*?)\s*\{\\([A-Za-z]{2,})\}"
    r"|\\(?:re)?newcommand\*?\s*\\([A-Za-z]{2,})(?![A-Za-z])"
    r"|\\(?:g|e|x)?def\s*\\([A-Za-z]{2,})(?![A-Za-z])"
)
TEX_LABEL_DEF_RE = re.compile(r"\\label\{([A-Za-z0-9_.:-]+)\}")

# Standard LaTeX/AMS/KaTeX commands authors sometimes \renewcommand; never flag as unexpanded custom macros.
_STANDARD_LATEX_MACROS = frozenset(
    {
        "Re", "Im", "epsilon", "varepsilon", "phi", "varphi", "theta", "vartheta",
        "rho", "varrho", "sigma", "varsigma", "kappa", "pi", "varpi", "subset",
        "subseteq", "supset", "supseteq", "le", "leq", "ge", "geq", "ne", "neq",
        "to", "mapsto", "implies", "iff", "bar", "overline", "hat", "widehat",
        "tilde", "widetilde", "vec", "dot", "ddot", "mathcal", "mathbb", "mathfrak",
        "mathrm", "mathbf", "mathsf", "mathtt", "mathscr", "operatorname", "text",
        "textbf", "textit", "textrm", "emph", "frac", "dfrac", "tfrac", "binom",
        "sum", "prod", "int", "iint", "iiint", "oint", "lim", "limsup", "liminf",
        "sup", "inf", "max", "min", "arg", "det", "dim", "exp", "gcd", "hom",
        "ker", "lg", "ln", "log", "Pr", "sec", "sin", "sinh", "cos", "cosh",
        "tan", "tanh", "cot", "csc", "arcsin", "arccos", "arctan", "deg", "mod",
        "bmod", "pmod", "pod", "sqrt", "left", "right", "big", "Big", "bigg",
        "Bigg", "bigl", "bigr", "Bigl", "Bigr", "biggl", "biggr", "Biggl", "Biggr",
        "quad", "qquad", "cdot", "cdots", "ldots", "dots", "vdots", "ddots",
        "times", "otimes", "oplus", "circ", "bullet", "star", "ast", "pm", "mp",
        "cap", "cup", "setminus", "mid", "parallel", "perp", "sim", "simeq",
        "approx", "cong", "equiv", "propto", "in", "notin", "ni", "forall",
        "exists", "nexists", "emptyset", "varnothing", "infty", "partial", "nabla",
        "ell", "hbar", "wp", "aleph", "angle", "triangle", "square", "blacksquare",
        "qed", "tag", "label", "ref", "eqref", "cite", "begin", "end",
        "section", "subsection", "paragraph", "title", "author", "date", "proof",
    }
)

BANNED_SUMMARIZATION_PHRASES = (
    "similarly for the remaining",
    "omitted for brevity",
    "rest of the proof is omitted",
    "remaining terms are omitted",
    "we omit the intermediate steps",
)


@dataclass
class MathBlock:
    kind: str  # "display" or "inline"
    content: str
    start_line: int
    end_line: int
    page: int | None
    in_statement: bool


# --- Parsing Helpers ---------------------------------------------------------

def _mask_escaped_chars(text: str, chars: str, repl: str) -> str:
    """Replace \\c with `repl` only when preceded by an odd number of backslashes.

    Preserves LaTeX linebreaks before delimiters (e.g. `\\\\$` or `\\\\}`).
    """
    pattern = re.compile(rf"(\\+)([{re.escape(chars)}])")

    def _sub(match: re.Match[str]) -> str:
        slashes, _ch = match.group(1), match.group(2)
        if len(slashes) % 2 == 1:
            return slashes[:-1] + repl
        return match.group(0)

    return pattern.sub(_sub, text)


def strip_frontmatter(text: str) -> tuple[str, int]:
    """Return body text and 1-based line offset after YAML frontmatter."""
    if text.startswith("---\n") or text.startswith("---\r\n"):
        lines = text.splitlines(keepends=True)
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                return "".join(lines[idx + 1 :]), idx + 1
    return text, 0


def build_line_page_map(lines: list[str], line_offset: int) -> dict[int, int | None]:
    """Map 1-based file line number -> active page number from <!-- p. X -->."""
    current_page: int | None = None
    mapping: dict[int, int | None] = {}
    for idx, line in enumerate(lines, start=1 + line_offset):
        m = PAGE_ANCHOR_RE.search(line)
        if m:
            current_page = int(m.group(1))
        mapping[idx] = current_page
    return mapping


def split_by_page(text: str) -> dict[int, str]:
    """Split markdown text into {page_num: page_body} using page anchors."""
    matches = list(PAGE_ANCHOR_RE.finditer(text))
    pages: dict[int, str] = {}
    for i, m in enumerate(matches):
        pnum = int(m.group(1))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        pages[pnum] = pages.get(pnum, "") + text[start:end]
    return pages


def parse_dotted_version(label: str) -> tuple[int, ...] | None:
    parts = label.strip().split(".")
    if all(p.isdigit() for p in parts):
        return tuple(int(p) for p in parts)
    return None


def _within_defined_range(
    ver: tuple[int, ...] | None,
    defined_versions: list[tuple[int, ...]],
) -> bool:
    """Return True if `ver` falls strictly inside the min..max range of comparable defined versions."""
    if ver is None or not defined_versions:
        return False
    comparable = [
        v for v in defined_versions
        if len(v) == len(ver) and (len(ver) == 1 or v[0] == ver[0])
    ]
    if len(comparable) < 2:
        return False
    return min(comparable) < ver < max(comparable)


def _find_bracket_spans(line: str) -> list[tuple[int, int]]:
    """Return (start, end) character spans for balanced `[...]` groups on `line` (ignoring `\\[`/`\\]`)."""
    spans: list[tuple[int, int]] = []
    open_idx: int | None = None
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "[" and open_idx is None:
            open_idx = i
        elif ch == "]" and open_idx is not None:
            spans.append((open_idx, i))
            open_idx = None
        i += 1
    return spans


def _is_inside_spans(pos: int, spans: list[tuple[int, int]]) -> bool:
    return any(s < pos < e for s, e in spans)


def check_internal_cross_references(
    lines: list[str],
    line_offset: int,
    line_pages: dict[int, int | None],
    body: str,
    defined_tags: set[str],
    manifest: dict[str, Any] | None,
) -> list[str]:
    """Return non-blocking warnings for unresolved internal theorem/equation references."""
    defined_envs: set[tuple[str, str]] = set()
    env_versions_by_kind: dict[str, list[tuple[int, ...]]] = {}
    for m in THEOREM_RE.finditer(body):
        kind = m.group(1).lower()
        lbl = m.group(2).strip().lower()
        defined_envs.add((kind, lbl))
        ver = parse_dotted_version(lbl)
        if ver is not None:
            env_versions_by_kind.setdefault(kind, []).append(ver)

    has_single_int_envs = any(lbl.isdigit() for _, lbl in defined_envs)
    normalized_tags = {t.strip().strip("()") for t in defined_tags if t.strip()}
    tag_versions = [
        v for t in normalized_tags if (v := parse_dotted_version(t)) is not None
    ]

    is_partial_extract = bool(
        manifest
        and manifest.get("total_pages")
        and len(manifest.get("selected_pages") or []) < int(manifest["total_pages"])
    )

    warnings_out: list[str] = []
    seen_unresolved: set[tuple[str, str]] = set()
    in_code_fence = False

    for rel_idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence or stripped.startswith("<!--"):
            continue

        line_no = rel_idx + 1 + line_offset
        page = line_pages.get(line_no)
        bracket_spans = _find_bracket_spans(line)

        # 1. Theorem / Lemma / Proposition / Corollary / Definition references
        for m in ENV_REF_RE.finditer(line):
            # Skip references inside square-bracket citations or epistemic tags (e.g. [Author, Theorem 2], [@Key Lemma 3])
            if _is_inside_spans(m.start(), bracket_spans):
                continue
            # Skip the formal environment header itself (e.g. `> **Theorem 1.2**`)
            prefix = line[: m.start()]
            if re.match(r"^\s*>\s*\*\*$", prefix):
                continue
            # Skip external citations (e.g. `Theorem 1 of [Ser73]`, `Lemma 2 in [1]`)
            if EXTERNAL_CITE_AFTER_RE.match(line[m.end() :]):
                continue

            kind_disp = m.group(1)
            kind = kind_disp.lower()
            lbl = m.group(2).strip()
            lbl_lower = lbl.lower()

            if lbl.isdigit() and not has_single_int_envs:
                continue
            if not any(k == kind for k, _ in defined_envs):
                continue
            if (kind, lbl_lower) in defined_envs:
                continue

            ver = parse_dotted_version(lbl)
            if is_partial_extract and not _within_defined_range(
                ver, env_versions_by_kind.get(kind, [])
            ):
                continue

            key = (kind, lbl_lower)
            if key not in seen_unresolved:
                seen_unresolved.add(key)
                warnings_out.append(
                    f"Unresolved internal reference '{kind_disp} {lbl}' on line {line_no} "
                    f"(p. {page}): no matching formal environment defined"
                )

        # 2. Explicit equation references (`Eq. (2.4)`, `Equation (1.1)`)
        if normalized_tags:
            for m in EQ_REF_RE.finditer(line):
                if _is_inside_spans(m.start(), bracket_spans):
                    continue
                if EXTERNAL_CITE_AFTER_RE.match(line[m.end() :]):
                    continue
                tag_lbl = m.group(1).strip()
                if tag_lbl in normalized_tags:
                    continue
                ver = parse_dotted_version(tag_lbl)
                if is_partial_extract and not _within_defined_range(ver, tag_versions):
                    continue
                key = ("equation", tag_lbl)
                if key not in seen_unresolved:
                    seen_unresolved.add(key)
                    warnings_out.append(
                        f"Unresolved equation reference '({tag_lbl})' on line {line_no} "
                        f"(p. {page}): no matching \\tag{{{tag_lbl}}} defined"
                    )

    return warnings_out


def extract_math_and_check_delimiters(
    lines: list[str],
    line_offset: int,
    line_pages: dict[int, int | None],
) -> tuple[list[MathBlock], list[str]]:
    """Extract display ($$) and inline ($) math blocks while verifying balance."""
    blocks: list[MathBlock] = []
    errors: list[str] = []

    in_code_fence = False
    in_display = False
    display_buf: list[str] = []
    display_start_line = 0
    display_in_statement = False

    for rel_idx, raw_line in enumerate(lines):
        line_no = rel_idx + 1 + line_offset
        stripped = raw_line.strip()

        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence:
            continue

        # Ignore HTML comments outside display math (anchors inside $$ must fail hard gate)
        if not in_display and stripped.startswith("<!--"):
            continue

        is_quote_line = stripped.startswith(">")
        # Mask odd-backslash escaped dollar signs while preserving LaTeX \\$
        scan_line = _mask_escaped_chars(raw_line, "$", "  ")

        # Handle display math fences ($$)
        if "$$" in scan_line:
            parts = scan_line.split("$$")
            if not in_display and len(parts) == 3 and parts[0].strip() in ("", ">"):
                # Single-line display math: $$ ... $$
                blocks.append(
                    MathBlock(
                        kind="display",
                        content=parts[1],
                        start_line=line_no,
                        end_line=line_no,
                        page=line_pages.get(line_no),
                        in_statement=is_quote_line,
                    )
                )
                continue

            for idx_part, part in enumerate(parts):
                if idx_part > 0:
                    if not in_display:
                        in_display = True
                        display_buf = [part]
                        display_start_line = line_no
                        display_in_statement = is_quote_line
                    else:
                        in_display = False
                        blocks.append(
                            MathBlock(
                                kind="display",
                                content="\n".join(display_buf),
                                start_line=display_start_line,
                                end_line=line_no,
                                page=line_pages.get(display_start_line),
                                in_statement=display_in_statement,
                            )
                        )
                        display_buf = []
                elif in_display:
                    display_buf.append(part)
            continue

        if in_display:
            display_buf.append(raw_line)
            continue

        # Inline $...$ check on non-display lines
        dollar_positions = [i for i, ch in enumerate(scan_line) if ch == "$"]
        if len(dollar_positions) % 2 != 0:
            errors.append(
                f"Unbalanced inline '$' delimiter on line {line_no} (p. {line_pages.get(line_no)})"
            )
        else:
            for i in range(0, len(dollar_positions), 2):
                content = scan_line[dollar_positions[i] + 1 : dollar_positions[i + 1]]
                if content.strip():
                    blocks.append(
                        MathBlock(
                            kind="inline",
                            content=content,
                            start_line=line_no,
                            end_line=line_no,
                            page=line_pages.get(line_no),
                            in_statement=is_quote_line,
                        )
                    )

    if in_display:
        errors.append(
            f"Unclosed display '$$' block starting on line {display_start_line} "
            f"(p. {line_pages.get(display_start_line)})"
        )

    return blocks, errors


def check_math_block_syntax(block: MathBlock) -> list[str]:
    """Check brace balance, \\left/\\right parity, and \\begin/\\end matching."""
    errs: list[str] = []
    # Replace escaped \{ and \} with spaces (not empty string) so \left\{m_1 does not fuse into \leftm_1
    cleaned = _mask_escaped_chars(block.content, "{}", "  ")

    # Brace balance
    depth = 0
    for ch in cleaned:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                errs.append(f"Extra '}}' in math on line {block.start_line}")
                break
    if depth > 0:
        errs.append(f"Unclosed '{{' ({depth} open) in math on line {block.start_line}")

    # \left / \right parity
    left_count = len(re.findall(r"\\left(?![A-Za-z])", cleaned))
    right_count = len(re.findall(r"\\right(?![A-Za-z])", cleaned))
    if left_count != right_count:
        errs.append(
            f"Mismatched \\left ({left_count}) vs \\right ({right_count}) on line {block.start_line}"
        )

    # \begin / \end stack
    stack: list[str] = []
    for kind, env in ENV_TOKEN_RE.findall(cleaned):
        if kind == "begin":
            stack.append(env)
        else:
            if not stack or stack[-1] != env:
                errs.append(f"Mismatched \\end{{{env}}} on line {block.start_line}")
            else:
                stack.pop()
    for unclosed in stack:
        errs.append(f"Unclosed \\begin{{{unclosed}}} on line {block.start_line}")

    return errs


# --- QA Budget Packing -------------------------------------------------------

def build_budgeted_queues(
    items: list[QARiskItem],
    budget_minutes: float,
) -> tuple[list[QARiskItem], list[QARiskItem], QABudgetReport]:
    """Pack highest-priority flags into budget_minutes; report overflow clearly."""
    ordered = sorted(
        items,
        key=lambda x: (
            RISK_PRIORITY[x.risk],
            x.page if x.page is not None else 999999,
            x.line,
        ),
    )

    primary: list[QARiskItem] = []
    overflow: list[QARiskItem] = []
    used = 0.0

    for item in ordered:
        if used + item.est_minutes <= budget_minutes + 1e-9:
            item.in_primary_budget = True
            primary.append(item)
            used += item.est_minutes
        else:
            item.in_primary_budget = False
            overflow.append(item)

    def count_by_risk(seq: list[QARiskItem]) -> dict[str, int]:
        counts = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0}
        for it in seq:
            counts[it.risk] += 1
        return counts

    sched_counts = count_by_risk(primary)
    over_counts = count_by_risk(overflow)
    overflow_minutes = round(sum(i.est_minutes for i in overflow), 1)
    has_mid_high_overflow = (
        over_counts["CRITICAL"] + over_counts["HIGH"] + over_counts["MEDIUM"]
    ) > 0

    if not overflow:
        advisory = (
            f"All {len(primary)} flagged items fit within your {budget_minutes:.0f}-min QA budget "
            f"(est. {used:.1f} min). No overflow flags remain."
        )
    else:
        advisory = (
            f"Scheduled {len(primary)} items for your {budget_minutes:.0f}-min QA session "
            f"(est. {used:.1f} min). HEADS-UP: {len(overflow)} additional mid-to-high risk flags "
            f"remain outside budget ({over_counts['CRITICAL']} CRITICAL, {over_counts['HIGH']} HIGH, "
            f"{over_counts['MEDIUM']} MEDIUM; est. +{overflow_minutes:.1f} min to review all). "
            f"Pass --include-overflow in Stage 5 if you choose to spend extra time on them."
        )

    report = QABudgetReport(
        budget_minutes=budget_minutes,
        scheduled_count=len(primary),
        scheduled_minutes=round(used, 1),
        scheduled_by_risk=sched_counts,
        overflow_count=len(overflow),
        overflow_minutes=overflow_minutes,
        overflow_by_risk=over_counts,
        has_mid_to_high_overflow=has_mid_high_overflow,
        advisory_message=advisory,
    )
    return primary, overflow, report


# --- Main Audit Engine -------------------------------------------------------

def _load_tex_source_metadata(
    manifest: dict[str, Any] | None,
    md_path: Path,
) -> tuple[set[str], set[str]]:
    """Extract custom macro names and \\label{...} keys from the original .tex source if available."""
    tex_candidates: list[Path] = []
    if manifest and manifest.get("tex_path"):
        tp = Path(str(manifest["tex_path"]))
        if tp.is_file() and tp.suffix.lower() == ".tex":
            tex_candidates.append(tp)
        elif tp.is_dir():
            tex_candidates.extend(sorted(tp.rglob("*.tex"))[:20])

    if not tex_candidates:
        s1_log_path = md_path.parent / "stage1_log.json"
        if s1_log_path.is_file():
            try:
                s1_log = read_json(s1_log_path)
                main_tex = (s1_log.get("tool_details") or {}).get("main_tex")
                if main_tex and Path(str(main_tex)).is_file():
                    tex_candidates.append(Path(str(main_tex)))
            except Exception:
                pass

    custom_macros: set[str] = set()
    tex_labels: set[str] = set()

    for tf in tex_candidates:
        try:
            raw = tf.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        # Strip %, \begin{comment}...\end{comment}, and \iffalse...\fi comments
        from math2md.tex_preprocess import strip_tex_comments

        uncommented = strip_tex_comments(raw)
        for m in TEX_CUSTOM_MACRO_DEF_RE.finditer(uncommented):
            name = m.group(1) or m.group(2) or m.group(3)
            if name and name not in _STANDARD_LATEX_MACROS:
                custom_macros.add(name)
        for m in TEX_LABEL_DEF_RE.finditer(uncommented):
            lbl = m.group(1).strip()
            # Keep non-trivial symbolic labels (at least one letter & length >= 3)
            if len(lbl) >= 3 and any(ch.isalpha() for ch in lbl):
                tex_labels.add(lbl)

    return custom_macros, tex_labels


def _find_chunk_start_line(
    md_lines: list[str],
    line_offset: int,
    chunk_path: Path,
    fallback_line: int,
) -> int:
    """Locate the 1-based line in stage3_clean.md where a Stage 3 chunk begins."""
    if not chunk_path.is_file():
        return fallback_line
    try:
        chunk_lines = chunk_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return fallback_line
    probes = [
        ln.strip()
        for ln in chunk_lines
        if ln.strip() and not ln.strip().startswith("<!--") and len(ln.strip()) >= 12
    ][:4]
    for probe in probes:
        for rel_idx, line in enumerate(md_lines):
            if probe in line:
                return rel_idx + 1 + line_offset
    return fallback_line


def find_duplicate_paragraph_blocks(
    lines: list[str],
    line_offset: int,
    *,
    min_para_chars: int = 40,
    min_window_chars: int = 300,
) -> list[tuple[int, int, int, int, str]]:
    """Detect verbatim non-overlapping multi-paragraph duplicate blocks.

    Returns list of (first_line, dup_start_line, dup_end_line, char_len, excerpt).
    """
    paras: list[tuple[int, int, str]] = []
    in_code_fence = False
    buf: list[str] = []
    buf_start: int | None = None
    buf_end: int = 0

    def _flush() -> None:
        nonlocal buf, buf_start, buf_end
        if buf and buf_start is not None:
            raw_joined = "\n".join(buf)
            no_comments = re.sub(r"<!--.*?-->", "", raw_joined, flags=re.DOTALL)
            norm = re.sub(r"\s+", " ", no_comments).strip()
            if len(norm) >= min_para_chars:
                paras.append((buf_start, buf_end, norm))
        buf = []
        buf_start = None

    for rel_idx, line in enumerate(lines):
        line_no = rel_idx + 1 + line_offset
        stripped = line.strip()
        if stripped.startswith("```"):
            _flush()
            in_code_fence = not in_code_fence
            continue
        if in_code_fence:
            continue
        if not stripped:
            _flush()
            continue
        if buf_start is None:
            buf_start = line_no
        buf_end = line_no
        buf.append(line)
    _flush()

    if len(paras) < 4:
        return []

    seen: dict[str, int] = {}
    raw_hits: list[tuple[int, int, int, int, int, str]] = []
    for i in range(len(paras) - 1):
        w_text = paras[i][2] + "\n" + paras[i + 1][2]
        if len(w_text) < min_window_chars:
            continue
        if w_text in seen:
            first_i = seen[w_text]
            if i >= first_i + 2:
                raw_hits.append(
                    (
                        first_i,
                        i,
                        paras[first_i][0],
                        paras[i][0],
                        paras[i + 1][1],
                        w_text,
                    )
                )
        else:
            seen[w_text] = i

    if not raw_hits:
        return []

    # Coalesce contiguous sliding-window hits into one report per duplicated span
    merged: list[tuple[int, int, int, int, str]] = []
    cur_first_i, cur_dup_i, cur_first_line, cur_dup_start, cur_dup_end, cur_text = raw_hits[0]
    cur_chars = len(cur_text)
    for first_i, dup_i, first_line, dup_start, dup_end, w_text in raw_hits[1:]:
        if dup_i <= cur_dup_i + 2 and first_i <= cur_first_i + 2:
            cur_first_i = first_i
            cur_dup_i = dup_i
            cur_dup_end = max(cur_dup_end, dup_end)
            cur_chars = max(cur_chars, len(w_text))
        else:
            merged.append((cur_first_line, cur_dup_start, cur_dup_end, cur_chars, cur_text[:140]))
            cur_first_i, cur_dup_i, cur_first_line, cur_dup_start, cur_dup_end, cur_text = (
                first_i,
                dup_i,
                first_line,
                dup_start,
                dup_end,
                w_text,
            )
            cur_chars = len(cur_text)
    merged.append((cur_first_line, cur_dup_start, cur_dup_end, cur_chars, cur_text[:140]))
    return merged


def run_audit_text(
    full_text: str,
    *,
    markdown_path: str = "<memory>",
    markdown_sha256: str | None = None,
    raw_path: Path | None = None,
    manifest_path: Path | None = None,
    qa_budget_min: float = DEFAULT_QA_BUDGET_MINUTES,
    work_root: Path | None = None,
) -> AuditReport:
    # Strip trailing QA_AUDIT_LOG block if re-auditing a finalized file
    body_only = re.sub(r"<!--\s*QA_AUDIT_LOG.*?-->", "", full_text, flags=re.DOTALL)
    body, line_offset = strip_frontmatter(body_only)
    lines = body.splitlines()
    line_pages = build_line_page_map(lines, line_offset)
    page_anchor_lines: dict[int, int] = {}
    for rel_idx, ln in enumerate(lines):
        m_anchor = PAGE_ANCHOR_RE.search(ln)
        if m_anchor:
            p_num = int(m_anchor.group(1))
            page_anchor_lines.setdefault(p_num, rel_idx + 1 + line_offset)

    default_body_line = line_offset + 1
    md_anchor_path = (work_root / "stage3_clean.md") if work_root is not None else Path(markdown_path)
    manifest: dict[str, Any] | None = (
        read_json(manifest_path) if (manifest_path and manifest_path.exists()) else None
    )
    is_tex_source = bool(manifest and manifest.get("origin") == "tex_source")
    tex_custom_macros, tex_labels = (
        _load_tex_source_metadata(manifest, md_anchor_path) if is_tex_source else (set(), set())
    )
    hard_errors: list[str] = []
    warnings: list[str] = []
    risk_items: list[QARiskItem] = []
    item_counter = 0

    def add_risk(
        risk: RiskLevel,
        category: str,
        page: int | None,
        line: int,
        excerpt: str,
        reason: str,
        *,
        end_line: int | None = None,
        match_text: str | None = None,
        merged_categories: list[str] | None = None,
    ) -> None:
        nonlocal item_counter
        item_counter += 1
        safe_line = line if line >= 1 else (
            page_anchor_lines.get(page, default_body_line) if page is not None else default_body_line
        )
        safe_end_line = end_line if (end_line is not None and end_line >= safe_line) else safe_line
        clean_excerpt = " ".join(excerpt.strip().split())[:140]
        risk_items.append(
            QARiskItem(
                item_id=f"QA-{item_counter:04d}",
                risk=risk,
                category=category,
                page=page,
                line=safe_line,
                excerpt=clean_excerpt,
                reason=reason,
                est_minutes=RISK_ESTIMATED_MINUTES[risk],
                end_line=safe_end_line,
                match_text=match_text,
                merged_categories=list(merged_categories or []),
            )
        )

    # 1. Page Anchor Checks
    found_pages = [int(m.group(1)) for m in PAGE_ANCHOR_RE.finditer(body)]
    if not found_pages:
        hard_errors.append("No page anchors (<!-- p. X -->) found in document.")
    else:
        for prev, curr in zip(found_pages, found_pages[1:]):
            if curr <= prev:
                hard_errors.append(
                    f"Non-monotonic or duplicate page anchor: p. {prev} followed by p. {curr}."
                )
        if manifest is not None:
            expected_pages = [int(p) for p in manifest.get("selected_pages", [])]
            missing = sorted(set(expected_pages) - set(found_pages))
            unexpected = sorted(set(found_pages) - set(expected_pages))
            if missing:
                if (
                    manifest.get("origin") == "tex_source"
                    and expected_pages
                    and found_pages[0] == expected_pages[0]
                ):
                    warnings.append(
                        "tex_source_unpaginated: TeX source does not encode physical PDF page breaks; "
                        f"anchored at p. {found_pages[0]} ({len(missing)} companion PDF page anchor(s) omitted)."
                    )
                else:
                    hard_errors.append(f"Missing expected page anchors from manifest: {missing}")
            if unexpected and expected_pages:
                hard_errors.append(
                    f"Unexpected page anchors not in manifest selected_pages: {unexpected}"
                )

    # 1b. Verbatim Multi-Paragraph Duplicate Block Guard
    dup_blocks = find_duplicate_paragraph_blocks(lines, line_offset)
    for first_line, dup_start, dup_end, char_len, excerpt in dup_blocks:
        first_page = line_pages.get(first_line)
        dup_page = line_pages.get(dup_start)
        msg = (
            f"Verbatim multi-paragraph duplicate block ({char_len} chars) at line {dup_start} "
            f"(p. {dup_page}), duplicating line {first_line} (p. {first_page})."
        )
        hard_errors.append(msg)
        add_risk(
            "CRITICAL",
            "duplicate_block",
            dup_page,
            dup_start,
            excerpt,
            msg,
            end_line=dup_end,
        )

    # 2. Math Delimiter & LaTeX Syntax Checks
    math_blocks, delim_errors = extract_math_and_check_delimiters(lines, line_offset, line_pages)
    hard_errors.extend(delim_errors)

    for block in math_blocks:
        block_match_text = block.content.strip() if block.kind == "inline" else None
        syntax_errs = check_math_block_syntax(block)
        for err in syntax_errs:
            hard_errors.append(err)
            add_risk(
                "CRITICAL",
                "latex_syntax",
                block.page,
                block.start_line,
                block.content,
                err,
                end_line=block.end_line,
                match_text=block_match_text,
            )

        # Hard error: page anchor leaked inside $$ ... $$ (breaks KaTeX)
        if block.kind == "display" and PAGE_ANCHOR_RE.search(block.content):
            msg = f"Page anchor <!-- p. X --> placed inside display math on line {block.start_line} (breaks KaTeX)"
            hard_errors.append(msg)
            add_risk(
                "CRITICAL",
                "anchor_inside_math",
                block.page,
                block.start_line,
                block.content,
                msg,
                end_line=block.end_line,
            )

        # Collect non-blocking heuristic triggers for this exact MathBlock and coalesce
        # multiple triggers on the same formula into a single QA item (highest risk wins).
        block_heuristics: list[tuple[RiskLevel, str, str]] = []

        if UNICODE_MINUS_RE.search(block.content):
            warnings.append(f"Unicode minus U+2212 inside LaTeX on line {block.start_line}")
            block_heuristics.append(
                (
                    "MEDIUM",
                    "unicode_minus",
                    "Unicode minus (U+2212) inside LaTeX math; verify '-' rendering",
                )
            )

        unicode_math_hits = UNICODE_MATH_SYMBOL_RE.findall(block.content)
        if unicode_math_hits:
            sample_chars = list(dict.fromkeys(unicode_math_hits))[:6]
            sample_desc = ", ".join(f"{ch!r} (U+{ord(ch):04X})" for ch in sample_chars)
            warnings.append(
                f"Raw Unicode math symbol(s) inside LaTeX on line {block.start_line}: {sample_desc}"
            )
            block_heuristics.append(
                (
                    "MEDIUM",
                    "unicode_math_in_latex",
                    f"Raw Unicode math glyph(s) inside LaTeX ({sample_desc}); replace with canonical ASCII LaTeX macros",
                )
            )

        if not is_tex_source:
            # Visual OCR heuristics (PDF origins only; skipped for TeX sources to avoid false-positive noise)
            non_empty_lines = [ln for ln in block.content.splitlines() if ln.strip()]
            if block.kind == "display" and len(non_empty_lines) >= 5:
                block_heuristics.append(
                    (
                        "MEDIUM",
                        "long_multiline_display",
                        f"Multi-line display ({len(non_empty_lines)} lines); verify no dropped middle line",
                    )
                )

            # High-risk symbols inside Theorem/Definition statements
            if block.in_statement and HIGH_RISK_MATH_RE.search(block.content):
                block_heuristics.append(
                    (
                        "HIGH",
                        "statement_sensitive_formula",
                        "Statement formula contains sign/prime/transpose/constant/Fraktur sensitive tokens",
                    )
                )
            elif STACKED_SCRIPT_RE.search(block.content):
                block_heuristics.append(
                    (
                        "MEDIUM",
                        "stacked_scripts",
                        "Dense stacked subscript/superscript; check glyph order against scan",
                    )
                )
        else:
            # TeX-source conversion heuristics: unexpanded custom macros and leftover \ref/\eqref/\label
            if tex_custom_macros:
                used_custom = sorted(
                    {
                        cmd
                        for cmd in re.findall(r"\\([A-Za-z]{2,})", block.content)
                        if cmd in tex_custom_macros
                    }
                )
                if used_custom:
                    macro_list = ", ".join(f"\\{m}" for m in used_custom[:5])
                    warnings.append(
                        f"Unexpanded custom TeX macro(s) {macro_list} on line {block.start_line}"
                    )
                    block_heuristics.append(
                        (
                            "HIGH",
                            "tex_unexpanded_macro",
                            f"Custom TeX macro(s) {macro_list} survived unexpanded; verify KaTeX rendering against source .tex",
                        )
                    )
            ref_hits = TEX_REF_CMD_RE.findall(block.content)
            if ref_hits:
                ref_names = [a or b for a, b in ref_hits][:4]
                block_heuristics.append(
                    (
                        "HIGH",
                        "tex_unresolved_ref",
                        f"Raw LaTeX reference/label command survived in math ({', '.join(ref_names)})",
                    )
                )

        if block_heuristics:
            ordered_h = sorted(block_heuristics, key=lambda item: RISK_PRIORITY[item[0]])
            top_risk, top_cat, _ = ordered_h[0]
            combined_reason = " | ".join(r for _, _, r in ordered_h)
            merged_cats = (
                list(dict.fromkeys(cat for _, cat, _ in ordered_h))
                if len(ordered_h) > 1
                else []
            )
            add_risk(
                top_risk,
                top_cat,
                block.page,
                block.start_line,
                block.content,
                combined_reason,
                end_line=block.end_line,
                match_text=block_match_text,
                merged_categories=merged_cats,
            )

    # 3. Explicit Epistemic Flags ([ILLEGIBLE], [UNCERTAIN], [SIC])
    flag_counts = {"ILLEGIBLE": 0, "UNCERTAIN": 0, "SIC": 0}
    for rel_idx, line in enumerate(lines):
        line_no = rel_idx + 1 + line_offset
        for m in FLAG_RE.finditer(line):
            tag = m.group(1)
            detail = (m.group(2) or "").strip()
            flag_counts[tag] += 1
            add_risk(
                "CRITICAL",
                f"flag_{tag.lower()}",
                line_pages.get(line_no),
                line_no,
                line,
                f"Explicit [{tag}] marker requires visual verification"
                + (f": {detail}" if detail else ""),
                end_line=line_no,
                match_text=m.group(0),
            )

        split_match = SPLIT_DISPLAY_RE.search(line)
        if split_match:
            add_risk(
                "MEDIUM",
                "cross_page_equation",
                line_pages.get(line_no),
                line_no,
                split_match.group(0),
                f"Reassembled cross-page display ({split_match.group(1).strip()}); verify no line was dropped",
                end_line=line_no,
                match_text=split_match.group(0),
            )
        if UNICODE_MATH_LEAK_RE.search(line):
            warnings.append(f"Raw Unicode math/replacement glyph on line {line_no}")
            add_risk(
                "HIGH",
                "unicode_glyph_leak",
                line_pages.get(line_no),
                line_no,
                line,
                "OCR replacement character or Unicode math italic leaked outside LaTeX",
                end_line=line_no,
            )

    # 3b. TeX-source prose checks (residual \ref/\eqref/\label or Pandoc-flattened literal (LabelName))
    # Grouped by unique label/token as MEDIUM so repetitive unresolved labels do not flood the 30-min QA budget.
    if is_tex_source:
        in_code_fence = False
        in_disp = False
        tex_label_re = (
            re.compile(
                r"(?:\(|\[)(" + "|".join(re.escape(lbl) for lbl in sorted(tex_labels, key=len, reverse=True)) + r")(?:\)|\])"
            )
            if tex_labels
            else None
        )
        # Map unique key -> (first_line_no, first_page, first_line_text, display_token, all_line_nos, is_raw_cmd)
        grouped_tex_refs: dict[str, tuple[int, int | None, str, str, list[int], bool]] = {}

        for rel_idx, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code_fence = not in_code_fence
                continue
            if in_code_fence or stripped.startswith("<!--"):
                continue
            dd_cnt = len(re.findall(r"(?<!\\)\$\$", line))
            if dd_cnt % 2 == 1:
                in_disp = not in_disp
                continue
            if in_disp:
                continue

            line_no = rel_idx + 1 + line_offset
            for m_ref in TEX_REF_CMD_RE.finditer(line):
                ref_tok = m_ref.group(0)
                ref_key = (m_ref.group(1) or m_ref.group(2) or ref_tok).strip()
                warnings.append(f"Unresolved LaTeX ref/label '{ref_tok}' on line {line_no}")
                if ref_key not in grouped_tex_refs:
                    grouped_tex_refs[ref_key] = (
                        line_no,
                        line_pages.get(line_no),
                        line,
                        ref_tok,
                        [line_no],
                        True,
                    )
                else:
                    grouped_tex_refs[ref_key][4].append(line_no)

            if tex_label_re is not None:
                for m_lbl in tex_label_re.finditer(line):
                    literal_ref = m_lbl.group(0)
                    lbl_key = m_lbl.group(1).strip()
                    warnings.append(
                        f"Literal TeX label '{literal_ref}' survived conversion on line {line_no}"
                    )
                    if lbl_key not in grouped_tex_refs:
                        grouped_tex_refs[lbl_key] = (
                            line_no,
                            line_pages.get(line_no),
                            line,
                            literal_ref,
                            [line_no],
                            False,
                        )
                    else:
                        grouped_tex_refs[lbl_key][4].append(line_no)

        for _key, (first_lno, first_pg, first_line, disp_tok, all_lnos, is_raw_cmd) in grouped_tex_refs.items():
            occ_count = len(all_lnos)
            sample_lines = ", ".join(str(x) for x in all_lnos[:6]) + (
                f", ... (+{occ_count - 6} more)" if occ_count > 6 else ""
            )
            occ_note = f" ({occ_count} occurrences: lines {sample_lines})" if occ_count > 1 else ""
            if is_raw_cmd:
                reason = (
                    f"Raw LaTeX command '{disp_tok}' survived conversion{occ_note}; "
                    "resolve against source .tex"
                )
            else:
                reason = (
                    f"Unresolved TeX label '{disp_tok}' survived conversion{occ_note}; "
                    "verify numbering against source .tex"
                )
            add_risk(
                "MEDIUM",
                "tex_unresolved_ref",
                first_pg,
                first_lno,
                first_line,
                reason,
                end_line=first_lno,
                match_text=disp_tok,
            )

    # 4. Monotonic Equation \tag{...} & Theorem Numbering
    tags_seen: list[tuple[str, int]] = []
    for rel_idx, line in enumerate(lines):
        line_no = rel_idx + 1 + line_offset
        for m in TAG_RE.finditer(line):
            tags_seen.append((m.group(1).strip(), line_no))

    seen_tag_set: set[str] = set()
    prev_ver: tuple[int, ...] | None = None
    for tag_str, line_no in tags_seen:
        if tag_str in seen_tag_set:
            warnings.append(f"Duplicate equation \\tag{{{tag_str}}} on line {line_no}")
            add_risk(
                "HIGH",
                "duplicate_equation_tag",
                line_pages.get(line_no),
                line_no,
                f"\\tag{{{tag_str}}}",
                "Duplicate equation tag may indicate OCR misread or duplicated chunk",
            )
        seen_tag_set.add(tag_str)
        ver = parse_dotted_version(tag_str)
        if ver and prev_ver and len(ver) == len(prev_ver) and ver[0] == prev_ver[0]:
            if ver < prev_ver:
                warnings.append(
                    f"Non-monotonic equation tag \\tag{{{tag_str}}} after {prev_ver} on line {line_no}"
                )
        if ver:
            prev_ver = ver

    # 5. Fraktur vs Bare-Latin Collision Check per Page (OCR origins only)
    pages_clean = split_by_page(body)
    if not is_tex_source:
        for pnum, ptext in pages_clean.items():
            frak_letters = {
                m.group(2)
                for m in FRAKTUR_RE.finditer(ptext)
                if m.group(1) == "mathfrak" and len(m.group(2)) == 1
            }
            for letter in sorted(frak_letters):
                bare_re = re.compile(rf"\$\s*{re.escape(letter)}(?:\s|[,.;)]|\$)")
                if bare_re.search(ptext):
                    collision_line = page_anchor_lines.get(pnum, default_body_line)
                    for rel_idx, ln in enumerate(lines):
                        lno = rel_idx + 1 + line_offset
                        if line_pages.get(lno) == pnum and bare_re.search(ln):
                            collision_line = lno
                            break
                    add_risk(
                        "MEDIUM",
                        "fraktur_collision",
                        pnum,
                        collision_line,
                        f"\\mathfrak{{{letter}}} vs bare '{letter}' on p. {pnum}",
                        f"Both \\mathfrak{{{letter}}} and bare '{letter}' appear on p. {pnum}; verify font consistency",
                    )

    # 5b. Non-Blocking Internal Cross-Reference Integrity Check
    xref_warnings = check_internal_cross_references(
        lines=lines,
        line_offset=line_offset,
        line_pages=line_pages,
        body=body,
        defined_tags=seen_tag_set,
        manifest=manifest,
    )
    warnings.extend(xref_warnings)
    if is_tex_source:
        for xw in xref_warnings:
            m_line = re.search(r"on line (\d+)", xw)
            xline = int(m_line.group(1)) if m_line else default_body_line
            m_ref_txt = re.search(r"'([^']+)'", xw)
            add_risk(
                "MEDIUM",
                "unresolved_cross_ref",
                line_pages.get(xline),
                xline,
                xw,
                xw,
                end_line=xline,
                match_text=m_ref_txt.group(1) if m_ref_txt else None,
            )

    # 5c. Stage 3 Math-Token Drift Check (TeX sources only: surface LLM normalization drift)
    if is_tex_source:
        s3_log_path = md_anchor_path.parent / "stage3_log.json"
        if s3_log_path.is_file():
            try:
                s3_log = read_json(s3_log_path)
            except Exception:
                s3_log = {}
            for ch_rec in s3_log.get("chunks") or []:
                mdiff = ch_rec.get("math_diff") or {}
                flags = list(mdiff.get("anomaly_flags") or [])
                if not flags:
                    continue
                cid = str(ch_rec.get("chunk_id") or "chunk")
                jac = float(mdiff.get("token_jaccard", 0.0))
                chunk_file = md_anchor_path.parent / "stage3_chunks" / str(ch_rec.get("clean_filename") or f"{cid}.md")
                drift_line = _find_chunk_start_line(lines, line_offset, chunk_file, default_body_line)
                drift_msg = (
                    f"Stage 3 math-token drift in {cid} (jaccard={jac:.2f}, flags={flags}); "
                    "verify LLM normalization preserved formulas verbatim against source .tex"
                )
                warnings.append(drift_msg)
                add_risk(
                    "HIGH",
                    "tex_stage3_math_drift",
                    line_pages.get(drift_line),
                    drift_line,
                    f"{cid}: jaccard={jac:.2f} {flags}",
                    drift_msg,
                    end_line=drift_line,
                )

    # 6. Stage 1 vs Stage 3 Truncation & Summarization Guard
    truncation_pages: list[int] = []
    if raw_path and raw_path.exists():
        raw_text = raw_path.read_text(encoding="utf-8")
        pages_raw = split_by_page(raw_text)
        for pnum, rtext in pages_raw.items():
            raw_len = len(re.sub(r"\s+", "", rtext))
            clean_len = len(re.sub(r"\s+", "", pages_clean.get(pnum, "")))
            if raw_len >= 400 and clean_len < 0.65 * raw_len:
                ratio = clean_len / raw_len
                truncation_pages.append(pnum)
                msg = (
                    f"Possible truncation on p. {pnum}: Stage 3 kept only {ratio:.0%} "
                    f"of Stage 1 characters ({clean_len}/{raw_len})."
                )
                hard_errors.append(msg)
                trunc_line = page_anchor_lines.get(pnum, default_body_line)
                add_risk("CRITICAL", "possible_truncation", pnum, trunc_line, msg, msg)

        lower_raw = raw_text.lower()
        lower_clean = body.lower()
        for phrase in BANNED_SUMMARIZATION_PHRASES:
            if phrase in lower_clean and phrase not in lower_raw:
                msg = f"Newly introduced summarization phrase detected: '{phrase}'"
                hard_errors.append(msg)
                phrase_line = default_body_line
                phrase_page: int | None = line_pages.get(phrase_line)
                for rel_idx, ln in enumerate(lines):
                    if phrase in ln.lower():
                        phrase_line = rel_idx + 1 + line_offset
                        phrase_page = line_pages.get(phrase_line)
                        break
                add_risk("CRITICAL", "llm_summarization", phrase_page, phrase_line, phrase, msg)

    # 7. Pack Budgeted QA Queue & Overflow Summary
    primary_queue, overflow_queue, budget_report = build_budgeted_queues(
        risk_items, qa_budget_min
    )

    metrics: dict[str, Any] = {
        "pages_found": len(found_pages),
        "math_blocks_total": len(math_blocks),
        "display_equations": sum(1 for b in math_blocks if b.kind == "display"),
        "equation_tags": len(tags_seen),
        "theorems_detected": len(THEOREM_RE.findall(body)),
        "explicit_flags": flag_counts,
        "unresolved_cross_refs": len(xref_warnings),
        "truncation_anomaly_pages": truncation_pages,
        "duplicate_blocks": len(dup_blocks),
        "total_risk_flags": len(risk_items),
    }

    return AuditReport(
        markdown_path=str(markdown_path),
        markdown_sha256=markdown_sha256 if markdown_sha256 is not None else sha256_text(full_text),
        run_at=utc_now_iso(),
        passed_hard_gates=len(hard_errors) == 0,
        hard_errors=hard_errors,
        warnings=warnings,
        metrics=metrics,
        qa_budget_report=budget_report,
        primary_queue=primary_queue,
        overflow_queue=overflow_queue,
    )


def run_audit(
    md_path: Path,
    raw_path: Path | None = None,
    manifest_path: Path | None = None,
    qa_budget_min: float = DEFAULT_QA_BUDGET_MINUTES,
) -> AuditReport:
    full_text = md_path.read_text(encoding="utf-8")
    return run_audit_text(
        full_text,
        markdown_path=str(md_path),
        markdown_sha256=sha256_file(md_path),
        raw_path=raw_path,
        manifest_path=manifest_path,
        qa_budget_min=qa_budget_min,
        work_root=md_path.parent,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 4: Math2MD Audit & QA Queue Builder")
    parser.add_argument("markdown", type=Path, help="Path to Stage 3 reconstructed Markdown")
    parser.add_argument("--raw", type=Path, default=None, help="Optional Stage 1 raw Markdown for parity check")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional Stage 0 manifest.json")
    parser.add_argument("--out", type=Path, default=None, help="Output path for qa_queue.json")
    parser.add_argument(
        "--qa-budget-min",
        type=float,
        default=DEFAULT_QA_BUDGET_MINUTES,
        help=f"Target human QA budget in minutes (default: {DEFAULT_QA_BUDGET_MINUTES})",
    )
    args = parser.parse_args(argv)

    report = run_audit(
        md_path=args.markdown,
        raw_path=args.raw,
        manifest_path=args.manifest,
        qa_budget_min=args.qa_budget_min,
    )

    out_path = args.out or args.markdown.with_name("qa_queue.json")
    write_json(out_path, report.to_dict())

    # Console summary
    status = "PASS" if report.passed_hard_gates else "FAIL (hard gates triggered)"
    print(f"\n[Stage 4 Audit] Status: {status}")
    print(f"  Metrics: {report.metrics}")
    if report.hard_errors:
        print(f"  Hard Errors ({len(report.hard_errors)}):")
        for err in report.hard_errors[:10]:
            print(f"    - {err}")
    print(f"\n[Stage 5 QA Budget] {report.qa_budget_report.advisory_message}")
    print(f"  QA queue written to: {out_path}\n")

    return 0 if report.passed_hard_gates else 1


if __name__ == "__main__":
    sys.exit(main())
