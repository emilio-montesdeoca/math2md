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

        # 1. Theorem / Lemma / Proposition / Corollary / Definition references
        for m in ENV_REF_RE.finditer(line):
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
    cleaned = _mask_escaped_chars(block.content, "{}", "")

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

def run_audit(
    md_path: Path,
    raw_path: Path | None = None,
    manifest_path: Path | None = None,
    qa_budget_min: float = DEFAULT_QA_BUDGET_MINUTES,
) -> AuditReport:
    full_text = md_path.read_text(encoding="utf-8")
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
    manifest: dict[str, Any] | None = (
        read_json(manifest_path) if (manifest_path and manifest_path.exists()) else None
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
            expected_pages = manifest.get("selected_pages", [])
            missing = sorted(set(expected_pages) - set(found_pages))
            if missing:
                hard_errors.append(f"Missing expected page anchors from manifest: {missing}")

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

        # Long multi-line display risk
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

    # 5. Fraktur vs Bare-Latin Collision Check per Page
    pages_clean = split_by_page(body)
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
        "total_risk_flags": len(risk_items),
    }

    return AuditReport(
        markdown_path=str(md_path),
        markdown_sha256=sha256_file(md_path),
        run_at=utc_now_iso(),
        passed_hard_gates=len(hard_errors) == 0,
        hard_errors=hard_errors,
        warnings=warnings,
        metrics=metrics,
        qa_budget_report=budget_report,
        primary_queue=primary_queue,
        overflow_queue=overflow_queue,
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
