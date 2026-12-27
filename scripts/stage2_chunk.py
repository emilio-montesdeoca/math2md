"""Stage 2: Density-Weighted Semantic Chunker for math2md (stdlib-only).

Usage (from repo root):
    python -m scripts.stage2_chunk work/smith1984/stage1_raw.md --citekey smith1984
    python -m scripts.stage2_chunk work/smith1984/stage1_raw.md --citekey smith1984 \\
        --target-score 1200 --max-score 1800 --notation-file work/smith1984/notation.txt
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from math2md.contracts import (
    PIPELINE_VERSION,
    ChunkRecord,
    ChunksIndex,
    sha256_file,
    sha256_text,
    utc_now_iso,
    write_json,
)

# --- Structural & Math Regexes ---

PAGE_ANCHOR_RE = re.compile(r"^\s*<!--\s*p\.\s*(\d+)\s*-->\s*$")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)

SECTION_RE = re.compile(
    r"^\s*(?:"
    r"#{1,6}\s+\S|"
    r"\\(?:part|chapter|(?:sub)*section)\*?\{|"
    r"(?:\*\*|__)(?:Section\s+)?\d+(?:\.\d+)*\.?\s+\S"
    r")",
    re.IGNORECASE,
)

ENV_NAMES = (
    r"Theorem|Lemma|Proposition|Corollary|Definition|"
    r"Conjecture|Claim|Remark|Example|Assumption|Notation|Sublemma|Fact"
)
THEOREM_ENV_RE = re.compile(
    rf"^\s*(?:>\s*)?(?:\*\*|__|\*|_)?(?:{ENV_NAMES})\b|"
    rf"^\s*\\begin\{{(?:theorem|lemma|proposition|corollary|definition|conjecture|claim|remark|example)\*?\}}",
    re.IGNORECASE,
)

PROOF_START_RE = re.compile(
    r"^\s*(?:>\s*)?(?:\*\*|__|\*|_)?(?:Proof|Sketch\s+of\s+proof|Proof\s+sketch)\b"
    r"(?:\s+of\s+[^.\n:]{1,80})?[.:]?(?:\*\*|__|\*|_)?(?:\s|$)|"
    r"^\s*\\begin\{proof\}",
    re.IGNORECASE,
)

PROOF_END_RE = re.compile(
    r"\\square\b|\\blacksquare\b|\\qed(?:here)?\b|\\end\{proof\}|"
    r"[\u25a1\u220e]|(?:^|\s)Q\.?\s*E\.?\s*D\.?(?:\s*$)",
    re.IGNORECASE,
)

# Display math blocks: $$...$$ or raw LaTeX display environments
DISPLAY_MATH_RE = re.compile(
    r"(?<!\\)\$\$(.+?)(?<!\\)\$\$|"
    r"\\begin\{(equation|align|gather|multline|eqnarray)\*?\}.*?\\end\{\2\*?\}",
    re.DOTALL,
)

# Inline math: single $...$ (not $$, not escaped \$)
INLINE_MATH_RE = re.compile(r"(?<!\\)(?<!\$)\$(?!\$)([^$\n]+?)(?<!\\)\$(?!\$)")
WORD_RE = re.compile(r"\b[\w'-]+\b")

# Common academic abbreviations that should not trigger sentence breaks
ABBREV_RE = re.compile(
    r"\b(p|pp|Eq|Eqs|Thm|Thms|Lem|Prop|Cor|Def|Rem|Sec|Fig|Ch|Ref|No|Vol|"
    r"cf|e\.g|i\.e|resp|viz|et\s+al|vs|etc|St|Dr|Prof|Mr|Mrs)\.",
    re.IGNORECASE,
)

# Boundary priority (lower number = stronger preference)
BOUNDARY_PRIORITY: dict[str, int] = {
    "section": 1,
    "after_proof": 2,
    "theorem_env": 3,
    "proof_start": 4,
    "paragraph": 5,
    "long_proof_paragraph": 6,
}


@dataclass
class LineMeta:
    index: int  # 0-based line index
    text: str
    page: int | None
    in_display_math: bool
    in_proof: bool
    is_page_anchor: bool
    is_section: bool
    is_theorem_env: bool
    is_proof_start: bool
    is_proof_end: bool
    active_section: str


@dataclass
class CandidateCut:
    line_index: int  # 0-based start line of next chunk
    boundary_type: str
    priority: int
    inside_proof: bool


def count_density(text: str) -> tuple[int, int, int, int]:
    """Compute (words, inline_math, display_math, score).

    Formula: score = words + 4 * inline_math + 12 * display_math
    """
    cleaned = HTML_COMMENT_RE.sub(" ", text)

    display_matches = list(DISPLAY_MATH_RE.finditer(cleaned))
    display_math = len(display_matches)
    without_display = DISPLAY_MATH_RE.sub(" ", cleaned)

    inline_matches = list(INLINE_MATH_RE.finditer(without_display))
    inline_math = len(inline_matches)
    without_math = INLINE_MATH_RE.sub(" ", without_display)

    words = len(WORD_RE.findall(without_math))
    score = words + 4 * inline_math + 12 * display_math
    return words, inline_math, display_math, score


def _toggle_display_math(line: str, currently_in: bool) -> tuple[bool, bool]:
    """Return (line_is_inside_display_math, state_after_line)."""
    stripped = re.sub(r"^\s*>\s*", "", line)
    # Count unescaped $$ occurrences on this line
    tokens = re.findall(r"(?<!\\)\$\$", stripped)
    if not tokens:
        if re.search(r"\\begin\{(?:equation|align|gather|multline|eqnarray)\*?\}", stripped):
            closed_same = bool(
                re.search(r"\\end\{(?:equation|align|gather|multline|eqnarray)\*?\}", stripped)
            )
            return True, (not closed_same)
        if currently_in and re.search(
            r"\\end\{(?:equation|align|gather|multline|eqnarray)\*?\}", stripped
        ):
            return True, False
        return currently_in, currently_in

    if len(tokens) % 2 == 1:
        # Opening or closing delimiter on this line
        return True, (not currently_in)
    # Even count (e.g. single-line $$...$$)
    return True, currently_in


def annotate_lines(lines: list[str]) -> list[LineMeta]:
    """Run a single pass over lines to track page anchors, math state, proofs, and sections."""
    metas: list[LineMeta] = []
    current_page: int | None = None
    in_display_math = False
    in_proof = False
    active_section = ""

    for idx, line in enumerate(lines):
        anchor_match = PAGE_ANCHOR_RE.match(line)
        is_anchor = anchor_match is not None
        if anchor_match:
            current_page = int(anchor_match.group(1))

        line_in_math, next_in_math = _toggle_display_math(line, in_display_math)

        is_section = (not line_in_math) and bool(SECTION_RE.match(line))
        is_thm = (not line_in_math) and bool(THEOREM_ENV_RE.match(line))
        is_p_start = (not line_in_math) and bool(PROOF_START_RE.match(line))
        is_p_end = bool(PROOF_END_RE.search(line))

        # Safety guard: if OCR omitted a QED symbol, a new Section or Theorem closes prior proof.
        if in_proof and (is_section or is_thm) and not is_p_start:
            in_proof = False

        if is_section:
            active_section = line.strip()

        line_in_proof = in_proof or is_p_start

        metas.append(
            LineMeta(
                index=idx,
                text=line,
                page=current_page,
                in_display_math=line_in_math,
                in_proof=line_in_proof,
                is_page_anchor=is_anchor,
                is_section=is_section,
                is_theorem_env=is_thm,
                is_proof_start=is_p_start,
                is_proof_end=is_p_end,
                active_section=active_section,
            )
        )

        in_display_math = next_in_math
        if is_p_start:
            in_proof = not is_p_end
        elif in_proof and is_p_end:
            in_proof = False

    return metas


def _snap_before_leading_page_anchor(metas: list[LineMeta], cut_idx: int) -> int:
    """Keep a standalone <!-- p. X --> attached to the start of the next chunk, not dangling at the end."""
    idx = cut_idx
    while idx > 0:
        prev = metas[idx - 1]
        if prev.is_page_anchor and not prev.in_display_math:
            idx -= 1
            continue
        # Step past one blank line only if immediately preceded by a standalone page anchor
        if prev.text.strip() == "" and idx >= 2 and metas[idx - 2].is_page_anchor:
            idx -= 2
            continue
        break
    return idx


def find_candidate_cuts(
    metas: list[LineMeta],
    allow_split_long_proofs: bool = False,
) -> list[CandidateCut]:
    """Identify all valid cut indices (where a new chunk may start)."""
    n = len(metas)
    raw_cuts: dict[int, CandidateCut] = {}

    def _register(idx: int, btype: str, inside_proof: bool) -> None:
        if idx <= 0 or idx >= n:
            return
        # Never cut inside display math
        if metas[idx].in_display_math and metas[idx - 1].in_display_math:
            return
        snapped = _snap_before_leading_page_anchor(metas, idx)
        if snapped <= 0 or snapped >= n:
            return
        if metas[snapped].in_display_math and metas[snapped - 1].in_display_math:
            return
        prio = BOUNDARY_PRIORITY[btype]
        existing = raw_cuts.get(snapped)
        if existing is None or prio < existing.priority:
            raw_cuts[snapped] = CandidateCut(
                line_index=snapped,
                boundary_type=btype,
                priority=prio,
                inside_proof=inside_proof,
            )

    for i in range(1, n):
        m = metas[i]
        prev = metas[i - 1]

        # Skip cuts while display math block spans i-1 -> i
        if m.in_display_math and prev.in_display_math:
            continue

        if m.is_section:
            _register(i, "section", inside_proof=False)
        elif prev.is_proof_end and not m.in_proof:
            _register(i, "after_proof", inside_proof=False)
        elif (
            i >= 2
            and prev.text.strip() == ""
            and metas[i - 2].is_proof_end
            and not m.in_proof
            and m.text.strip() != ""
        ):
            _register(i, "after_proof", inside_proof=False)
        elif m.is_theorem_env and not m.in_proof:
            _register(i, "theorem_env", inside_proof=False)
        elif m.is_proof_start:
            _register(i, "proof_start", inside_proof=False)
        elif prev.text.strip() == "" and m.text.strip() != "":
            if not m.in_proof and not prev.in_proof:
                _register(i, "paragraph", inside_proof=False)
            elif allow_split_long_proofs and not m.in_display_math:
                _register(i, "long_proof_paragraph", inside_proof=True)

    return sorted(raw_cuts.values(), key=lambda c: c.line_index)


def extract_trailing_sentences(text: str, count: int = 2, max_chars: int = 650) -> str:
    """Extract the last `count` prose sentences without splitting inside math or abbreviations."""
    cleaned = HTML_COMMENT_RE.sub(" ", text).strip()
    if not cleaned:
        return ""

    # Mask display & inline math so periods inside formulas don't trigger splits
    placeholders: list[str] = []

    def _mask(match: re.Match[str]) -> str:
        placeholders.append(match.group(0))
        return f"__MATH_{len(placeholders) - 1}__"

    masked = DISPLAY_MATH_RE.sub(_mask, cleaned)
    masked = INLINE_MATH_RE.sub(_mask, masked)

    # Normalize whitespace and blockquote prefixes for readable context
    masked = re.sub(r"(?m)^\s*>\s?", "", masked)
    masked = re.sub(r"\s+", " ", masked).strip()

    # Protect abbreviations and decimal numbers from sentence splitting
    sentinel = "\u0001"
    protected = ABBREV_RE.sub(lambda m: m.group(1) + sentinel, masked)
    protected = re.sub(r"(?<=\d)\.(?=\d)", sentinel, protected)
    protected = re.sub(r"\b([A-Z])\.", rf"\1{sentinel}", protected)

    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\\*_]|__MATH_)", protected)
    sentences = [p.replace(sentinel, ".").strip() for p in parts if p.strip()]
    tail = " ".join(sentences[-count:]) if sentences else masked

    # Unmask math tokens
    for idx, original in enumerate(placeholders):
        tail = tail.replace(f"__MATH_{idx}__", original)

    if len(tail) > max_chars:
        tail = "..." + tail[-max_chars:].lstrip()
    return tail


def build_context_header(
    chunk_index: int,
    active_section: str,
    notation_hints: str,
    prev_chunk_text: str | None,
) -> str:
    """Construct the read-only {{CONTEXT_HEADER}} payload for Stage 3."""
    lines = [
        "[READ-ONLY CONTEXT — DO NOT TRANSCRIBE OR RE-EMIT THIS HEADER]",
    ]
    if active_section:
        lines.append(f"Active Section: {active_section}")
    if notation_hints.strip():
        lines.append("Notation Hints:")
        for hint_line in notation_hints.strip().splitlines():
            lines.append(f"  {hint_line.rstrip()}")
    if chunk_index == 1 or not prev_chunk_text:
        lines.append("Prior Context: (Start of document — no preceding chunk.)")
    else:
        trailing = extract_trailing_sentences(prev_chunk_text, count=2)
        lines.append(f"Trailing Context (last 2 sentences of Chunk {chunk_index - 1}):")
        lines.append(f"  {trailing}")
    return "\n".join(lines)


def _chunk_text_slice(lines: list[str], start: int, end: int) -> str:
    return "".join(lines[start:end])


def _pages_in_slice(metas: list[LineMeta], start: int, end: int) -> list[int]:
    pages: set[int] = set()
    for m in metas[start:end]:
        if m.page is not None:
            pages.add(m.page)
    return sorted(pages)


def plan_chunks(
    lines: list[str],
    metas: list[LineMeta],
    candidates: list[CandidateCut],
    target_score: int,
    max_score: int,
    min_score: int,
    allow_split_long_proofs: bool = False,
) -> list[tuple[int, int, str, str, list[str]]]:
    """Partition lines into (start_idx, end_idx, start_boundary, end_boundary, warnings)."""
    n = len(lines)
    if n == 0:
        return []

    spans: list[tuple[int, int, str, str, list[str]]] = []
    start = 0
    start_boundary = "document_start"
    cand_pos = 0

    while start < n:
        full_rest_score = count_density(_chunk_text_slice(lines, start, n))[3]
        if full_rest_score <= max_score:
            spans.append((start, n, start_boundary, "document_end", []))
            break

        # Advance candidate pointer past current start
        while cand_pos < len(candidates) and candidates[cand_pos].line_index <= start:
            cand_pos += 1

        # Score candidate cuts inside window and find first cut beyond max_score
        window_structural: list[tuple[CandidateCut, int]] = []
        window_paragraph: list[tuple[CandidateCut, int]] = []
        window_proof_split: list[tuple[CandidateCut, int]] = []
        first_over_structural: tuple[CandidateCut, int] | None = None
        first_over_any: tuple[CandidateCut, int] | None = None

        for j in range(cand_pos, len(candidates)):
            cand = candidates[j]
            score = count_density(_chunk_text_slice(lines, start, cand.line_index))[3]

            if score < min_score:
                continue

            if score <= max_score:
                if cand.priority <= 4:
                    window_structural.append((cand, score))
                elif cand.priority == 5:
                    window_paragraph.append((cand, score))
                elif allow_split_long_proofs:
                    window_proof_split.append((cand, score))
            else:
                if first_over_any is None and (not cand.inside_proof or allow_split_long_proofs):
                    first_over_any = (cand, score)
                if cand.priority <= 4 and first_over_structural is None:
                    first_over_structural = (cand, score)
                if first_over_structural is not None:
                    break

        chosen: tuple[CandidateCut, int] | None = None
        warnings: list[str] = []

        if window_structural:
            # Prefer higher structural priority (1-3 over 4), then closest to target_score
            chosen = min(
                window_structural,
                key=lambda item: (
                    0 if item[0].priority <= 3 else 1,
                    item[0].priority if abs(item[1] - target_score) <= 250 else 3,
                    abs(item[1] - target_score),
                ),
            )
        elif window_paragraph:
            chosen = min(window_paragraph, key=lambda item: abs(item[1] - target_score))
            warnings.append("no_structural_boundary_in_window:used_paragraph_break")
        elif allow_split_long_proofs and window_proof_split:
            chosen = min(window_proof_split, key=lambda item: abs(item[1] - target_score))
            warnings.append("split_long_proof_enabled:cut_mid_proof_at_paragraph")
        elif first_over_structural is not None:
            # Keep proof intact by extending to the first post-proof / section / theorem cut
            chosen = first_over_structural
            warnings.append(
                f"kept_proof_or_block_intact:score_{chosen[1]}_exceeds_max_{max_score}"
            )
        elif first_over_any is not None:
            chosen = first_over_any
            warnings.append(
                f"oversized_block_fallback:score_{chosen[1]}_exceeds_max_{max_score}"
            )
        else:
            # No remaining valid boundary before EOF; keep remainder intact
            warnings.append(
                f"unbreakable_tail:score_{full_rest_score}_exceeds_max_{max_score}"
            )
            spans.append((start, n, start_boundary, "document_end", warnings))
            break

        cut_cand, _ = chosen
        # Avoid leaving a tiny stub chunk at EOF if merging stays within 1.15 * max_score
        rem_score = count_density(_chunk_text_slice(lines, cut_cand.line_index, n))[3]
        if rem_score < min_score and full_rest_score <= int(max_score * 1.15):
            spans.append((start, n, start_boundary, "document_end", warnings))
            break

        spans.append((start, cut_cand.line_index, start_boundary, cut_cand.boundary_type, warnings))
        start = cut_cand.line_index
        start_boundary = cut_cand.boundary_type

    return spans


def run_chunking(args: argparse.Namespace) -> ChunksIndex:
    raw_path = Path(args.raw_md).resolve()
    if not raw_path.is_file():
        raise SystemExit(f"Stage 1 markdown not found: {raw_path}")

    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else Path(args.work_dir) / args.citekey / "stage2_chunks"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    notation_parts: list[str] = []
    if args.notation_file:
        nf = Path(args.notation_file)
        if not nf.is_file():
            raise SystemExit(f"Notation file not found: {nf}")
        notation_parts.append(nf.read_text(encoding="utf-8").strip())
    if args.notation_hints:
        notation_parts.append(args.notation_hints.strip())
    notation_hints = "\n".join(p for p in notation_parts if p)

    raw_text = raw_path.read_text(encoding="utf-8")
    lines = raw_text.splitlines(keepends=True)
    if not lines:
        raise SystemExit(f"Input file is empty: {raw_path}")

    metas = annotate_lines(lines)
    candidates = find_candidate_cuts(
        metas, allow_split_long_proofs=args.allow_split_long_proofs
    )
    spans = plan_chunks(
        lines=lines,
        metas=metas,
        candidates=candidates,
        target_score=args.target_score,
        max_score=args.max_score,
        min_score=args.min_score,
        allow_split_long_proofs=args.allow_split_long_proofs,
    )

    # Clear stale chunk_*.md files in output directory so retries stay clean
    for old_file in out_dir.glob("chunk_*.md"):
        old_file.unlink()

    records: list[ChunkRecord] = []
    prev_text: str | None = None
    total_score = 0

    for idx, (start_i, end_i, start_b, end_b, warnings) in enumerate(spans, start=1):
        chunk_text = _chunk_text_slice(lines, start_i, end_i)
        words, inline_m, display_m, score = count_density(chunk_text)
        total_score += score

        pages = _pages_in_slice(metas, start_i, end_i)
        active_section = metas[start_i].active_section
        ctx_header = build_context_header(
            chunk_index=idx,
            active_section=active_section,
            notation_hints=notation_hints,
            prev_chunk_text=prev_text,
        )

        chunk_id = f"chunk_{idx:03d}"
        filename = f"{chunk_id}.md"
        chunk_path = out_dir / filename
        chunk_path.write_text(chunk_text, encoding="utf-8", newline="\n")

        records.append(
            ChunkRecord(
                chunk_id=chunk_id,
                index=idx,
                filename=filename,
                chunk_sha256=sha256_text(chunk_text),
                pages=pages,
                start_line=start_i + 1,  # 1-indexed inclusive
                end_line=end_i,  # 1-indexed inclusive
                words=words,
                inline_math=inline_m,
                display_math=display_m,
                density_score=score,
                start_boundary=start_b,
                end_boundary=end_b,
                active_section=active_section,
                context_header=ctx_header,
                warnings=warnings,
            )
        )
        prev_text = chunk_text

    index_obj = ChunksIndex(
        citekey=args.citekey,
        source_raw_md=str(raw_path),
        source_raw_sha256=sha256_file(raw_path),
        created_at=utc_now_iso(),
        pipeline_version=PIPELINE_VERSION,
        target_score=args.target_score,
        max_score=args.max_score,
        min_score=args.min_score,
        total_chunks=len(records),
        total_density_score=total_score,
        notation_hints=notation_hints,
        chunks=records,
    )

    index_path = out_dir / "chunks_index.json"
    write_json(index_path, index_obj.to_dict())

    print(
        f"[stage2_chunk] citekey={args.citekey} chunks={len(records)} "
        f"total_score={total_score} (target={args.target_score}, max={args.max_score})"
    )
    for rec in records:
        page_label = (
            f"p.{rec.pages[0]}-{rec.pages[-1]}"
            if len(rec.pages) > 1
            else (f"p.{rec.pages[0]}" if rec.pages else "p.?")
        )
        warn_suffix = f"  WARN={rec.warnings}" if rec.warnings else ""
        print(
            f"  {rec.chunk_id}: {page_label:<10} lines={rec.start_line}-{rec.end_line:<5} "
            f"score={rec.density_score:<5} (w={rec.words}, $={rec.inline_math}, $$={rec.display_math}) "
            f"cut={rec.end_boundary}{warn_suffix}"
        )
    print(f"  wrote: {index_path}")
    return index_obj


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scripts.stage2_chunk",
        description="Stage 2: Density-weighted semantic chunker for Stage 1 raw Markdown.",
    )
    p.add_argument("raw_md", help="Path to Stage 1 raw Markdown (e.g. work/<citekey>/stage1_raw.md).")
    p.add_argument("--citekey", required=True, help="Stable paper identifier.")
    p.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for chunks (default: work/<citekey>/stage2_chunks).",
    )
    p.add_argument("--work-dir", default="work", help="Base working directory (default: work).")
    p.add_argument(
        "--target-score",
        type=int,
        default=1200,
        help="Target density score per chunk (default: 1200).",
    )
    p.add_argument(
        "--max-score",
        type=int,
        default=1800,
        help="Soft maximum density score before forcing a cut (default: 1800).",
    )
    p.add_argument(
        "--min-score",
        type=int,
        default=400,
        help="Minimum density score before considering a cut (default: 400).",
    )
    p.add_argument("--notation-hints", default="", help="Inline notation hints added to context headers.")
    p.add_argument(
        "--notation-file",
        default=None,
        help="Optional UTF-8 text file containing paper-specific notation hints.",
    )
    p.add_argument(
        "--allow-split-long-proofs",
        action="store_true",
        help="Opt-in: allow paragraph splits inside proofs that exceed --max-score.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not (0 < args.min_score <= args.target_score <= args.max_score):
        parser.error("Require 0 < --min-score <= --target-score <= --max-score.")
    run_chunking(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
