# math2md Output Contract (`v0.1.0`)

This specification defines the canonical AI-ready Markdown format produced by
the `math2md` pipeline and enforced deterministically by `scripts/stage4_audit.py`.

---

## 1. Document Structure & YAML Frontmatter

Every output file MUST begin on line 1 with a YAML frontmatter block (`---` ... `---`)
using the exact enum values from `math2md/contracts.py`:

```yaml
---
citekey: "AuthorYearShortTitle"
title: "Exact Paper Title as Printed"
authors: ["First Last", "Second Last"]
year: 1984
venue: "Journal or Series, Vol(Issue), pp. X-Y"
identifiers:
  doi: ""
  arxiv: ""
  mr_number: ""
source_provenance:
  origin: "scanned_pdf"           # tex_source | born_digital_pdf | scanned_pdf
  scan_tier: "C"                  # A (clean digital) | B (clean 300+ DPI scan) | C (degraded)
  source_sha256: "<64-hex-sha256>"
  pages_extracted: "1-42"         # or subset e.g. "1-5, 18-27", or "unpaginated" for TeX-only inputs without PDF
  pipeline_version: "0.1.0"
  ocr_engine: "mineru-2.5"        # or "pymupdf-300dpi + <runner> (<model>)"
notation_conventions:
  - "\\mathfrak{g}: real semisimple Lie algebra"
  - "e(x) := \\exp(2\\pi i x)"
qa_status: "auto-checked"         # raw | auto-checked | statements-verified | full-verified
---
```

Additional provenance sub-keys under `source_provenance` (such as `source_pdf`,
`total_pages` — `null` for TeX-only inputs without a companion PDF — `stage1_sha256`,
`chunks_count`, `stage3_model`, and `generated_at`)
are permitted for full reproducibility (`stage3_model` and `ocr_engine` may
summarize multiple models as `"adaptive (...)"` when opt-in adaptive routing is
used). `qa_status` MUST be quoted and restricted
to `"raw"`, `"auto-checked"`, `"statements-verified"`, or `"full-verified"`.

---

## 2. Page Anchors & Split Display Equations

- Every extracted physical PDF page MUST be preceded by a standalone HTML comment
  anchor on its own line:

  ```markdown
  <!-- p. 12 -->
  ```

- Page anchors MUST be strictly monotonic ascending across the document and match
  `selected_pages` from `manifest.json` exactly (no missing or unexpected extra
  page anchors; hard CI gate in Stage 4). Stage 4 also rejects verbatim
  multi-paragraph duplicate blocks (hard CI gate) to catch cross-chunk or edit
  splice corruption. For
  `origin: "tex_source"` inputs (whose `.tex` source does not encode physical PDF
  page breaks; pass either `.tex` or `.pdf`, not both), the document is anchored
  at `<!-- p. 1 -->` (matching the first selected page) and omitted companion-PDF
  page anchors are logged as a non-blocking `tex_source_unpaginated` warning
  while all syntax, delimiter, monotonicity, anchor-inside-math, and truncation
  hard gates remain blocking. In Stage 4/5, `tex_source` inputs use a
  TeX conversion-risk QA profile (unexpanded custom macros, grouped unresolved
  `\eqref`/labels, Stage 3 math-token drift, and `[SIC]` flags) and pair live
  KaTeX review against aligned source `.tex` snippets rather than PDF scans.
  When Stage 1 extracts from `.tex`, it strips comments (`%`,
  `\begin{comment}...\end{comment}`, and `\iffalse...\fi`), writes
  `work/<citekey>/tex_ref_map.json` from `.aux`/`.bbl`/`.bib` (auto-discovered
  in arXiv `.tar.gz`/TeX directories, passed via `--aux`/`--bbl`/`--bib`, or
  generated via opt-in `--compile-aux`) or deterministic section/equation/declared-theorem/table/bibliography
  parsing (never inventing counters for undeclared ambiguous theorem environments
  or numeric bibliography indices from `.bib`), emits `\tag{...}` for all
  numbered equations (labeled or unlabeled), preserves section-scoped theorem
  headings, numbered section prefixes, distinct `subtable` captions, and
  `[label]` bibliography prefixes, and logs `ref_map_source` and `bib_source` in
  `stage1_log.json`; unmapped Pandoc citations (`[@Key note]`) are normalized
  deterministically to `[Key, note]`, and Stage 3 may only resolve residual
  references/citations using entries explicitly present in that map.
- A page anchor MUST NEVER appear inside a `$$ ... $$` display math block (hard
  CI gate in Stage 4, as HTML comments inside display math break KaTeX).
- If a single display equation splits across page `X-1` and page `X`, reassemble
  the display block unbroken, place `<!-- p. X -->` immediately after the closing
  `$$`, and place a split-display marker on the following line:

  ```markdown
  $$
  ...
  $$
  <!-- p. 13 -->
  <!-- split-display: p. 12 to p. 13 -->
  ```

---

## 3. Strict LaTeX Delimiters & ASCII-Only Math

- Use ONLY `$...$` for inline math and `$$ ... $$` (with `$$` delimiters on their
  own lines) for display math. Never leave `\(...\)`, `\[...\]`, or bare
  `\begin{equation}...\end{equation}` blocks unconverted.
- Preserve exact source equation numbers via `\tag{...}` inside `$$ ... $$`.
  Never renumber equations.
- All delimiters (`$`, `$$`, `{`/`}`, `\left`/`\right`, and `\begin{...}`/`\end{...}`)
  MUST be strictly balanced (hard CI gate in Stage 4).
- Inside LaTeX math, eliminate Unicode minus signs (`−`, `U+2212` → ASCII `-`) and
  Unicode Mathematical Alphanumeric Symbols (`U+1D400`–`U+1D7FF`) or raw Unicode
  math glyphs (`≤`, `∈`, `ℝ` → `\le`, `\in`, `\mathbb{R}`).
- Use canonical AMS-LaTeX macros (`\mathfrak`, `\mathcal`, `\mathscr`, `\mathbb`,
  `\mathrm`, `\operatorname{...}`); do not invent custom shorthand macros.

---

## 4. Formal Environments vs. Proofs

Stage 4 risk scoring distinguishes formal mathematical statements from proofs and
prose via blockquote structure:

- **Formal statements** (`Theorem`, `Lemma`, `Proposition`, `Corollary`,
  `Definition`) MUST be wrapped in a Markdown blockquote (`> ` prefix on EVERY
  line of the statement, including `> $$` display math lines), opening with exact
  bold numbering and source page:

  ```markdown
  > **Theorem 1.2** *(p. 5)*. Let $\mathfrak{g}$ be a real semisimple Lie algebra. Then
  > $$
  > \dim H^1(\Gamma, V) < \infty. \tag{1.4}
  > $$
  ```

- **Proofs, Remarks, Examples, and normal exposition** MUST remain unquoted (no
  leading `> `). Open proofs with `*Proof.*` (or `*Proof of Lemma 1.2.*`) and end
  with `$\square$` when the source prints an end-of-proof marker.

---

## 5. Strict 3-Tag Epistemic Vocabulary & Zero Silent Fixes

LLMs and scripts MUST NEVER silently "correct" apparent mathematical errors (sign
flips, missing factors of `2` or `\pi`, index typos, or non-standard conventions)
nor truncate/summarize any content. Every epistemic flag MUST use one of exactly
three bracketed tags (never containing nested `]`):

1. `[ILLEGIBLE: p.X, <brief description>]` — ink, smudge, microfilm blur, or crop
   prevents reading one or more symbols.
2. `[UNCERTAIN: p.X, <reading A> vs <reading B>]` — degraded print leaves a
   plausible visual ambiguity (e.g., `\mathfrak{g}` vs `g`, prime vs speck,
   subscript `i` vs `1`).
3. `[SIC: p.X, source prints <printed>, likely <expected>]` — apparent source
   misprint verified against the page scan; the printed formula MUST remain
   verbatim in the math, with `[SIC: ...]` appended.

All three tags are escalated automatically to `CRITICAL` in Stage 4's QA queue.

---

## 6. Running Headers, Footnotes, Citations & Figures

- **Running headers / footers / standalone page numbers:** Strip repeated journal
  headers, author running heads, and margin page numbers; preserve the physical
  page boundary via `<!-- p. X -->`.
- **Hyphenation:** Rejoin prose words broken across physical line wraps
  (`ortho-\ngonal` → `orthogonal`) without altering mathematical identifiers or
  hyphenated proper names.
- **Footnotes:** Relocate inline footnotes out of body sentences using
  `[^pX-n]` markers and place corresponding `[^pX-n]: ...` definitions at the end
  of the chunk or section.
- **Citations:** Preserve bibliography keys and citation brackets verbatim
  (e.g., `[12]`, `[Serre73]`).
- **Figures & diagrams:** Record non-text figures/diagrams with a descriptive
  comment `<!-- figure: <caption or description> -->` and, when extracted, a
  relative asset link under `work/<citekey>/assets/` (or `pages/page_XXX.png`).

---

## 7. Embedded QA Audit Log (`<!-- QA_AUDIT_LOG ... -->`)

Every finalized document MUST end with a single HTML comment block stamped by
`scripts/stage5_qa_viewer.py` (replacing Stage 3's preliminary `raw` block).
Before writing the final deliverable, `stage5_qa_viewer.py apply` verifies that
every `document_patches` hunk corresponds to an item marked `"edit"` and re-runs
Stage 4's deterministic hard gates on the post-edit document (blocking delivery
unless `--force` is explicitly passed).
Stage 4 strips this block automatically if a finalized file is re-audited.

Canonical Stage 5 schema:

```markdown
<!-- QA_AUDIT_LOG
pipeline_version: 0.1.0
citekey: AuthorYearShortTitle
qa_status: statements-verified
stage4_passed: true
qa_budget_minutes: 30.0
qa_primary_scheduled: 18 (24.5m; CRITICAL=3, HIGH=10, MEDIUM=5)
qa_overflow_remaining: 4 (2.0m; CRITICAL=0, HIGH=0, MEDIUM=4)
qa_overflow_included_in_review: false
qa_has_mid_to_high_overflow: true
stage5_pass: 16
stage5_edit: 2
stage5_flagged: 0
stage5_pending: 0
stage5_applied_edits: 2
remaining_epistemic_illegible: 0
remaining_epistemic_uncertain: 0
remaining_epistemic_sic: 1
source_markdown_sha256: <64-hex-sha256>
reviewer: Jane Doe
reviewed_at: 2026-01-15T18:30:00Z
notes: Verified all Theorem statements against 400-DPI scans.
-->
```
