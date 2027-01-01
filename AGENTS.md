# AGENTS.md — Contributor & Coding-Agent Guide for `math2md`

This file documents the architectural invariants and non-negotiable rules for
anyone (human or AI coding agent) modifying `math2md`.

---

## 1. Architecture & Source of Truth

- **Source of truth:** [SPEC.md](SPEC.md) (Output Contract `v0.1.0`),
  [math2md/contracts.py](math2md/contracts.py) (shared dataclasses & JSON I/O),
  [math2md/gemini_cli.py](math2md/gemini_cli.py) (tool-agnostic stdin CLI runner),
  [math2md/model_routing.py](math2md/model_routing.py) (deterministic opt-in tier routing via user-supplied JSON tier maps; see [models.example.json](models.example.json)),
  and [math2md/cli.py](math2md/cli.py) / [math2md/\_\_main\_\_.py](math2md/__main__.py) (stdlib-only unified CLI orchestrator over Stages 0–5).
- **Six strictly decoupled stages** exchanging immutable on-disk artifacts under
  `work/<citekey>/` (gitignored):
  - **Stage 0** (`scripts/stage0_triage.py`): PDF/arXiv profiling or direct TeX-only triage → `manifest.json`, `triage_profile.json`.
  - **Stage 1** (`scripts/stage1_extract.py`): Multi-backend OCR (`tex` / `mineru` / `vision`) + deterministic TeX reference/citation map (`tex_ref_map.json` from `.aux`/`.bbl`/`.bib`/`.tex`, with optional `--aux`/`--bbl`/`--bib`) + page PNG rendering (opt-in `--render-pages` for `tex`) → `stage1_raw.md`, `stage1_log.json`, `tex_ref_map.json`, `pages/page_XXX.png`.
  - **Stage 2** (`scripts/stage2_chunk.py`): Proof-safe density chunker → `stage2_chunks/chunks_index.json`, `chunk_XXX.md`.
  - **Stage 3** (`scripts/stage3_reconstruct.py`): Verbatim LLM reconstruction (default; injects chunk-relevant `tex_ref_map.json` entries into `{{CONTEXT_HEADER}}` without inventing unmapped numbers) or opt-in `--no-llm` deterministic normalization for `tex_source` + math-token diff logging → `stage3_clean.md`, `stage3_log.json`, `stage3_chunks/`.
  - **Stage 4** (`scripts/stage4_audit.py`): Deterministic CI sanity gate + budgeted QA queue → `qa_queue.json`.
  - **Stage 5** (`scripts/stage5_qa_viewer.py`): Local side-by-side KaTeX + PNG/TeX HTML viewer (`build`) and sign-off applier (`apply`) → `work/<citekey>/qa_viewer.html`, `work/<citekey>/stage5_signoff.json`, and final deliverable `work/<citekey>/output/<citekey>.md` (or `--output <path>`; with post-edit `remaining_epistemic_*` counts in `<!-- QA_AUDIT_LOG -->`).

---

## 2. Non-Negotiable Domain Rules

1. **Zero silent mathematical "fixes":** Prompts and scripts MUST NEVER silently
   correct suspected sign errors, missing factors, or source typos.
2. **Strict 3-tag epistemic vocabulary:** Only `[ILLEGIBLE: ...]`,
   `[UNCERTAIN: ...]`, and `[SIC: ...]` (no nested `]`). All three escalate to
   `CRITICAL` in Stage 4.
3. **Never weaken Stage 4 hard gates:** Strict monotonic `<!-- p. X -->` anchors
   matching `manifest.selected_pages` (no missing or unexpected extra anchors),
   zero anchors inside `$$ ... $$`, verbatim multi-paragraph duplicate-block
   detection, balanced `$`/`$$`/`{`/`}`/`\left`/`\right`/`\begin`/`\end`, and
   Stage 1→3 truncation/summarization guards must remain blocking (exit code 1).
   Stage 5 `apply` MUST also verify patch-vs-decision consistency and re-run
   Stage 4 hard gates on the post-edit document before writing the final
   deliverable (unless `--force` is explicitly passed).
4. **30-minute budgeted human QA with overflow advisory:** Preserve
   `primary_queue`, `overflow_queue`, `has_mid_to_high_overflow`, and explicit
   overflow warnings (`--include-overflow` opt-in in Stage 5).

---

## 3. Cross-Stage & Windows Compatibility Rules

- **Cross-stage schema changes:** Update `math2md/contracts.py`, `SPEC.md`, and
  all producing/consuming stages together; add or update tests in
  `tests/test_pipeline_smoke.py`.
- **Prompt placeholder parity:**
  - `prompts/stage1_vision_ocr.txt` ↔ `stage1_extract.py`: `{{PAGE_NUMBERS}}`, `{{NOTATION_HINTS}}`.
  - `prompts/stage3_reconstruct.txt` ↔ `stage3_reconstruct.py`: `{{CONTEXT_HEADER}}`, `{{CHUNK_PAGES}}`, `{{RAW_CHUNK}}`.
  - Always use plain `str.replace(...)` (never `.format()`), so LaTeX braces/backslashes are untouched.
- **Windows-safe I/O & paths:**
  - Always use `pathlib.Path`, explicit `encoding="utf-8"`, and `newline="\n"` on
    all text/JSON writes so SHA-256 hashes stay identical across Windows and Linux.
  - Handle cross-drive `os.path.relpath` `ValueError` via `.resolve().as_uri()`.
  - Use `math2md.gemini_cli.split_cli_command` and `resolve_runner_config` for
    Windows-safe CLI tokenizing, `--model` vs. `-m` normalization, and accurate
    effective-model logging across Stages 1 and 3.
  - Always use `import pymupdf` (never deprecated `import fitz`), imported lazily
    only in Stages 0, 1, and 3.
- **Stage 5 HTML viewer invariants:**
  - Multi-line `$$ ... $$` blocks MUST remain inside a single DOM element so
    `renderMathInElement` typesets them.
  - Embedded `<script id="qa-payload" type="application/json">` payloads MUST
    remain valid RFC 8259 JSON (escape `<` as `\u003c` and `U+2028`/`U+2029`;
    never emit invalid JSON escapes like `<\!--`).
- **Stdlib-only modules & stages:** Keep `math2md/` and Stages 2, 4, and 5 free
  of third-party Python dependencies (`pymupdf` is only imported lazily in
  Stages 0, 1, and 3).
- **Truthful partial-retry caches:** When reusing cached Stage 1 batches or
  Stage 3 chunks, preserve the prior `model`, `routing`, and `warnings` metadata
  rather than overwriting them with the current invocation's defaults.

---

## 4. Verification Before Committing

Run both checks from the repository root (zero network / zero live LLM calls):

```powershell
# Compile-check all Python modules
python -c "import pathlib, py_compile; files = [p for root in ('math2md', 'scripts', 'tests') for p in sorted(pathlib.Path(root).rglob('*.py'))]; [py_compile.compile(str(p), doraise=True) for p in files]; print(f'OK ({len(files)} files)')"

# Run offline smoke test suite
python -m pytest -v
```

Never commit copyrighted PDFs or generated artifacts under `work/` (kept gitignored).
