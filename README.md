# math2md
**Modular pipeline for converting scanned pure-math PDFs (1970s–2000s) into high-fidelity, AI-ready LaTeX Markdown—with deterministic CI sanity checks and budgeted human QA.**

Old mathematical papers break standard OCR tools: low-DPI microfilm, typewriter/phototypesetting artifacts, Fraktur vs. italic collisions (`\mathfrak{g}` vs. `g`), dropped minus signs or primes, and multi-line proofs split across pages. `math2md` solves this by strictly separating **pixel extraction**, **semantic chunking**, **verbatim cleanup**, **automated verification**, and **time-boxed human auditing**.

---

## Core Design Principles

1. **Strict Separation of Concerns:** OCR, chunking, reconstruction, validation, and human QA are isolated stages with immutable on-disk artifacts (`work/<citekey>/`). Every run is resumable and diffable.
2. **Zero Silent "Fixes":** LLMs are forbidden from silently correcting apparent typos in the source paper. Ambiguous ink is marked `[ILLEGIBLE: ...]` or `[UNCERTAIN: ...]`; genuine source misprints are preserved verbatim and flagged `[SIC: ...]`.
3. **Proof-Safe Chunking:** Long monographs (40–70+ pp.) are split by formula density and snapped to `Section` / `Theorem` / `Proof` boundaries—never arbitrary page counts—to prevent context rot and silent truncation.
4. **Budgeted Human QA (up to 30 min):** Deterministic Python checks catch structural and LaTeX errors first, then pack only the highest-risk formulas into a time-capped review queue—alerting you if additional mid-to-high risk flags remain in overflow.

---

## Pipeline Overview

```mermaid
flowchart TD
    A["Input .pdf or .tex"] --> S0["Stage 0: Triage & Scope<br/>(PDF profiling or TeX-only manifest)"]
    S0 -- ".tex source" --> TEX["Stage 1 (TeX): Pandoc / LaTeXML<br/>(+ deterministic tex_ref_map.json)"]
    S0 -- "PDF source" --> S1["Stage 1 (PDF): Raw OCR Extraction<br/>(MinerU 2.5 or 300–400 DPI PNG + Vision LLM)"]
    TEX --> S2
    S1 --> S2["Stage 2: Adaptive Semantic Chunking<br/>(Formula density + proof boundaries)"]
    S2 --> S3["Stage 3: Faithful Reconstruction<br/>(LLM normalization + SPEC.md contract)"]
    S3 --> S4["Stage 4: Automated Sanity Checks<br/>(Python CI gate + 30-min QA risk queue)"]
    S4 -- "Fail" --> S3
    S4 -- "Pass + Risk Report" --> S5["Stage 5: Targeted Human QA<br/>(KaTeX vs. PNG scan or Source TeX)"]
    S5 --> OUT["work/&lt;citekey&gt;/output/&lt;citekey&gt;.md<br/>(with embedded QA_AUDIT_LOG)"]
```

---

## Requirements & Compatibility

`math2md` runs cross-platform on **Windows, macOS, and Linux** (tested with Windows PowerShell, bash, and zsh).

| Component | Required? | Used By | Notes |
| --- | --- | --- | --- |
| **Python 3.10+** | Required | All stages | Stages 2, 4, and 5 are Python stdlib-only. |
| **PyMuPDF (`pymupdf`)** | Required for PDFs | Stage 0, Stage 1 (rendering), Stage 3 (Tier C PNGs) | `pip install -r requirements.txt` |
| **LLM CLI Runner** (`gemini`, `agy`, or custom) | Required for Stage 1 (`vision`) & Stage 3 | Stage 1 (`vision` backend), Stage 3 | Defaults to `@google/gemini-cli` (requires **Node.js 18+ / `npm`**). If you do not have Node.js/`npm`, use `--runner agy` or any stdin-compatible CLI via `--llm-cmd` / `MATH2MD_*`. |
| **Pandoc** or **LaTeXML** | Optional | Stage 1 (`tex` fast path) | Deterministic conversion when `.tex` / arXiv source exists. |
| **MinerU 2.5** | Optional (8GB+ NVIDIA GPU) | Stage 1 (`mineru` backend) | Local GPU layout + formula VLM alternative to vision OCR. |

> **Using another LLM CLI or environment defaults:** Stages 1 (`vision`) and 3 default to `@google/gemini-cli` (`gemini`), and also support `--runner agy` (`agy --disable-slash-commands --model ...`) or any stdin-compatible CLI via `--gemini-cmd` / `--llm-cmd`. To avoid repeating flags across stages, set `MATH2MD_RUNNER`, `MATH2MD_LLM_CMD`, `MATH2MD_MODEL`, and (optionally) `MATH2MD_ADAPTIVE_MODELS` once in your shell. Use `--dry-run` to inspect rendered `.prompt.txt` files and routing decisions without calling an LLM.

---

## Installation

### 1. Python Core (Required)

```bash
git clone https://github.com/emilio-montesdeoca/math2md.git
cd math2md

# Create and activate a virtual environment (recommended; required on PEP 668 Linux/macOS)
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate

# Core Python dependencies (PyMuPDF + pytest)
pip install -r requirements.txt

# Optional: verify your setup offline (requires no Node.js, network, or LLM CLI)
python -m pytest -v
```

### 2. LLM CLI Runner (Choose One — Needed for Stage 1 `vision` & Stage 3)

You do **not** need Node.js/`npm` unless you choose `@google/gemini-cli`. Pick whichever runner you have available:

- **Option A — Gemini CLI (default runner; requires Node.js 18+ / `npm`):**
  ```bash
  npm install -g @google/gemini-cli
  gemini   # run once to authenticate
  ```
- **Option B — Antigravity CLI (`agy`, no Node.js / `npm` required):**
  Pass `--runner agy` to Stages 1 and 3, or set your session defaults once (works across all stages and retries; `MATH2MD_ADAPTIVE_MODELS` also works with Gemini CLI and custom runners after copying [models.example.json](models.example.json) to `models.json`):
  ```powershell
  # Windows PowerShell
  $env:MATH2MD_RUNNER = "agy"
  # Optional: enable adaptive tier routing for Stages 1 & 3 (requires local models.json)
  $env:MATH2MD_ADAPTIVE_MODELS = "models.json"
  ```
  ```bash
  # macOS / Linux (bash/zsh)
  export MATH2MD_RUNNER=agy
  # Optional: enable adaptive tier routing for Stages 1 & 3 (requires local models.json)
  export MATH2MD_ADAPTIVE_MODELS=models.json
  ```
- **Option C — Any custom stdin-compatible LLM CLI:**
  ```bash
  # Pass via flags or set once via environment variables:
  # Windows PowerShell: $env:MATH2MD_RUNNER = "custom"; $env:MATH2MD_LLM_CMD = "my-cli --flag"
  export MATH2MD_RUNNER=custom
  export MATH2MD_LLM_CMD="my-cli --flag"
  ```

---

## End-to-End Examples

All commands run from the repository root with `.venv` activated. By default, `python -m math2md` runs Stages 0–5 in a single command (pass metadata once; stop cleanly at Stage 5 human QA, or report the exact failing stage and recovery command if anything breaks). You can use either `python -m math2md run <INPUT> ...` or the shorthand `python -m math2md <INPUT> ...`.

**Input modes (`.pdf` *or* `.tex`):** Pass either a `.pdf` (Examples 1 & 3) or a `.tex` file / TeX directory / arXiv `.tar.gz` (Example 2). Although Stage 0 still accepts `PDF + --tex-path` / `--download-tex` for compatibility, passing the `.tex` directly is strongly recommended whenever you have it—in `tex_source` mode, Stage 1 extracts from `.tex` (skipping PDF PNGs by default) and Stage 5 audits against the aligned `.tex` source so a mismatched PDF compilation can never desync the viewer.

If you set `MATH2MD_RUNNER` and (optionally) `MATH2MD_ADAPTIVE_MODELS` in Step 2 above, they apply automatically to every command below—you only need `--runner` / `--model` / `--adaptive-models <path|off>` for per-command overrides (see [models.example.json](models.example.json)).

### Example 1 — Full Scanned PDF from a Local Path (`papers/smith1984.pdf`)

```bash
# Run Stages 0–5 (auto-selects mineru if installed, otherwise vision OCR; attaches page PNGs for Tier C in Stage 3)
# and open the side-by-side QA viewer with overflow items included:
python -m math2md papers/smith1984.pdf --citekey smith1984 --offline --include-overflow --title "Sample Monograph" --author "Smith, A." --year 1984 --open

# After reviewing flagged formulas and clicking Export in the viewer (auto-detects
# Downloads/qa_decisions_smith1984.json and archives a copy into work/smith1984/qa_decisions.json),
# deliver work/smith1984/output/smith1984.md:
python -m math2md apply --citekey smith1984
# Optional: pass --output path/to/final.md to export the deliverable to a custom location
```

> **Optional flags:** Omit `--include-overflow` to cap Stage 5 at the 30-minute primary queue. `--title`, `--author`, and `--year` are also optional frontmatter overrides—Stage 0 auto-fills `title` and `author` only when a PDF has clean embedded metadata (many scanned PDFs do not) and never auto-detects `year`, so passing them explicitly keeps YAML frontmatter complete. To enable adaptive routing for a single run without setting `MATH2MD_ADAPTIVE_MODELS`, add `--adaptive-models models.json`.

### Example 2 — `.tex` Sources (arXiv `.tar.gz` Bundle or Local `.tex` + `.bbl`/`.bib`)

When you have an arXiv `.tar.gz` source bundle, TeX directory, or local `.tex` file (plus Pandoc or LaTeXML), pass it directly—no companion PDF, PyMuPDF, or `pdflatex` is required:

- **Stage 1** runs Pandoc/LaTeXML deterministically (0 PNGs rendered by default) and builds `work/<citekey>/tex_ref_map.json` by auto-discovering `.aux`, `.bbl`, and `.bib` files (including `\bibliography{...}` / `\addbibresource{...}` targets inside an arXiv `.tar.gz` or directory, or explicit `--aux` / `--bbl` / `--bib` paths). When no bibliography file exists, Pandoc citation syntax (`[@Key note]`, `[@K1; @K2]`) is cleaned deterministically to `[Key, note]` / `[K1; K2]` without ever inventing citation numbers. Without a `.aux` file, Pandoc flattens theorem/lemma/corollary numbering relative to the compiled PDF—pass `--aux` if exact PDF numbering is required, or review `stage3_clean.md` for internal consistency.
- **Stage 3** uses your configured LLM **by default** to normalize exotic LaTeX macros, theorem blockquotes, and residual Pandoc artifacts to [SPEC.md](SPEC.md), injecting only chunk-relevant `tex_ref_map.json` entries into `{{CONTEXT_HEADER}}` while forbidding unmapped number invention. Pass `--no-llm` to opt into fast, zero-LLM deterministic normalization for simpler `.tex` sources.
- **Stage 4** switches automatically from OCR heuristics to a **TeX conversion-risk profile** (`[SIC]` flags, unexpanded custom macros, Stage 3 math-token drift, and grouped unresolved labels).
- **Stage 5** pairs live KaTeX preview + editor on the left with the **aligned original `.tex` source** (macro-aware matching + highlighted line numbers) on the right.

```bash
# 1) Preferred: arXiv .tar.gz source bundle (auto-extracts main .tex + companion .bbl/.bib/.aux)
python -m math2md papers/2301.01234.tar.gz --citekey demo2024 --title "How to Read a Math Paper" --authors "Author, A.; Author, B." --year 2024 --open

# 2) Separate local .tex with explicit --bbl or --bib (or pass .tex alone for deterministic key cleanup)
python -m math2md papers/paper.tex --bbl papers/paper.bbl --citekey demo2024 --title "How to Read a Math Paper" --authors "Author, A.; Author, B." --year 2024 --open
# Using a BibTeX .bib file instead of .bbl (generates deterministic author-year labels, never invents numbers):
# python -m math2md papers/paper.tex --bib papers/refs.bib --citekey demo2024 --title "How to Read a Math Paper" --year 2024 --open

# Optional: zero-LLM deterministic normalization for simple .tex sources
# python -m math2md papers/paper.tex --citekey demo2024 --no-llm --title "How to Read a Math Paper" --year 2024 --open

# Deliver final work/demo2024/output/demo2024.md after Stage 5 review (or pass --output path/to/file.md)
python -m math2md apply --citekey demo2024
```

### Example 3 — Quick Smoke Run, Non-Consecutive Page Ranges & `--dry-run` (PDF, e.g. `1-2` or `2-3,7-8`)

`--pages` accepts single ranges (`"1-2"`), open-ended ranges (`"10-end"`), and **non-consecutive page blocks** (`"2-3,7-8"` or `"1-2,48"`—useful for extracting just the introduction and bibliography of a long monograph). Contiguous runs are batched separately so distant pages are never mixed in a single Vision OCR call, and Stages 4–5 preserve exact monotonic page anchors and navigation:

```bash
# Run Stages 0–5 on a page subset and open the side-by-side QA viewer
python -m math2md papers/2301.01234.pdf --citekey demo2023 --pages "2-3,7-8" --arxiv-id 2301.01234 --backend vision --open

# Optional: preview rendered prompts & adaptive tier routing without calling an LLM
python -m math2md papers/2301.01234.pdf --citekey demo2023 --pages "2-3,7-8" --arxiv-id 2301.01234 --backend vision --dry-run

# Deliver work/demo2023/output/demo2023.md after Stage 5 export:
python -m math2md apply --citekey demo2023
```

### Example 4 — Recovering from Stage 4 Hard Errors (Targeted Audit Retry)

If Stage 4 exits with code `1` (for example due to an unbalanced delimiter, a page anchor inside `$$ ... $$`, or suspected truncation), `math2md` stops immediately and prints the exact recovery command—re-running only the affected chunks while keeping cached healthy chunks untouched:

```bash
# Retry only chunks overlapping Stage 4 hard errors / CRITICAL / HIGH flags, then re-audit and build Stage 5 viewer
python -m math2md run --citekey smith1984 --from-stage 3 --retry-from-audit --open
# Optional: escalate retried chunks via your local adaptive tier map:
# python -m math2md run --citekey smith1984 --from-stage 3 --retry-from-audit --adaptive-models models.json --open
```

---

## Running the Pipeline (Unified CLI & Per-Stage Control)

All commands below run from the repository root (identical in Windows PowerShell, bash, and zsh). Every stage writes immutable artifacts under `work/<citekey>/`, so you can run the whole pipeline in one command **or** invoke/resume any stage independently.

### Unified Orchestrator (`python -m math2md`)
Runs Stages 0–5 sequentially (`run` is optional when passing an input path), supports partial slices via `--from-stage N --to-stage M`, exposes QA controls directly (`--qa-budget-min`, default `30`; `--include-overflow`), and auto-discovers `work/<citekey>/qa_decisions.json` in `apply`:

```bash
python -m math2md <input.pdf|paper.tex> --citekey smith1984 [options]
python -m math2md run --citekey smith1984 --from-stage 2 --to-stage 4
python -m math2md apply --citekey smith1984
```

### Stage 0 — Triage & Manifest
Profiles a PDF (image coverage, effective DPI, Type 3 bitmap fonts) or accepts a `.tex` file / directory / arXiv `.tar.gz` directly for TeX-only mode (no PyMuPDF required), optionally probes arXiv for `.tex` source, and writes `work/<citekey>/manifest.json`:

```bash
python -m scripts.stage0_triage path/to/paper.pdf --citekey smith1984 --pages "1-5"
# TeX-only mode: python -m scripts.stage0_triage path/to/paper.tex --citekey demo2024 --bbl path/to/paper.bbl
# Optional flags: --arxiv-id 2301.01234 --download-tex | --tex-path paper.tex | --aux/--bbl/--bib | --tier C | --offline
# Optional bibliographic metadata (populates Stage 3 YAML frontmatter; PDFs only auto-fill title/author when clean embedded metadata exists, and never auto-detect year):
#   --title "..." --author "Last, First" --authors "A; B" --year 1984 --venue "..." --doi "..." --mr-number "..." | --meta-json meta.json
```

### Stage 1 — Raw Extraction & Page PNGs
Auto-selects `tex` (Pandoc/LaTeXML—checked before rendering PNGs, with automatic PDF fallback if tools are missing) → `mineru` (local GPU) → `vision` (PyMuPDF 300–400 DPI PNGs + LLM CLI). In `tex` mode, page PNG rendering is skipped by default (pass `--render-pages` to opt in when a companion PDF exists). Use `--dry-run` first to inspect rendered prompts and model routing without invoking an LLM:

```bash
python -m scripts.stage1_extract --citekey smith1984 --backend vision --dry-run
python -m scripts.stage1_extract --citekey smith1984 --backend vision
# Optional flags: --backend auto|tex|mineru|vision | --render-pages | --dpi 400 | --batch-size 1 | --notation-file notation.txt | --layout-only
# Runner / routing flags: --runner gemini|agy|custom | --model <id> | --adaptive-models path/to/models.json | --retry-batches 2,4
```

### Stage 2 — Proof-Safe Semantic Chunking
Splits `stage1_raw.md` by formula density (`words + 4*$ + 12*$$`) snapped to Section / Theorem / Proof boundaries—never splitting mid-proof unless `--allow-split-long-proofs` is explicitly passed:

```bash
python -m scripts.stage2_chunk work/smith1984/stage1_raw.md --citekey smith1984
# Optional flags: --target-score 1200 --max-score 1800 --notation-file notation.txt
```

### Stage 3 — Verbatim Reconstruction & Math-Diff Logging
Cleans each chunk to conform to [SPEC.md](SPEC.md), logs token-level math retention diffs in `stage3_log.json`, and stitches `stage3_clean.md`. Page scans are attached automatically for Tier C PDFs (`--attach-images tier-c`). For `tex_source` inputs, Stage 3 uses the LLM by default to normalize exotic LaTeX macros and formatting, and supports opt-in `--no-llm` deterministic normalization:

```bash
python -m scripts.stage3_reconstruct --citekey smith1984 --dry-run
python -m scripts.stage3_reconstruct --citekey smith1984
# Optional flags: --no-llm (TeX sources only) | --runner gemini|agy|custom | --model <id> | --adaptive-models path/to/models.json
```

#### Opt-In Adaptive Model Routing & Environment Configuration
Standard runs stay single-model and deterministic by default. To route batches (Stage 1) and chunks (Stage 3) across four deterministic difficulty tiers (`light`, `standard`, `heavy`, `escalation`) using Stage 0–4 signals—with every tier, model, and triggering reason logged in `stage1_log.json` and `stage3_log.json`—copy [models.example.json](models.example.json) to `models.json` (gitignored), fill in the model IDs supported by your chosen CLI, and pass `--adaptive-models`:

```json
{
  "light": "gemini-2.5-flash-lite",
  "standard": "gemini-2.5-flash",
  "heavy": "gemini-2.5-pro",
  "escalation": "gemini-2.5-pro"
}
```

```bash
# 1. Copy the template and set model IDs supported by your LLM CLI:
cp models.example.json models.json

# 2. Preview deterministic tier assignments without calling an LLM:
python -m scripts.stage3_reconstruct --citekey smith1984 --adaptive-models models.json --dry-run
```

You may optionally nest `"stage1"` and `"stage3"` objects inside `models.json` to use separate per-stage tier maps. Note that `heavy` handles Tier C and formula-dense first passes, while `escalation` is reserved for retries after Stage 4 audit errors or Stage 1 anchor warnings—you may map `escalation` to a higher-reasoning model or reuse your `heavy` model ID. Environment variables (`MATH2MD_RUNNER`, `MATH2MD_LLM_CMD`, `MATH2MD_MODEL`, `MATH2MD_ADAPTIVE_MODELS`) apply uniformly to Stages 1 and 3:

```powershell
# PowerShell session example (optional — avoids repeating flags across stages)
$env:MATH2MD_RUNNER = "gemini"
$env:MATH2MD_ADAPTIVE_MODELS = "models.json"
```

### Stage 4 — Automated CI Gate & 30-Min Budgeted QA Queue
Checks exact monotonic page anchors (matching `manifest.selected_pages` with no missing or unexpected anchors), verbatim multi-paragraph duplicate blocks, balanced LaTeX delimiters, zero anchors inside `$$ ... $$`, epistemic tags (`[ILLEGIBLE]`, `[UNCERTAIN]`, `[SIC]`), raw Unicode math symbols inside LaTeX, non-blocking internal theorem/equation cross-reference warnings, and Stage 1→3 truncation/summarization guards. Exits `1` if any hard gate fails:

```bash
python -m scripts.stage4_audit work/smith1984/stage3_clean.md --raw work/smith1984/stage1_raw.md --manifest work/smith1984/manifest.json --qa-budget-min 30
```

If Stage 4 flags bad chunks or hard errors, re-run only the affected chunks in Stage 3 (with page PNGs attached automatically) and re-audit:

```bash
python -m scripts.stage3_reconstruct --citekey smith1984 --retry-from-audit work/smith1984/qa_queue.json
```

### Stage 5 — Targeted Side-by-Side Human QA & Final Sign-Off
Generates a local HTML viewer pairing live KaTeX previews with original page PNGs (in PDF mode) or aligned source `.tex` snippets (in TeX mode) (`j`/`k` navigate, `p` pass as-is, `e` apply edit, `f` flag; mutually exclusive verdict bar, unified live buffer for conflict-free overlapping edits, automatic PNG vertical auto-scroll/margin guide or TeX line highlighting, and draggable split-pane resizer). Per-item **Reviewer note** text is saved in `qa_decisions.json` for every verdict—use **Pass as-is** (not **Apply Edit**) if you only add a note without modifying the Markdown buffer; the export modal's **Overall Sign-Off Notes** field is what gets stamped into `<!-- QA_AUDIT_LOG -->` and `stage5_signoff.json`:

```bash
# Optional: backfill page_layout.json for an existing run without calling any LLM
python -m scripts.stage1_extract --citekey smith1984 --layout-only

# Build & open viewer (add --include-overflow if Stage 4 reported overflow flags)
python -m scripts.stage5_qa_viewer build --citekey smith1984 --open

# After exporting decisions from the viewer (auto-discovered from work/<citekey>/ or ~/Downloads/,
# or pass --decisions explicitly; external files are archived as a copy into work/<citekey>/qa_decisions.json),
# deliver work/<citekey>/output/<citekey>.md (or pass --output path/to/file.md):
python -m math2md apply --citekey smith1984
# Equivalent direct Stage 5 command:
# python -m scripts.stage5_qa_viewer apply --citekey smith1984 --decisions path/to/qa_decisions_smith1984.json --output path/to/smith1984.md
```

---

## Workspace Artifact Layout

```text
work/<citekey>/                  # All generated artifacts live inside work/ (gitignored)
├── manifest.json                # Stage 0: SHA-256, selected pages, origin, scan tier, companion TeX paths
├── triage_profile.json          # Stage 0: per-page DPI/text/font diagnostics
├── pages/page_XXX.png           # Stage 1: 300–400 DPI rendered page scans (PDF mode)
├── page_layout.json             # Stage 1: normalized PDF text/bbox lines for Stage 5 auto-scroll
├── stage1_raw.md                # Stage 1: raw LaTeX Markdown with <!-- p. X --> anchors
├── stage1_log.json              # Stage 1: extraction backend, batches, ref-map source, and routing log
├── tex_ref_map.json             # Stage 1 (TeX mode): deterministic label & citation map (.aux/.bbl/.bib/.tex)
├── stage2_chunks/               # Stage 2: chunks_index.json + chunk_XXX.md
├── stage3_chunks/               # Stage 3: per-chunk clean outputs (cached & resumable)
├── stage3_clean.md              # Stage 3: stitched Markdown with YAML frontmatter
├── stage3_log.json              # Stage 3: per-chunk math-token Jaccard & anomaly flags
├── qa_queue.json                # Stage 4: hard-gate report + primary/overflow QA queues
├── qa_viewer.html               # Stage 5: local side-by-side KaTeX vs. PNG/TeX QA viewer
├── qa_decisions.json            # Stage 5: archived copy of exported reviewer decisions
├── stage5_signoff.json          # Stage 5: structured sign-off record & epistemic counts
└── output/
    └── <citekey>.md             # Final deliverable: signed-off AI-ready Markdown with <!-- QA_AUDIT_LOG -->
```

---

## Development & Tests

See [SPEC.md](SPEC.md) for the `v0.1.0` Output Contract and [AGENTS.md](AGENTS.md) for contributor invariants. Run the offline verification suite (no network or live LLM calls required):

```bash
python -m pytest -v
```

### Development Note

Problem framing, mathematical fidelity invariants ([SPEC.md](SPEC.md), [AGENTS.md](AGENTS.md)), and final verification criteria were defined and audited by the author. Pipeline design and implementation were developed iteratively with AI coding agents (Gemini / Antigravity) under deterministic offline testing and manual review.

---

## Scope & Limitations

- **Faithful transcription, not mathematical verification:** `math2md` preserves source notation and flags suspected misprints (`[SIC]`); it does not verify proofs or silently fix equations.
- **Human sign-off is part of the pipeline:** Stage 4 catches structural and delimiter failures, not subtle semantic misreads—Stage 5 manual review remains required for research-grade outputs.
- **External OCR/LLM dependencies:** Scanned PDFs without `.tex` source rely on external Vision LLM CLIs or a local MinerU setup, and extraction quality depends on scan legibility.
- **Commutative diagrams & complex figures:** Non-text figures and diagrams are currently recorded as `<!-- figure: <caption or description> -->` placeholders (with relative asset or page links when available, per [SPEC.md](SPEC.md)). Complex commutative diagrams (e.g. `tikzcd`, `xymatrix`, or dense scanned diagrams) have not yet been thoroughly tested; dedicated diagram support is planned for future versions.
- **Canonical LaTeX Markdown target:** Outputs use standard `$...$` / `$$...$$` AMS-LaTeX intended for LLMs, KaTeX, VS Code, and Obsidian; GitHub's web GFM/MathJax renderer has known quirks with valid LaTeX constructs such as `\left\{`, `\|`, or multiple `_` inside inline math.
- **Copyright:** Users are responsible for complying with publisher terms; this repository contains no copyrighted papers or scan artifacts.

## License

MIT License — Copyright (c) 2026 Emilio Montes de Oca. See [LICENSE](LICENSE) for details.
