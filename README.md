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
    A["Input PDF / arXiv ID"] --> S0["Stage 0: Triage & Scope<br/>(.tex check, SHA-256 manifest, scan tier)"]
    S0 -- ".tex exists" --> TEX["Deterministic Path:<br/>Pandoc / LaTeXML"]
    S0 -- "PDF only" --> S1["Stage 1: Raw OCR Extraction<br/>(MinerU 2.5 or 300-DPI PNG + Vision LLM)"]
    TEX --> S2
    S1 --> S2["Stage 2: Adaptive Semantic Chunking<br/>(Formula density + proof boundaries)"]
    S2 --> S3["Stage 3: Faithful Reconstruction<br/>(Verbatim cleanup + SPEC.md contract)"]
    S3 --> S4["Stage 4: Automated Sanity Checks<br/>(Python CI gate + 30-min QA risk queue)"]
    S4 -- "Fail" --> S3
    S4 -- "Pass + Risk Report" --> S5["Stage 5: Targeted Human QA<br/>(Side-by-side PNG vs. KaTeX audit)"]
    S5 --> OUT["AI-Ready Markdown<br/>(with embedded QA_AUDIT_LOG)"]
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
  Pass `--runner agy` to Stages 1 and 3, or set it once for your shell session:
  ```powershell
  # Windows PowerShell
  $env:MATH2MD_RUNNER = "agy"
  ```
  ```bash
  # macOS / Linux (bash/zsh)
  export MATH2MD_RUNNER=agy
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

All commands run from the repository root with `.venv` activated. If you are using `agy` or a custom CLI instead of the default `gemini`, set `MATH2MD_RUNNER` once in your shell (see Step 2 above) or add `--runner agy` to Stages 1 and 3.

### Example 1 — Quick 2-Page Smoke Run (Local PDF + arXiv ID, Pages 1–2)

Stage 0 always takes a local PDF path for triage and PNG rendering; `--arxiv-id` probes arXiv for `.tex` source and records the identifier in frontmatter. Using `--pages "1-2"` with `--backend vision` lets you verify the full pipeline on two pages in a couple of minutes:

```bash
# 0. Profile pages 1–2 of your downloaded arXiv PDF and record its arXiv ID
python -m scripts.stage0_triage papers/2301.01234.pdf --citekey demo2023 --pages "1-2" --arxiv-id 2301.01234

# 1. Preview prompts with --dry-run, then run Vision OCR on pages 1–2
python -m scripts.stage1_extract --citekey demo2023 --backend vision --dry-run
python -m scripts.stage1_extract --citekey demo2023 --backend vision

# 2. Chunk semantically & 3. Reconstruct verbatim to SPEC.md
python -m scripts.stage2_chunk work/demo2023/stage1_raw.md --citekey demo2023
python -m scripts.stage3_reconstruct --citekey demo2023

# 4. Run deterministic CI gate & build QA queue
python -m scripts.stage4_audit work/demo2023/stage3_clean.md --raw work/demo2023/stage1_raw.md --manifest work/demo2023/manifest.json

# 5. Open side-by-side viewer, export qa_decisions.json to work/demo2023/, and write output/demo2023.md
python -m scripts.stage5_qa_viewer build --citekey demo2023 --open
python -m scripts.stage5_qa_viewer apply --citekey demo2023 --decisions work/demo2023/qa_decisions.json
```

> **TeX fast path tip:** If arXiv has `.tex` source and you have Pandoc or LaTeXML installed, pass `--download-tex` in Stage 0 and `--backend tex` in Stage 1 to convert the full `.tex` source deterministically (note that `.tex` conversion processes the entire paper rather than slicing to `--pages "1-2"`).

### Example 2 — Full Scanned PDF from a Local Path (`papers/smith1984.pdf`)

```bash
# 0. Profile the full local PDF offline and populate bibliographic frontmatter
python -m scripts.stage0_triage papers/smith1984.pdf --citekey smith1984 --offline --title "Sample Monograph" --author "Smith, A." --year 1984

# 1. Extract all pages (auto-selects mineru if installed, otherwise vision OCR + 300–400 DPI PNGs)
python -m scripts.stage1_extract --citekey smith1984 --backend auto

# 2. Proof-safe semantic chunking
python -m scripts.stage2_chunk work/smith1984/stage1_raw.md --citekey smith1984

# 3. Verbatim reconstruction (automatically attaches page PNGs for Tier C scans)
python -m scripts.stage3_reconstruct --citekey smith1984

# 4. Deterministic sanity audit + 30-minute budgeted QA queue
python -m scripts.stage4_audit work/smith1984/stage3_clean.md --raw work/smith1984/stage1_raw.md --manifest work/smith1984/manifest.json --qa-budget-min 30

# 5. Review flagged formulas side-by-side and deliver final output/smith1984.md
python -m scripts.stage5_qa_viewer build --citekey smith1984 --open
python -m scripts.stage5_qa_viewer apply --citekey smith1984 --decisions work/smith1984/qa_decisions.json
```

### Example 3 — Recovering from Stage 4 Hard Errors (Targeted Audit Retry)

If Stage 4 exits with code `1` (for example due to an unbalanced delimiter, a page anchor inside `$$ ... $$`, or suspected truncation), re-run only the affected chunks with page PNGs attached—cached healthy chunks stay untouched:

```bash
# Re-run only chunks overlapping Stage 4 hard errors / CRITICAL / HIGH flags
python -m scripts.stage3_reconstruct --citekey smith1984 --retry-from-audit work/smith1984/qa_queue.json
# Optional: escalate retried chunks via your local adaptive tier map:
# python -m scripts.stage3_reconstruct --citekey smith1984 --retry-from-audit work/smith1984/qa_queue.json --adaptive-models models.json

# Re-run Stage 4 to confirm all hard gates now pass
python -m scripts.stage4_audit work/smith1984/stage3_clean.md --raw work/smith1984/stage1_raw.md --manifest work/smith1984/manifest.json
```

---

## Running the Pipeline (Stages 0–5)

All commands below run from the repository root (identical in Windows PowerShell, bash, and zsh). Every stage writes immutable artifacts under `work/<citekey>/`, so you can inspect, re-run, or resume any stage independently.

### Stage 0 — Triage & Manifest
Profiles the PDF (image coverage, effective DPI, Type 3 bitmap fonts), optionally probes arXiv for `.tex` source, and writes `work/<citekey>/manifest.json`:

```bash
python -m scripts.stage0_triage path/to/paper.pdf --citekey smith1984 --pages "1-5"
# Optional flags: --arxiv-id 2301.01234 --download-tex | --tex-path paper.tex | --tier C | --offline
# Optional bibliographic metadata (populates Stage 3 YAML frontmatter):
#   --title "..." --author "Last, First" --year 1984 --venue "..." --doi "..." --mr-number "..." | --meta-json meta.json
```

### Stage 1 — Raw Extraction & Page PNGs
Auto-selects `tex` (Pandoc/LaTeXML) → `mineru` (local GPU) → `vision` (PyMuPDF 300–400 DPI PNGs + LLM CLI). Use `--dry-run` first to inspect rendered prompts and model routing without invoking an LLM:

```bash
python -m scripts.stage1_extract --citekey smith1984 --backend vision --dry-run
python -m scripts.stage1_extract --citekey smith1984 --backend vision
# Optional flags: --backend auto|tex|mineru|vision | --dpi 400 | --batch-size 1 | --notation-file notation.txt | --layout-only
# Runner / routing flags: --runner gemini|agy|custom | --model <id> | --adaptive-models path/to/models.json | --retry-batches 2,4
```

### Stage 2 — Proof-Safe Semantic Chunking
Splits `stage1_raw.md` by formula density (`words + 4*$ + 12*$$`) snapped to Section / Theorem / Proof boundaries—never splitting mid-proof unless `--allow-split-long-proofs` is explicitly passed:

```bash
python -m scripts.stage2_chunk work/smith1984/stage1_raw.md --citekey smith1984
# Optional flags: --target-score 1200 --max-score 1800 --notation-file notation.txt
```

### Stage 3 — Verbatim Reconstruction & Math-Diff Logging
Cleans each chunk to conform to [SPEC.md](SPEC.md), logs token-level math retention diffs in `stage3_log.json`, and stitches `stage3_clean.md`. Page scans are attached automatically for Tier C PDFs (`--attach-images tier-c`):

```bash
python -m scripts.stage3_reconstruct --citekey smith1984 --dry-run
python -m scripts.stage3_reconstruct --citekey smith1984
# Optional runner / routing flags: --runner gemini|agy|custom | --model <id> | --adaptive-models path/to/models.json
```

#### Opt-In Adaptive Model Routing & Environment Configuration
Standard runs stay single-model and deterministic by default. To route batches (Stage 1) and chunks (Stage 3) across four deterministic difficulty tiers (`light`, `standard`, `heavy`, `escalation`) using Stage 0–4 signals—with every tier, model, and triggering reason logged in `stage1_log.json` and `stage3_log.json`—copy [models.example.json](models.example.json) to `models.json` (gitignored), fill in the model IDs for your chosen CLI, and pass `--adaptive-models`:

```bash
# 1. Copy the template and set model IDs supported by your LLM CLI:
cp models.example.json models.json

# 2. Preview deterministic tier assignments without calling an LLM:
python -m scripts.stage3_reconstruct --citekey smith1984 --adaptive-models models.json --dry-run
```

A tier-map JSON defines `{"light": "...", "standard": "...", "heavy": "...", "escalation": "..."}` (and may optionally nest `"stage1"` and `"stage3"` overrides). Note that `heavy` handles Tier C and formula-dense first passes, while `escalation` is reserved for retries after Stage 4 audit errors or Stage 1 anchor warnings—you may map `escalation` to a higher-reasoning model or reuse your `heavy` model ID. Environment variables (`MATH2MD_RUNNER`, `MATH2MD_LLM_CMD`, `MATH2MD_MODEL`, `MATH2MD_ADAPTIVE_MODELS`) apply uniformly to Stages 1 and 3:

```powershell
# PowerShell session example (optional — avoids repeating flags across stages)
$env:MATH2MD_RUNNER = "gemini"
$env:MATH2MD_ADAPTIVE_MODELS = "models.json"
```

### Stage 4 — Automated CI Gate & 30-Min Budgeted QA Queue
Checks monotonic page anchors, balanced LaTeX delimiters, zero anchors inside `$$ ... $$`, epistemic tags (`[ILLEGIBLE]`, `[UNCERTAIN]`, `[SIC]`), raw Unicode math symbols inside LaTeX, non-blocking internal theorem/equation cross-reference warnings, and Stage 1→3 truncation/summarization guards. Exits `1` if any hard gate fails:

```bash
python -m scripts.stage4_audit work/smith1984/stage3_clean.md --raw work/smith1984/stage1_raw.md --manifest work/smith1984/manifest.json --qa-budget-min 30
```

If Stage 4 flags bad chunks or hard errors, re-run only the affected chunks in Stage 3 (with page PNGs attached automatically) and re-audit:

```bash
python -m scripts.stage3_reconstruct --citekey smith1984 --retry-from-audit work/smith1984/qa_queue.json
```

### Stage 5 — Targeted Side-by-Side Human QA & Final Sign-Off
Generates a local HTML viewer pairing live KaTeX previews with original page PNGs (`j`/`k` navigate, `p` pass as-is, `e` apply edit, `f` flag; mutually exclusive verdict bar, unified live buffer for conflict-free overlapping edits, automatic PNG vertical auto-scroll/pinpoint band, and draggable split-pane resizer):

```bash
# Optional: backfill page_layout.json for an existing run without calling any LLM
python -m scripts.stage1_extract --citekey smith1984 --layout-only

# Build & open viewer (add --include-overflow if Stage 4 reported overflow flags)
python -m scripts.stage5_qa_viewer build --citekey smith1984 --open

# After exporting qa_decisions.json from the viewer into work/smith1984/qa_decisions.json,
# apply edits and write the final deliverable to output/smith1984.md (override via --out-dir or --out):
python -m scripts.stage5_qa_viewer apply --citekey smith1984 --decisions work/smith1984/qa_decisions.json
```

---

## Workspace Artifact Layout

```text
output/
└── <citekey>.md            # Final deliverable: signed-off AI-ready Markdown with <!-- QA_AUDIT_LOG -->

work/<citekey>/             # Intermediate pipeline workspace (resumable & diffable)
├── manifest.json           # Stage 0: PDF SHA-256, selected pages, origin, scan tier
├── triage_profile.json     # Stage 0: per-page DPI/text/font diagnostics
├── pages/page_XXX.png      # Stage 1: 300–400 DPI rendered page scans
├── page_layout.json        # Stage 1: normalized PDF text/bbox lines for Stage 5 auto-scroll
├── stage1_raw.md           # Stage 1: raw LaTeX Markdown with <!-- p. X --> anchors
├── stage1_log.json         # Stage 1: extraction backend, batches, and routing log
├── stage2_chunks/          # Stage 2: chunks_index.json + chunk_XXX.md
├── stage3_chunks/          # Stage 3: per-chunk clean outputs (cached & resumable)
├── stage3_clean.md         # Stage 3: stitched Markdown with YAML frontmatter
├── stage3_log.json         # Stage 3: per-chunk math-token Jaccard & anomaly flags
├── qa_queue.json           # Stage 4: hard-gate report + primary/overflow QA queues
├── qa_viewer.html          # Stage 5: local side-by-side KaTeX vs. PNG QA viewer
└── stage5_signoff.json     # Stage 5: structured sign-off record & epistemic counts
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
- **Copyright:** Users are responsible for complying with publisher terms; this repository contains no copyrighted papers or scan artifacts.

## License

MIT License — Copyright (c) 2026 Emilio Montes de Oca. See [LICENSE](LICENSE) for details.
