"""Unified single-command CLI orchestrator for the math2md pipeline (stdlib-only).

Invokes the six decoupled stages (Stages 0–5) in sequence while preserving all
immutable on-disk artifacts under ``work/<citekey>/``. Every stage remains
independently runnable via ``python -m scripts.stageX_...``.

Usage:
    python -m math2md run papers/smith1984.pdf --citekey smith1984 --offline --title "..."
    python -m math2md papers/paper.tex --citekey demo2024 --title "..."
    python -m math2md run --citekey smith1984 --from-stage 3 --retry-from-audit
    python -m math2md apply --citekey smith1984
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Sequence

from math2md.contracts import PIPELINE_VERSION

STAGE_LABELS: dict[int, tuple[str, str]] = {
    0: ("scripts.stage0_triage", "Triage & Scope"),
    1: ("scripts.stage1_extract", "Raw Extraction"),
    2: ("scripts.stage2_chunk", "Semantic Chunking"),
    3: ("scripts.stage3_reconstruct", "Faithful Reconstruction"),
    4: ("scripts.stage4_audit", "Deterministic Sanity Audit"),
    5: ("scripts.stage5_qa_viewer", "QA Viewer Build"),
}


def _invoke_stage(stage_num: int, argv: list[str]) -> tuple[int, str | None]:
    """Run a decoupled stage entrypoint lazily in-process and normalize its exit status."""
    module_name, _ = STAGE_LABELS[stage_num]
    mod = importlib.import_module(module_name)
    try:
        rc = mod.main(argv)
        return (int(rc) if rc is not None else 0), None
    except SystemExit as exc:
        code = exc.code
        if code is None or code == 0:
            return 0, None
        if isinstance(code, int):
            return code, None
        return 1, str(code)


def _format_resume_hint(args: argparse.Namespace, failed_stage: int, work_root: Path) -> str:
    """Build a copy-pasteable recovery command tailored to the failed stage."""
    base = [f"python -m math2md run --citekey {args.citekey}"]
    if args.work_dir != "work":
        base.append(f"--work-dir {args.work_dir}")
    if args.runner:
        base.append(f"--runner {args.runner}")
    if args.model:
        base.append(f"--model {args.model}")
    if args.adaptive_models:
        base.append(f"--adaptive-models {args.adaptive_models}")
    if args.no_llm:
        base.append("--no-llm")

    if failed_stage == 4:
        retry_cmd = " ".join(
            [*base, "--from-stage 3 --retry-from-audit"]
        )
        return (
            f"  1) Inspect hard errors in {work_root / 'qa_queue.json'}\n"
            f"  2) Retry only affected Stage 3 chunks and re-audit:\n"
            f"     {retry_cmd}"
        )
    if failed_stage == 0:
        return "  Fix the Stage 0 input/flags above and re-run the same command."
    resume_cmd = " ".join([*base, f"--from-stage {failed_stage}"])
    return (
        f"  Completed artifacts remain cached in {work_root}.\n"
        f"  Resume from Stage {failed_stage} once resolved:\n"
        f"    {resume_cmd}"
    )


def _build_stage0_argv(args: argparse.Namespace) -> list[str]:
    if not args.input:
        raise SystemExit(
            "An input path (.pdf, .tex, TeX directory, or arXiv .tar.gz) is required when starting at Stage 0. "
            "To resume an existing workspace, pass --from-stage 1 (or higher)."
        )
    argv = [args.input, "--citekey", args.citekey, "--work-dir", args.work_dir]
    if args.pages and args.pages != "all":
        argv += ["--pages", args.pages]
    if args.arxiv_id:
        argv += ["--arxiv-id", args.arxiv_id]
    if args.download_tex:
        argv.append("--download-tex")
    if args.ignore_arxiv_tex:
        argv.append("--ignore-arxiv-tex")
    if args.tex_path:
        argv += ["--tex-path", args.tex_path]
    if args.aux:
        argv += ["--aux", args.aux]
    if args.bbl:
        argv += ["--bbl", args.bbl]
    if args.bib:
        argv += ["--bib", args.bib]
    if args.offline:
        argv.append("--offline")
    if args.tier:
        argv += ["--tier", args.tier]
    if args.notes:
        argv += ["--notes", args.notes]
    if args.title:
        argv += ["--title", args.title]
    for author in args.author or []:
        argv += ["--author", author]
    if args.authors:
        argv += ["--authors", args.authors]
    if args.year is not None:
        argv += ["--year", str(args.year)]
    if args.venue:
        argv += ["--venue", args.venue]
    if args.doi:
        argv += ["--doi", args.doi]
    if args.mr_number:
        argv += ["--mr-number", args.mr_number]
    if args.meta_json:
        argv += ["--meta-json", args.meta_json]
    return argv


def _build_stage1_argv(args: argparse.Namespace) -> list[str]:
    argv = [
        "--citekey",
        args.citekey,
        "--work-dir",
        args.work_dir,
        "--backend",
        args.backend,
        "--tex-tool",
        args.tex_tool,
    ]
    if args.tex_path:
        argv += ["--tex-path", args.tex_path]
    if args.aux:
        argv += ["--aux", args.aux]
    if args.bbl:
        argv += ["--bbl", args.bbl]
    if args.bib:
        argv += ["--bib", args.bib]
    if args.compile_aux:
        argv.append("--compile-aux")
    if args.mineru_cmd:
        argv += ["--mineru-cmd", args.mineru_cmd]
    if args.mineru_backend:
        argv += ["--mineru-backend", args.mineru_backend]
    if args.dpi:
        argv += ["--dpi", str(args.dpi)]
    if args.batch_size:
        argv += ["--batch-size", str(args.batch_size)]
    if args.render_pages:
        argv.append("--render-pages")
    if args.no_render_pages:
        argv.append("--no-render-pages")
    if args.force_render:
        argv.append("--force-render")
    if args.notation_hints:
        argv += ["--notation-hints", args.notation_hints]
    if args.notation_file:
        argv += ["--notation-file", args.notation_file]
    if args.runner:
        argv += ["--runner", args.runner]
    if args.gemini_cmd:
        argv += ["--gemini-cmd", args.gemini_cmd]
    if args.model:
        argv += ["--model", args.model]
    if args.adaptive_models:
        argv += ["--adaptive-models", args.adaptive_models]
    if args.timeout:
        argv += ["--timeout", str(args.timeout)]
    if args.max_retries is not None:
        argv += ["--max-retries", str(args.max_retries)]
    if args.force:
        argv.append("--force")
    if args.dry_run:
        argv.append("--dry-run")
    return argv


def _build_stage2_argv(args: argparse.Namespace, work_root: Path) -> list[str]:
    raw_md = work_root / "stage1_raw.md"
    argv = [
        str(raw_md),
        "--citekey",
        args.citekey,
        "--work-dir",
        args.work_dir,
    ]
    if args.target_score:
        argv += ["--target-score", str(args.target_score)]
    if args.max_score:
        argv += ["--max-score", str(args.max_score)]
    if args.allow_split_long_proofs:
        argv.append("--allow-split-long-proofs")
    if args.notation_hints:
        argv += ["--notation-hints", args.notation_hints]
    if args.notation_file:
        argv += ["--notation-file", args.notation_file]
    return argv


def _build_stage3_argv(args: argparse.Namespace, work_root: Path) -> list[str]:
    argv = [
        "--citekey",
        args.citekey,
        "--work-dir",
        args.work_dir,
        "--attach-images",
        args.attach_images,
    ]
    if args.no_llm:
        argv.append("--no-llm")
    if args.retry_from_audit:
        audit_path = (
            Path(args.retry_from_audit)
            if isinstance(args.retry_from_audit, str) and args.retry_from_audit != "__AUTO__"
            else (work_root / "qa_queue.json")
        )
        argv += ["--retry-from-audit", str(audit_path)]
    if args.runner:
        argv += ["--runner", args.runner]
    if args.gemini_cmd:
        argv += ["--gemini-cmd", args.gemini_cmd]
    if args.model:
        argv += ["--model", args.model]
    if args.adaptive_models:
        argv += ["--adaptive-models", args.adaptive_models]
    if args.timeout:
        argv += ["--timeout", str(args.timeout)]
    if args.max_retries is not None:
        argv += ["--max-retries", str(args.max_retries)]
    if args.force:
        argv.append("--force")
    if args.dry_run:
        argv.append("--dry-run")
    return argv


def _build_stage4_argv(args: argparse.Namespace, work_root: Path) -> list[str]:
    argv = [
        str(work_root / "stage3_clean.md"),
        "--raw",
        str(work_root / "stage1_raw.md"),
        "--manifest",
        str(work_root / "manifest.json"),
        "--qa-budget-min",
        str(args.qa_budget_min),
    ]
    return argv


def _build_stage5_build_argv(args: argparse.Namespace) -> list[str]:
    argv = [
        "build",
        "--citekey",
        args.citekey,
        "--work-dir",
        args.work_dir,
        "--context-lines",
        str(args.context_lines),
    ]
    if args.include_overflow:
        argv.append("--include-overflow")
    if args.embed_images:
        argv.append("--embed-images")
    if args.katex_dir:
        argv += ["--katex-dir", args.katex_dir]
    if args.open:
        argv.append("--open")
    return argv


def run_pipeline(args: argparse.Namespace) -> int:
    if args.from_stage > args.to_stage:
        raise SystemExit(
            f"--from-stage ({args.from_stage}) cannot be greater than --to-stage ({args.to_stage})."
        )

    work_root = Path(args.work_dir) / args.citekey
    stages = list(range(args.from_stage, args.to_stage + 1))
    total_steps = len(stages)
    completed: list[int] = []

    print(
        f"[math2md] Starting pipeline citekey={args.citekey} "
        f"stages={args.from_stage}..{args.to_stage} work_dir={work_root}"
    )

    for step_idx, stage_num in enumerate(stages, start=1):
        _, label = STAGE_LABELS[stage_num]
        print(f"\n=== [{step_idx}/{total_steps}] Stage {stage_num}: {label} ===", flush=True)

        if stage_num == 0:
            stage_argv = _build_stage0_argv(args)
        elif stage_num == 1:
            stage_argv = _build_stage1_argv(args)
        elif stage_num == 2:
            stage_argv = _build_stage2_argv(args, work_root)
        elif stage_num == 3:
            stage_argv = _build_stage3_argv(args, work_root)
        elif stage_num == 4:
            stage_argv = _build_stage4_argv(args, work_root)
        elif stage_num == 5:
            stage_argv = _build_stage5_build_argv(args)
        else:
            raise SystemExit(f"Unsupported stage number: {stage_num}")

        rc, err_msg = _invoke_stage(stage_num, stage_argv)
        if rc != 0:
            print("\n" + "=" * 64, file=sys.stderr)
            print(
                f"[math2md] FAILED at Stage {stage_num} ({label}) [exit={rc}]",
                file=sys.stderr,
            )
            if err_msg:
                print(f"Reason: {err_msg}", file=sys.stderr)
            done_str = ", ".join(f"Stage {s}" for s in completed) if completed else "none"
            print(f"Completed before failure: {done_str}", file=sys.stderr)
            print("Suggested next step:", file=sys.stderr)
            print(_format_resume_hint(args, stage_num, work_root), file=sys.stderr)
            print("=" * 64, file=sys.stderr)
            return rc

        completed.append(stage_num)

        # In --dry-run mode, stop cleanly after previewing LLM prompts if raw/clean output wasn't written
        if args.dry_run and stage_num == 1 and not (work_root / "stage1_raw.md").is_file():
            print(
                "\n[math2md] Dry-run preview completed after Stage 1 "
                "(no stage1_raw.md written). Re-run without --dry-run to execute OCR."
            )
            return 0
        if args.dry_run and stage_num == 3:
            print(
                "\n[math2md] Dry-run preview completed after Stage 3 "
                "(no stage3_clean.md written). Re-run without --dry-run to execute reconstruction."
            )
            return 0

    print("\n" + "=" * 64)
    print(f"[math2md] Completed Stages {stages[0]}..{stages[-1]} for citekey={args.citekey}.")
    if 5 in completed:
        viewer_path = work_root / "qa_viewer.html"
        apply_parts = [f"python -m math2md apply --citekey {args.citekey}"]
        if args.work_dir != "work":
            apply_parts.append(f"--work-dir {args.work_dir}")
        print(f"  1) Open and review flagged formulas in: {viewer_path}")
        print(
            f"  2) Export decisions from the viewer (Downloads/qa_decisions_{args.citekey}.json "
            "is auto-detected and archived into work/<citekey>/qa_decisions.json)"
        )
        print(f"  3) Deliver final {work_root / 'output' / (args.citekey + '.md')}:")
        print(f"       {' '.join(apply_parts)}")
    else:
        next_stage = stages[-1] + 1
        if next_stage <= 5:
            resume = f"python -m math2md run --citekey {args.citekey} --from-stage {next_stage}"
            if args.work_dir != "work":
                resume += f" --work-dir {args.work_dir}"
            print(f"  Continue with: {resume}")
    print("=" * 64)
    return 0


def run_apply_command(args: argparse.Namespace) -> int:
    argv = ["apply", "--citekey", args.citekey, "--work-dir", args.work_dir]
    if args.decisions:
        argv += ["--decisions", args.decisions]
    if args.audit_log_file:
        argv += ["--audit-log-file", args.audit_log_file]
    if args.out_dir:
        argv += ["--out-dir", args.out_dir]
    if args.out:
        argv += ["--out", args.out]
    if args.status:
        argv += ["--status", args.status]
    if args.reviewer:
        argv += ["--reviewer", args.reviewer]
    if args.notes is not None:
        argv += ["--notes", args.notes]
    if args.force:
        argv.append("--force")

    rc, err_msg = _invoke_stage(5, argv)
    if rc != 0:
        if err_msg:
            print(f"[math2md:apply] FAILED: {err_msg}", file=sys.stderr)
        return rc
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m math2md",
        description=(
            "math2md unified CLI: run Stages 0–5 in one command (default) or apply Stage 5 sign-off. "
            "Shorthand `python -m math2md <INPUT> --citekey ...` is equivalent to `python -m math2md run ...`."
        ),
    )
    p.add_argument(
        "--version",
        action="version",
        version=f"math2md {PIPELINE_VERSION}",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # Subcommand: run (default when omitted)
    pr = sub.add_parser(
        "run",
        help="Run pipeline Stages 0–5 in sequence (or a slice via --from-stage / --to-stage).",
    )
    pr.add_argument(
        "input",
        nargs="?",
        default=None,
        metavar="INPUT",
        help="Path to input .pdf, .tex, TeX directory, or arXiv .tar.gz (optional when --from-stage >= 1).",
    )
    pr.add_argument("--citekey", required=True, help="Stable identifier (e.g., smith1984).")
    pr.add_argument("--work-dir", default="work", help="Base working directory (default: work).")
    pr.add_argument(
        "--from-stage",
        type=int,
        choices=[0, 1, 2, 3, 4, 5],
        default=0,
        help="First stage to run (default: 0).",
    )
    pr.add_argument(
        "--to-stage",
        type=int,
        choices=[0, 1, 2, 3, 4, 5],
        default=5,
        help="Last stage to run (default: 5, stops after building qa_viewer.html).",
    )

    # Stage 0 options
    g0 = pr.add_argument_group("Stage 0 (Triage & Metadata)")
    g0.add_argument("--pages", default="all", help="1-indexed page selection (default: all).")
    g0.add_argument("--arxiv-id", default=None, help="Optional arXiv ID or URL to probe for .tex source.")
    g0.add_argument("--download-tex", action="store_true", help="Download arXiv .tex archive if available.")
    g0.add_argument("--ignore-arxiv-tex", action="store_true", help="Classify origin from PDF even if arXiv .tex exists.")
    g0.add_argument("--tex-path", default=None, help="Optional companion local .tex file, directory, or archive.")
    g0.add_argument("--aux", default=None, help="Optional companion LaTeX .aux file for exact label/citation numbers (TeX mode).")
    g0.add_argument("--bbl", default=None, help="Optional companion LaTeX .bbl file for exact bibliography labels (TeX mode).")
    g0.add_argument("--bib", default=None, help="Optional companion BibTeX .bib file for author-year citation labels (TeX mode).")
    g0.add_argument("--offline", action="store_true", help="Skip network requests to arXiv.")
    g0.add_argument("--tier", choices=["A", "B", "C"], default=None, help="Override auto-classified ScanTier.")
    g0.add_argument("--notes", default="", help="Optional notes stored in manifest.json.")
    g0.add_argument("--title", default=None, help="Paper title for YAML frontmatter.")
    g0.add_argument("--author", action="append", default=None, help="Repeatable author name ('Last, First').")
    g0.add_argument("--authors", default=None, help="Semicolon-separated author list ('A; B').")
    g0.add_argument("--year", type=int, default=None, help="Publication year.")
    g0.add_argument("--venue", default=None, help="Journal or series venue.")
    g0.add_argument("--doi", default=None, help="DOI identifier.")
    g0.add_argument("--mr-number", default=None, help="MathSciNet MR number.")
    g0.add_argument("--meta-json", default=None, help="JSON file with bibliographic metadata.")

    # Stage 1 options
    g1 = pr.add_argument_group("Stage 1 (Extraction)")
    g1.add_argument("--backend", choices=["auto", "tex", "mineru", "vision"], default="auto", help="Extraction backend (default: auto).")
    g1.add_argument("--tex-tool", choices=["auto", "pandoc", "latexml"], default="auto", help="TeX converter (default: auto).")
    g1.add_argument(
        "--compile-aux",
        action="store_true",
        help="Opt-in: run a sandboxed pdflatex pass (-no-shell-escape) to generate exact .aux ground truth in TeX mode (default: off).",
    )
    g1.add_argument("--mineru-cmd", default="mineru", help="MinerU CLI binary (default: mineru).")
    g1.add_argument("--mineru-backend", default=None, help="Optional MinerU -b backend override.")
    g1.add_argument("--dpi", type=int, default=0, help="PNG render DPI (0 = tier default).")
    g1.add_argument("--batch-size", type=int, default=0, help="Pages per Vision OCR call (0 = tier default).")
    g1.add_argument("--render-pages", action="store_true", help="Render companion PDF page PNGs even in tex mode.")
    g1.add_argument("--no-render-pages", action="store_true", help="Skip page PNG rendering for tex/mineru.")
    g1.add_argument("--force-render", action="store_true", help="Re-render existing page_XXX.png files.")
    g1.add_argument("--notation-hints", default="", help="Inline notation hints for Stages 1 & 2.")
    g1.add_argument("--notation-file", default=None, help="UTF-8 file with notation hints.")

    # Stage 2 options
    g2 = pr.add_argument_group("Stage 2 (Chunking)")
    g2.add_argument("--target-score", type=int, default=0, help="Target density score per chunk (0 = Stage 2 default).")
    g2.add_argument("--max-score", type=int, default=0, help="Max density score per chunk (0 = Stage 2 default).")
    g2.add_argument("--allow-split-long-proofs", action="store_true", help="Allow splitting very long proofs at paragraph breaks.")

    # Stage 3 & shared LLM options
    g3 = pr.add_argument_group("Stage 3 & Shared LLM Runner")
    g3.add_argument(
        "--no-llm",
        action="store_true",
        help="Opt-in deterministic Stage 3 normalization without LLM (TeX sources only; LLM normalization is the default).",
    )
    g3.add_argument("--attach-images", choices=["tier-c", "always", "never"], default="tier-c", help="Stage 3 page PNG attachment policy.")
    g3.add_argument(
        "--retry-from-audit",
        nargs="?",
        const="__AUTO__",
        default=None,
        metavar="QA_QUEUE_JSON",
        help="Retry only Stage 3 chunks flagged in qa_queue.json (defaults to work/<citekey>/qa_queue.json).",
    )
    g3.add_argument("--runner", choices=["gemini", "agy", "custom"], default=None, help="LLM CLI runner profile.")
    g3.add_argument("--gemini-cmd", "--llm-cmd", dest="gemini_cmd", default=None, help="Custom LLM CLI command.")
    g3.add_argument("--model", default=None, help="LLM model ID.")
    g3.add_argument("--adaptive-models", default=None, metavar="PATH", help="JSON tier-map path for adaptive model routing.")
    g3.add_argument("--timeout", type=int, default=300, help="Per-call LLM timeout in seconds (default: 300).")
    g3.add_argument("--max-retries", type=int, default=3, help="Max LLM retries per batch/chunk (default: 3).")
    g3.add_argument("--force", action="store_true", help="Ignore cached Stage 1/3 outputs and re-run.")
    g3.add_argument("--dry-run", action="store_true", help="Preview rendered prompts/routing without calling an LLM.")

    # Stage 4 & Stage 5 build options
    g45 = pr.add_argument_group("Stage 4 (Audit) & Stage 5 (Viewer Build)")
    g45.add_argument("--qa-budget-min", type=float, default=30.0, help="Human QA budget in minutes (default: 30.0).")
    g45.add_argument("--include-overflow", action="store_true", help="Include overflow items in qa_viewer.html.")
    g45.add_argument("--embed-images", action="store_true", help="Base64-embed page PNGs into qa_viewer.html.")
    g45.add_argument("--katex-dir", default=None, help="Local KaTeX dist/ directory for offline viewing.")
    g45.add_argument("--context-lines", type=int, default=6, help="Context lines around each QA item (default: 6).")
    g45.add_argument("--open", action="store_true", help="Open qa_viewer.html in the default browser once built.")

    # Subcommand: apply
    pa = sub.add_parser(
        "apply",
        help="Apply Stage 5 qa_decisions.json (auto-discovered in work/<citekey>/ or ~/Downloads/) and write work/<citekey>/output/<citekey>.md.",
    )
    pa.add_argument("--citekey", required=True, help="Paper citekey matching work/<citekey>/.")
    pa.add_argument("--work-dir", default="work", help="Base working directory (default: work).")
    pa.add_argument("--decisions", default=None, help="Path to exported qa_decisions.json (default: work/<citekey>/qa_decisions.json or ~/Downloads/ if matching).")
    pa.add_argument("--audit-log-file", default=None, help="Optional exported qa_audit_log.txt to stamp verbatim.")
    pa.add_argument("--out-dir", default=None, help="Output directory (default: work/<citekey>/output/).")
    pa.add_argument("--out", "--output", dest="out", default=None, help="Explicit output Markdown file path (default: work/<citekey>/output/<citekey>.md).")
    pa.add_argument("--status", choices=["raw", "auto-checked", "statements-verified", "full-verified"], default=None, help="Override qa_status.")
    pa.add_argument("--reviewer", default=None, help="Override reviewer name.")
    pa.add_argument("--notes", default=None, help="Override sign-off notes.")
    pa.add_argument(
        "--force",
        action="store_true",
        help="Bypass SHA-256, patch/decision consistency, and post-edit Stage 4 hard-gate checks.",
    )

    return p


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Allow both `python -m math2md run ...` and shorthand `python -m math2md <INPUT> --citekey ...`
    if raw_argv and raw_argv[0] not in ("run", "apply", "-h", "--help", "--version"):
        raw_argv = ["run", *raw_argv]

    parser = build_parser()
    args = parser.parse_args(raw_argv)
    if args.command == "run":
        return run_pipeline(args)
    if args.command == "apply":
        return run_apply_command(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
