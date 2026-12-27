"""Offline end-to-end smoke tests for the math2md pipeline (zero network/LLM calls)."""

from __future__ import annotations

import io
import json
import os
import re
import tarfile
from pathlib import Path

import pymupdf
import pytest

from math2md import gemini_cli, model_routing
from math2md.contracts import read_json, sha256_file, sha256_text
from scripts import (
    stage0_triage,
    stage1_extract,
    stage2_chunk,
    stage3_reconstruct,
    stage4_audit,
    stage5_qa_viewer,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_pdf(pdf_path: Path, num_pages: int = 3) -> Path:
    doc = pymupdf.open()
    for i in range(1, num_pages + 1):
        page = doc.new_page(width=595, height=842)
        page.insert_text(
            (72, 100),
            f"Page {i}: Theorem {i}.1. Let g be a real semisimple Lie algebra.\n"
            f"Proof. By induction on n >= {i}, the trace formula holds.",
            fontsize=12,
        )
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


# ---------------------------------------------------------------------------
# Stage 0: Triage & tex_path Fallback Behavior
# ---------------------------------------------------------------------------

def test_stage0_triage_and_tex_path_fallback(tmp_path: Path) -> None:
    pdf_path = _make_synthetic_pdf(tmp_path / "sample.pdf", num_pages=3)
    work_dir = tmp_path / "work"

    rc = stage0_triage.main(
        [
            str(pdf_path),
            "--citekey",
            "smith1984",
            "--offline",
            "--work-dir",
            str(work_dir),
        ]
    )
    assert rc == 0

    manifest_path = work_dir / "smith1984" / "manifest.json"
    profile_path = work_dir / "smith1984" / "triage_profile.json"
    assert manifest_path.is_file()
    assert profile_path.is_file()

    manifest = read_json(manifest_path)
    assert manifest["citekey"] == "smith1984"
    assert manifest["source_sha256"] == sha256_file(pdf_path)
    assert manifest["total_pages"] == 3
    assert manifest["selected_pages"] == [1, 2, 3]
    assert manifest["tex_path"] is None
    assert b"\r\n" not in manifest_path.read_bytes()

    # With --tex-path, Stage 0 records tex_path and Stage 1 auto-picks "tex"
    local_tex = tmp_path / "paper.tex"
    local_tex.write_text(
        r"\documentclass{article}\begin{document}Hello\end{document}" + "\n",
        encoding="utf-8",
        newline="\n",
    )
    rc2 = stage0_triage.main(
        [
            str(pdf_path),
            "--citekey",
            "smith1984_tex",
            "--tex-path",
            str(local_tex),
            "--offline",
            "--work-dir",
            str(work_dir),
        ]
    )
    assert rc2 == 0
    tex_manifest = read_json(work_dir / "smith1984_tex" / "manifest.json")
    assert tex_manifest["origin"] == "tex_source"
    assert tex_manifest["tex_path"] == str(local_tex.resolve())

    backend, warns = stage1_extract._pick_backend(
        "auto", tex_manifest, Path(tex_manifest["tex_path"]), "nonexistent_mineru_bin"
    )
    assert backend == "tex"
    assert warns == []

    # When origin='tex_source' has no local tex_source on disk, Stage 1 falls back cleanly
    missing_tex_manifest = dict(tex_manifest, tex_path=None)
    fallback_backend, fallback_warns = stage1_extract._pick_backend(
        "auto", missing_tex_manifest, None, "nonexistent_mineru_bin"
    )
    assert fallback_backend == "vision"
    assert any("tex_source_missing_fallback" in w for w in fallback_warns)


# ---------------------------------------------------------------------------
# Stage 2: Proof-Safe Density Chunking & Context Headers
# ---------------------------------------------------------------------------

def test_stage2_chunk_preserves_proofs_and_context_headers(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    raw_md = work_dir / "smith1984" / "stage1_raw.md"
    raw_md.parent.mkdir(parents=True, exist_ok=True)

    proof_para = (
        "Using the Cartan decomposition $\\mathfrak{g} = \\mathfrak{k} \\oplus \\mathfrak{p}$ "
        "and the invariant bilinear form $B(X, Y) = \\operatorname{tr}(\\operatorname{ad} X \\operatorname{ad} Y)$, "
        "we compute the spectral contribution for every root $\\alpha \\in \\Sigma^+$.\n\n"
        "$$\n\\int_{G/K} f(gK)\\,dg = \\sum_{\\gamma \\in \\Gamma} c_\\gamma \\Phi(\\gamma).\n$$\n"
    )

    content = (
        "<!-- p. 1 -->\n"
        "# 1. Introduction\n\n"
        + ("We review classical harmonic analysis on semisimple Lie groups with $\\mathfrak{g}$ and $G/K$. " * 25)
        + "\n\n"
        "<!-- p. 2 -->\n"
        "## 2. Main Theorem\n\n"
        "> **Theorem 2.1** *(p. 2)*. Let $\\mathfrak{g}$ be a real semisimple Lie algebra. Then\n"
        "> $$\n"
        "> \\dim H^1(\\Gamma, V) < \\infty. \\tag{2.1}\n"
        "> $$\n\n"
        "*Proof.* We divide the proof into several tightly linked steps.\n\n"
        + "\n\n".join(proof_para for _ in range(5))
        + "\nThis completes the argument. $\\square$\n\n"
        "<!-- p. 3 -->\n"
        "## 3. Concluding Remarks\n\n"
        + ("Further consequences follow for arithmetic quotients $\\Gamma \\backslash G / K$ and Hecke operators. " * 25)
        + "\n"
    )
    raw_md.write_text(content, encoding="utf-8", newline="\n")

    rc = stage2_chunk.main(
        [
            str(raw_md),
            "--citekey",
            "smith1984",
            "--work-dir",
            str(work_dir),
            "--min-score",
            "100",
            "--target-score",
            "260",
            "--max-score",
            "360",
            "--notation-hints",
            "\\mathfrak{g}: real semisimple Lie algebra",
        ]
    )
    assert rc == 0

    chunks_dir = work_dir / "smith1984" / "stage2_chunks"
    index = read_json(chunks_dir / "chunks_index.json")
    assert index["total_chunks"] >= 2

    proof_chunk_ids = []
    qed_chunk_ids = []
    for ch in index["chunks"]:
        ch_path = chunks_dir / ch["filename"]
        ch_bytes = ch_path.read_bytes()
        assert b"\r\n" not in ch_bytes
        ch_text = ch_bytes.decode("utf-8")
        assert ch["context_header"].startswith("[READ-ONLY CONTEXT")
        assert "\\mathfrak{g}: real semisimple Lie algebra" in ch["context_header"]
        if ch["index"] > 1:
            assert "Trailing Context" in ch["context_header"]
        if "*Proof.*" in ch_text:
            proof_chunk_ids.append(ch["chunk_id"])
        if r"$\square$" in ch_text:
            qed_chunk_ids.append(ch["chunk_id"])

    # Multi-paragraph proof must NOT be split across chunks by default
    assert proof_chunk_ids == qed_chunk_ids
    assert len(proof_chunk_ids) == 1


# ---------------------------------------------------------------------------
# Stage 4: Valid Overflow Fixture + Broken Hard-Gate Fixtures
# ---------------------------------------------------------------------------

def _valid_stage3_markdown() -> str:
    return (
        "---\n"
        'citekey: "smith1984"\n'
        'title: "Sample Paper"\n'
        'authors: ["A. Smith"]\n'
        "year: 1984\n"
        'venue: "Annals of Math"\n'
        "identifiers:\n"
        '  doi: ""\n'
        '  arxiv: ""\n'
        '  mr_number: ""\n'
        "source_provenance:\n"
        '  origin: "scanned_pdf"\n'
        '  scan_tier: "C"\n'
        '  source_sha256: "0" \n'
        '  pages_extracted: "1-2"\n'
        '  pipeline_version: "0.1.0"\n'
        '  ocr_engine: "pymupdf-400dpi + gemini-cli"\n'
        "notation_conventions:\n"
        '  - "\\\\mathfrak{g}: real semisimple Lie algebra"\n'
        'qa_status: "raw"\n'
        "---\n\n"
        "<!-- p. 1 -->\n"
        "# 1. Setup\n\n"
        "The fee is \\$5, and an inline matrix line break $a \\\\$ is balanced.\n"
        "Also $\\substack{a \\\\}$ has balanced braces even with a trailing linebreak.\n\n"
        "> **Theorem 1.1** *(p. 1)*. Let $\\mathfrak{g}$ be semisimple with $g \\in G$. Then\n"
        "> $$\n"
        "> \\int_0^1 x^{-1/2}\\,dx = 2 \\tag{1.1}\n"
        "> $$\n"
        "<!-- p. 2 -->\n"
        "<!-- split-display: p. 1 to p. 2 -->\n\n"
        "> **Lemma A.1** *(p. 2)*. The trace is finite.\n\n"
        "*Proof.* We observe [ILLEGIBLE: p.2, smudged exponent] in the second term,\n"
        "note [UNCERTAIN: p.2, \\mathfrak{g} vs g], and preserve the printed sign\n"
        "[SIC: p.2, source prints -1, likely +1]. $\\square$\n\n"
        "<!-- QA_AUDIT_LOG\n"
        "pipeline_version: 0.1.0\n"
        "citekey: smith1984\n"
        "qa_status: raw\n"
        "-->\n"
    )


def test_stage4_audit_valid_with_overflow_and_broken_gates(tmp_path: Path) -> None:
    work_paper = tmp_path / "work" / "smith1984"
    work_paper.mkdir(parents=True, exist_ok=True)

    valid_md = work_paper / "stage3_clean.md"
    valid_md.write_text(_valid_stage3_markdown(), encoding="utf-8", newline="\n")
    qa_out = work_paper / "qa_queue.json"

    # Tight 2.0-min budget forces overflow among CRITICAL/HIGH/MEDIUM flags
    rc = stage4_audit.main([str(valid_md), "--out", str(qa_out), "--qa-budget-min", "2.0"])
    assert rc == 0

    report = read_json(qa_out)
    assert report["passed_hard_gates"] is True
    assert report["hard_errors"] == []
    assert report["metrics"]["theorems_detected"] == 2
    assert report["metrics"]["explicit_flags"] == {
        "ILLEGIBLE": 1,
        "UNCERTAIN": 1,
        "SIC": 1,
    }
    budget = report["qa_budget_report"]
    assert budget["has_mid_to_high_overflow"] is True
    assert budget["overflow_count"] > 0

    all_items = report["primary_queue"] + report["overflow_queue"]
    categories = {it["category"] for it in all_items}
    assert {"flag_illegible", "flag_uncertain", "flag_sic", "cross_page_equation", "fraktur_collision"} <= categories
    # Every QA item must carry a real 1-based line number (never 0)
    assert all(it["line"] >= 1 for it in all_items)

    # Broken fixture A: unbalanced inline '$'
    bad_dollar_md = tmp_path / "bad_dollar.md"
    bad_dollar_md.write_text(
        "<!-- p. 1 -->\nBroken inline $x + y = z without closing delimiter.\n",
        encoding="utf-8",
        newline="\n",
    )
    rc_bad_dollar = stage4_audit.main([str(bad_dollar_md), "--out", str(tmp_path / "bad1.json")])
    assert rc_bad_dollar == 1
    bad1 = read_json(tmp_path / "bad1.json")
    assert bad1["passed_hard_gates"] is False
    assert any("Unbalanced inline '$'" in e for e in bad1["hard_errors"])

    # Broken fixture B: <!-- p. X --> placed inside $$ ... $$
    bad_anchor_md = tmp_path / "bad_anchor.md"
    bad_anchor_md.write_text(
        "<!-- p. 1 -->\n$$\nx = y\n<!-- p. 2 -->\n+ z\n$$\n",
        encoding="utf-8",
        newline="\n",
    )
    rc_bad_anchor = stage4_audit.main([str(bad_anchor_md), "--out", str(tmp_path / "bad2.json")])
    assert rc_bad_anchor == 1
    bad2 = read_json(tmp_path / "bad2.json")
    assert bad2["passed_hard_gates"] is False
    assert any("inside display math" in e for e in bad2["hard_errors"])
    assert any(it["category"] == "anchor_inside_math" for it in bad2["primary_queue"] + bad2["overflow_queue"])


# ---------------------------------------------------------------------------
# Stage 5: HTML QA Viewer Build (Overflow On/Off, KaTeX, Cross-Drive) & Apply
# ---------------------------------------------------------------------------

def test_stage5_build_and_apply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work_dir = tmp_path / "work"
    paper_dir = work_dir / "smith1984"
    pages_dir = paper_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    # Render mock PNGs from synthetic PDF
    pdf_path = _make_synthetic_pdf(tmp_path / "sample.pdf", num_pages=2)
    stage1_extract.render_selected_pages(pdf_path, [1, 2], pages_dir, dpi=72)

    stage3_md = paper_dir / "stage3_clean.md"
    stage3_md.write_text(_valid_stage3_markdown(), encoding="utf-8", newline="\n")
    qa_queue = paper_dir / "qa_queue.json"
    assert stage4_audit.main([str(stage3_md), "--out", str(qa_queue), "--qa-budget-min", "2.0"]) == 0
    audit = read_json(qa_queue)

    # Build primary-only viewer
    html_primary = paper_dir / "qa_viewer_primary.html"
    rc_b1 = stage5_qa_viewer.main(
        [
            "build",
            "--citekey",
            "smith1984",
            "--work-dir",
            str(work_dir),
            "--out",
            str(html_primary),
        ]
    )
    assert rc_b1 == 0
    html_text = html_primary.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert "function countUnescapedDD" in html_text
    assert "display-math-block" in html_text
    assert b"\r\n" not in html_primary.read_bytes()

    payload_match = re.search(
        r'<script id="qa-payload" type="application/json">(.*?)</script>',
        html_text,
        re.DOTALL,
    )
    assert payload_match is not None
    # Raw embedded script text MUST be directly valid RFC 8259 JSON (no manual unescaping)
    payload_primary = json.loads(payload_match.group(1))
    assert payload_primary["include_overflow"] is False
    assert payload_primary["base_epistemic"] == {"ILLEGIBLE": 1, "UNCERTAIN": 1, "SIC": 1}
    assert len(payload_primary["items"]) == len(audit["primary_queue"])
    assert "1" in payload_primary["page_images"] and "2" in payload_primary["page_images"]

    # Build viewer with --include-overflow
    html_ovf = paper_dir / "qa_viewer_overflow.html"
    rc_b2 = stage5_qa_viewer.main(
        [
            "build",
            "--citekey",
            "smith1984",
            "--work-dir",
            str(work_dir),
            "--out",
            str(html_ovf),
            "--include-overflow",
        ]
    )
    assert rc_b2 == 0
    ovf_match = re.search(
        r'<script id="qa-payload" type="application/json">(.*?)</script>',
        html_ovf.read_text(encoding="utf-8"),
        re.DOTALL,
    )
    assert ovf_match is not None
    payload_ovf = json.loads(ovf_match.group(1))
    assert payload_ovf["include_overflow"] is True
    assert len(payload_ovf["items"]) == len(audit["primary_queue"]) + len(audit["overflow_queue"])

    # Verify cross-drive relpath fallback returns file:// URI cleanly
    def _raise_cross_drive(*_args, **_kwargs):
        raise ValueError("path is on mount 'D:', start on mount 'C:'")

    monkeypatch.setattr(os.path, "relpath", _raise_cross_drive)
    uri = stage5_qa_viewer._image_src_for_html(pages_dir / "page_001.png", paper_dir, embed_images=False)
    assert uri.startswith("file:///")
    katex_tags = stage5_qa_viewer._katex_head_tags(tmp_path / "katex", paper_dir)
    assert "file:///" in katex_tags

    # Apply exported decisions JSON (one edit + one pass)
    first_item = payload_primary["items"][0]
    edited_snippet = first_item["context_markdown"].replace(
        "[ILLEGIBLE: p.2, smudged exponent]",
        "x^2",
    )
    decisions_path = paper_dir / "qa_decisions.json"
    decisions_payload = {
        "pipeline_version": "0.1.0",
        "citekey": "smith1984",
        "source_markdown": str(stage3_md.resolve()),
        "source_markdown_sha256": sha256_file(stage3_md),
        "include_overflow": False,
        "reviewer": "Hypatia",
        "qa_status": "statements-verified",
        "reviewed_at": "2026-01-15T12:00:00Z",
        "notes": "Verified theorem statement against scan.",
        "decisions": [
            {
                "item_id": first_item["item_id"],
                "risk": first_item["risk"],
                "page": first_item["page"],
                "line": first_item["line"],
                "in_primary_budget": True,
                "status": "edit",
                "note": "Resolved smudged exponent",
                "context_start_line": first_item["context_start_line"],
                "context_end_line": first_item["context_end_line"],
                "context_sha256": sha256_text(first_item["context_markdown"]),
                "edited_markdown": edited_snippet,
            }
        ],
    }
    decisions_path.write_text(json.dumps(decisions_payload, indent=2), encoding="utf-8", newline="\n")

    rc_apply = stage5_qa_viewer.main(
        [
            "apply",
            "--citekey",
            "smith1984",
            "--work-dir",
            str(work_dir),
            "--decisions",
            str(decisions_path),
        ]
    )
    assert rc_apply == 0

    final_md = tmp_path / "output" / "smith1984.md"
    assert final_md.is_file()
    assert b"\r\n" not in final_md.read_bytes()
    final_text = final_md.read_text(encoding="utf-8")
    assert 'qa_status: "statements-verified"' in final_text
    assert "<!-- QA_AUDIT_LOG" in final_text
    assert "reviewer: Hypatia" in final_text
    assert "stage5_applied_edits: 1" in final_text
    assert "remaining_epistemic_illegible: 0" in final_text
    assert "remaining_epistemic_uncertain: 1" in final_text
    assert "remaining_epistemic_sic: 1" in final_text
    assert "qa_has_mid_to_high_overflow: true" in final_text

    signoff_log = read_json(paper_dir / "stage5_signoff.json")
    assert signoff_log["output_markdown"] == str(final_md.resolve())
    assert signoff_log["remaining_epistemic"] == {"ILLEGIBLE": 0, "UNCERTAIN": 1, "SIC": 1}

    # Verify --out-dir override delivers cleanly into a custom folder
    custom_out_dir = tmp_path / "delivered"
    assert stage5_qa_viewer.main(
        [
            "apply",
            "--citekey",
            "smith1984",
            "--work-dir",
            str(work_dir),
            "--decisions",
            str(decisions_path),
            "--out-dir",
            str(custom_out_dir),
        ]
    ) == 0
    assert (custom_out_dir / "smith1984.md").is_file()


# ---------------------------------------------------------------------------
# Stage 1 & Stage 3 Unit Tests: Prompts, Frontmatter, Tar Safety, Windows CLI
# ---------------------------------------------------------------------------

def test_stage1_and_stage3_prompt_placeholders_and_frontmatter(tmp_path: Path) -> None:
    s1_template = (REPO_ROOT / "prompts" / "stage1_vision_ocr.txt").read_text(encoding="utf-8")
    rendered_s1 = stage1_extract._render_vision_prompt(
        s1_template,
        batch_pages=[1, 2],
        notation_hints=r"\mathfrak{g}: real semisimple Lie algebra",
    )
    assert "{{" not in rendered_s1 and "}}" not in rendered_s1
    assert "1, 2" in rendered_s1
    assert r"\mathfrak{g}: real semisimple Lie algebra" in rendered_s1

    s3_template = (REPO_ROOT / "prompts" / "stage3_reconstruct.txt").read_text(encoding="utf-8")
    assert r"\[...\]" in s3_template
    rendered_s3 = stage3_reconstruct.render_reconstruct_prompt(
        s3_template,
        context_header="[READ-ONLY CONTEXT]\nActive Section: # 1. Intro",
        chunk_pages=[1, 2],
        raw_chunk="<!-- p. 1 -->\nLet $x \\in \\mathbb{R}$.",
    )
    assert "{{" not in rendered_s3 and "}}" not in rendered_s3
    assert "p. 1–2 (1, 2)" in rendered_s3
    assert r"Let $x \in \mathbb{R}$." in rendered_s3

    fm = stage3_reconstruct.build_yaml_frontmatter(
        manifest={
            "citekey": "smith1984",
            "source_pdf": str(tmp_path / "smith1984.pdf"),
            "source_sha256": "a" * 64,
            "origin": "scanned_pdf",
            "scan_tier": "C",
            "total_pages": 10,
            "selected_pages": [1, 2, 3, 7, 8],
            "arxiv_id": "2301.01234",
        },
        chunks_index={
            "source_raw_sha256": "b" * 64,
            "total_chunks": 2,
            "notation_hints": r"\mathfrak{g}: Lie algebra",
        },
        generated_at="2026-01-15T00:00:00Z",
        model="test-model-std",
        ocr_engine="pymupdf-400dpi + gemini-cli",
    )
    assert "identifiers:" in fm
    assert '  arxiv: "2301.01234"' in fm
    assert "source_provenance:" in fm
    assert '  pages_extracted: "1-3, 7-8"' in fm
    assert '  ocr_engine: "pymupdf-400dpi + gemini-cli"' in fm
    assert "notation_conventions:" in fm
    assert 'qa_status: "raw"' in fm


def test_stage1_safe_extract_tar_rejects_traversal(tmp_path: Path) -> None:
    evil_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(evil_tar, "w:gz") as tf:
        info = tarfile.TarInfo(name="../extracted_evil/pwn.tex")
        data = b"evil"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    dest = tmp_path / "extracted"
    dest.mkdir()
    with pytest.raises(ValueError, match="Unsafe tar member"):
        stage1_extract._safe_extract_tar(evil_tar, dest)


def test_windows_cli_command_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    tokens = gemini_cli.split_cli_command(
        r'"C:\Program Files\nodejs\gemini.cmd" --flag "hello world" --single \'val\'',
        is_windows=True,
    )
    assert tokens == [
        r"C:\Program Files\nodejs\gemini.cmd",
        "--flag",
        "hello world",
        "--single",
        r"\'val\'",
    ]
    tokens2 = gemini_cli.split_cli_command(
        "gemini --flag \"hello world\" --other 'single arg'",
        is_windows=True,
    )
    assert tokens2 == ["gemini", "--flag", "hello world", "--other", "single arg"]

    monkeypatch.setattr(gemini_cli.shutil, "which", lambda name: r"C:\npm\gemini.cmd" if "gemini" in name else None)
    cmd = gemini_cli._resolve_command('gemini --sandbox "read only"', "test-model", ["--extra"])
    assert cmd[0] == r"C:\npm\gemini.cmd"
    assert "--sandbox" in cmd
    assert "read only" in cmd
    assert "-m" in cmd and "test-model" in cmd
    assert cmd[-1] == "--extra"

    # Does not duplicate -m if already passed in --gemini-cmd (non-override mode)
    cmd_custom_model = gemini_cli._resolve_command("gemini -m gemini-flash", "other-model", [])
    assert cmd_custom_model.count("-m") == 1
    assert "gemini-flash" in cmd_custom_model

    # Override replaces existing --model=... cleanly and uses --model for agy
    monkeypatch.setattr(gemini_cli.shutil, "which", lambda name: r"C:\bin\agy.cmd" if "agy" in name else None)
    cmd_agy = gemini_cli._resolve_command(
        "agy --disable-slash-commands --model=test-model-light",
        "test-model-heavy",
        [],
        override_embedded_model=True,
    )
    assert cmd_agy[0] == r"C:\bin\agy.cmd"
    assert "--model" in cmd_agy
    assert "-m" not in cmd_agy
    assert "test-model-heavy" in cmd_agy
    assert "test-model-light" not in " ".join(cmd_agy)

    # Helpful error diagnostics when default 'gemini' CLI is missing from PATH
    monkeypatch.setattr(gemini_cli.shutil, "which", lambda name: r"C:\bin\agy.cmd" if "agy" in name else None)
    with pytest.raises(gemini_cli.GeminiCLIError, match="Detected 'agy' in PATH.*--runner agy"):
        gemini_cli._locate_executable("gemini")

    monkeypatch.setattr(gemini_cli.shutil, "which", lambda _name: None)
    with pytest.raises(gemini_cli.GeminiCLIError, match="Node.js.*--runner agy"):
        gemini_cli._locate_executable("gemini")


# ---------------------------------------------------------------------------
# Stage 5 Regression: Heavy LaTeX Backslashes & HTML-Sensitive Tokens in JSON
# ---------------------------------------------------------------------------

def test_stage5_viewer_json_payload_heavy_latex_and_script_tags(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    paper_dir = work_dir / "latexheavy"
    paper_dir.mkdir(parents=True, exist_ok=True)

    tricky_md = (
        "---\n"
        'citekey: "latexheavy"\n'
        'qa_status: "raw"\n'
        "---\n\n"
        "<!-- p. 1 -->\n"
        "> **Theorem 1.1** *(p. 1)*. Consider $\\alpha \\in \\mathfrak{g}$ and literal </script> text.\n"
        "> $$\n"
        "> \\begin{pmatrix} \\alpha & \\beta \\\\ \\gamma & \\delta \\end{pmatrix} = 0 \\tag{1.1}\n"
        "> $$\n"
        "<!-- p. 2 -->\n"
        "<!-- split-display: p. 1 to p. 2 -->\n"
        "Note [SIC: p.2, source prints \\alpha \\\\ \\mathfrak{g} </script> \u2028\u2029, likely \\beta].\n"
    )
    md_path = paper_dir / "stage3_clean.md"
    md_path.write_text(tricky_md, encoding="utf-8", newline="\n")
    qa_path = paper_dir / "qa_queue.json"
    assert stage4_audit.main([str(md_path), "--out", str(qa_path)]) == 0

    out_html = paper_dir / "qa_viewer.html"
    assert stage5_qa_viewer.main(
        ["build", "--citekey", "latexheavy", "--work-dir", str(work_dir), "--out", str(out_html)]
    ) == 0

    html_text = out_html.read_text(encoding="utf-8")
    match = re.search(
        r'<script id="qa-payload" type="application/json">(.*?)</script>',
        html_text,
        re.DOTALL,
    )
    assert match is not None
    raw_json = match.group(1)
    assert "</script>" not in raw_json
    assert "<!--" not in raw_json
    assert r"<\!--" not in raw_json
    assert "\u2028" not in raw_json and "\u2029" not in raw_json

    # Must parse cleanly as strict RFC 8259 JSON with zero pre-processing
    parsed = json.loads(raw_json)
    combined_contexts = "\n".join(it["context_markdown"] for it in parsed["items"])
    assert r"\alpha" in combined_contexts
    assert r"\mathfrak{g}" in combined_contexts
    assert r"\\" in combined_contexts
    assert "</script>" in combined_contexts
    assert "<!-- p. 1 -->" in combined_contexts


# ---------------------------------------------------------------------------
# Runner Profiles, Environment Variables & Effective Model Extraction
# ---------------------------------------------------------------------------

def test_runner_profiles_env_vars_and_model_flags() -> None:
    # Default public runner is gemini-cli without stale hardcoded model
    cfg_default = gemini_cli.resolve_runner_config(env={})
    assert cfg_default.runner == "gemini"
    assert cfg_default.display_name == "gemini-cli"
    assert cfg_default.model_flag == "-m"
    assert cfg_default.effective_model is None
    assert cfg_default.model_label == "cli-default"

    # Built-in agy runner profile (model-agnostic: delegates default to CLI)
    cfg_agy = gemini_cli.resolve_runner_config(runner="agy", env={})
    assert cfg_agy.runner == "agy"
    assert cfg_agy.display_name == "agy"
    assert cfg_agy.base_cmd == "agy --disable-slash-commands"
    assert cfg_agy.model_flag == "--model"
    assert cfg_agy.effective_model is None
    assert cfg_agy.model_label == "cli-default"
    assert cfg_agy.warnings == []

    # Auto-detects agy from --gemini-cmd, extracts --model, warns if slash-commands flag missing
    cfg_detected = gemini_cli.resolve_runner_config(
        gemini_cmd="agy --model test-model-heavy",
        env={},
    )
    assert cfg_detected.runner == "agy"
    assert cfg_detected.model_flag == "--model"
    assert cfg_detected.effective_model == "test-model-heavy"
    assert any("agy_missing_disable_slash_commands" in w for w in cfg_detected.warnings)

    # Env vars work cleanly and CLI --model overrides embedded & env model
    env_vars = {
        "MATH2MD_RUNNER": "agy",
        "MATH2MD_LLM_CMD": "agy --disable-slash-commands --model=test-model-light",
        "MATH2MD_MODEL": "test-model-std",
    }
    cfg_env = gemini_cli.resolve_runner_config(env=env_vars)
    assert cfg_env.effective_model == "test-model-light"  # embedded > env model

    cfg_cli_override = gemini_cli.resolve_runner_config(
        model="test-model-esc",
        env=env_vars,
    )
    assert cfg_cli_override.effective_model == "test-model-esc"
    assert cfg_cli_override.model_explicit is True


# ---------------------------------------------------------------------------
# Adaptive Model Routing: Stage 1 & Stage 3 Deterministic Tiers + Custom Maps
# ---------------------------------------------------------------------------

def test_adaptive_model_routing_stage1_and_stage3(tmp_path: Path) -> None:
    assert model_routing.load_routing_config(None, runner_name="gemini", env={}) is None
    assert model_routing.load_routing_config("false", runner_name="agy", env={}) is None

    # Bundled models.example.json template must load cleanly with all 4 tiers
    example_cfg = model_routing.load_routing_config(
        str(REPO_ROOT / "models.example.json"), env={}
    )
    assert example_cfg is not None
    for tier in model_routing.TIERS:
        assert example_cfg.model_for("stage1", tier)
        assert example_cfg.model_for("stage3", tier)

    # Non-existent paths or bare preset names fail with a clear JSON-path error
    with pytest.raises(ValueError, match="Adaptive models JSON file not found"):
        model_routing.load_routing_config("auto", runner_name="gemini", env={})
    with pytest.raises(ValueError, match="Adaptive models JSON file not found"):
        model_routing.load_routing_config("agy", runner_name="agy", env={})

    # Flat JSON tier map
    tier_map_path = tmp_path / "tier_map.json"
    tier_map_path.write_text(
        json.dumps(
            {
                "light": "model-light",
                "standard": "model-std",
                "heavy": "model-heavy",
                "escalation": "model-esc",
            }
        ),
        encoding="utf-8",
        newline="\n",
    )
    tier_cfg = model_routing.load_routing_config(str(tier_map_path), env={})
    assert tier_cfg is not None
    assert tier_cfg.source == str(tier_map_path.resolve())
    assert tier_cfg.model_for("stage1", "light") == "model-light"
    assert tier_cfg.model_for("stage3", "escalation") == "model-esc"

    # Custom JSON map with per-stage overrides
    custom_map_path = tmp_path / "models.json"
    custom_map_path.write_text(
        json.dumps(
            {
                "light": "m-light",
                "standard": "m-std",
                "heavy": "m-heavy",
                "escalation": "m-esc",
                "stage3": {"heavy": "m-s3-heavy"},
            }
        ),
        encoding="utf-8",
        newline="\n",
    )
    custom_cfg = model_routing.load_routing_config(str(custom_map_path), runner_name="gemini", env={})
    assert custom_cfg is not None
    assert custom_cfg.model_for("stage1", "heavy") == "m-heavy"
    assert custom_cfg.model_for("stage3", "heavy") == "m-s3-heavy"

    # Stage 1 deterministic tiers
    triage_pages = {
        1: {"page": 1, "effective_dpi": None, "image_coverage_ratio": 0.0, "type3_font_count": 0, "printable_ratio": 1.0, "text_char_count": 1200, "flags": []},
        2: {"page": 2, "effective_dpi": 300.0, "image_coverage_ratio": 0.99, "type3_font_count": 0, "printable_ratio": 1.0, "text_char_count": 900, "flags": ["full_page_raster"]},
        3: {"page": 3, "effective_dpi": 180.0, "image_coverage_ratio": 0.99, "type3_font_count": 0, "printable_ratio": 1.0, "text_char_count": 900, "flags": ["full_page_raster", "low_dpi"]},
    }
    d1_light = model_routing.route_stage1_batch([1], "A", triage_pages, tier_cfg)
    assert d1_light.tier == "light" and d1_light.model == "model-light"

    d1_std = model_routing.route_stage1_batch([2], "B", triage_pages, tier_cfg)
    assert d1_std.tier == "standard" and d1_std.model == "model-std"

    d1_heavy = model_routing.route_stage1_batch([2, 3], "B", triage_pages, tier_cfg)
    assert d1_heavy.tier == "heavy" and d1_heavy.model == "model-heavy"

    d1_esc = model_routing.route_stage1_batch(
        [2], "B", triage_pages, tier_cfg,
        prior_batch_warnings=["missing_page_anchors:[2]"],
        is_retry=True,
    )
    assert d1_esc.tier == "escalation" and d1_esc.model == "model-esc"

    # Stage 3 deterministic tiers
    d3_light = model_routing.route_stage3_chunk(
        {"pages": [1], "density_score": 320, "inline_math": 4, "display_math": 1, "warnings": []},
        "<!-- p. 1 -->\nBrief introductory prose with $x > 0$.\n",
        "A",
        triage_pages,
        tier_cfg,
    )
    assert d3_light.tier == "light"

    d3_std = model_routing.route_stage3_chunk(
        {"pages": [1, 2], "density_score": 900, "inline_math": 20, "display_math": 6, "warnings": []},
        "<!-- p. 1 -->\n> **Lemma 1.1** *(p. 1)*. Statement.\n",
        "B",
        triage_pages,
        tier_cfg,
    )
    assert d3_std.tier == "standard"

    d3_heavy = model_routing.route_stage3_chunk(
        {"pages": [2], "density_score": 1400, "inline_math": 50, "display_math": 20, "warnings": []},
        "<!-- p. 2 -->\nDense display equations.\n",
        "B",
        triage_pages,
        tier_cfg,
    )
    assert d3_heavy.tier == "heavy"

    d3_esc = model_routing.route_stage3_chunk(
        {"pages": [2], "density_score": 500, "inline_math": 5, "display_math": 1, "warnings": []},
        "<!-- p. 2 -->\nShort chunk retried from audit.\n",
        "B",
        triage_pages,
        tier_cfg,
        is_audit_retry=True,
    )
    assert d3_esc.tier == "escalation"


# ---------------------------------------------------------------------------
# End-to-End Mocked Stage 1 & Stage 3: Adaptive Logging & Cache Preservation
# ---------------------------------------------------------------------------

def test_stage1_and_stage3_adaptive_logging_and_cache_preservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in ("MATH2MD_RUNNER", "MATH2MD_LLM_CMD", "MATH2MD_MODEL", "MATH2MD_ADAPTIVE_MODELS"):
        monkeypatch.delenv(var, raising=False)

    tier_map_path = tmp_path / "models.json"
    tier_map_path.write_text(
        json.dumps(
            {
                "light": "model-light",
                "standard": "model-std",
                "heavy": "model-heavy",
                "escalation": "model-esc",
            }
        ),
        encoding="utf-8",
        newline="\n",
    )

    pdf_path = _make_synthetic_pdf(tmp_path / "paper.pdf", num_pages=2)
    work_dir = tmp_path / "work"
    assert stage0_triage.main(
        [str(pdf_path), "--citekey", "adapt1990", "--offline", "--work-dir", str(work_dir)]
    ) == 0

    # Stage 1 dry-run with agy + adaptive JSON tier map
    assert stage1_extract.main(
        [
            "--citekey", "adapt1990",
            "--work-dir", str(work_dir),
            "--backend", "vision",
            "--runner", "agy",
            "--adaptive-models", str(tier_map_path),
            "--batch-size", "1",
            "--dry-run",
        ]
    ) == 0
    assert (work_dir / "adapt1990" / "stage1_batches" / "batch_001.prompt.txt").is_file()

    # Mocked Stage 1 vision run (synthetic PDF has <150 chars/page -> Tier B -> standard)
    def _fake_s1_invoke(prompt, image_paths=None, **kwargs):
        page_m = re.search(r"TARGET PAGE NUMBERS[^\n]*\n(\d+)", prompt)
        pnum = int(page_m.group(1)) if page_m else 1
        model_used = kwargs.get("model") or "cli-default"
        return gemini_cli.GeminiRunResult(
            text=f"<!-- p. {pnum} -->\n# Section {pnum}\n\n"
                 + (f"Short intro text on page {pnum} with $x_{pnum} > 0$. " * 8),
            command=["agy", "--disable-slash-commands", "--model", model_used],
            retries_used=0,
            elapsed_sec=0.1,
            effective_model=model_used,
            runner_name="agy",
        )

    monkeypatch.setattr(stage1_extract, "invoke_gemini_cli", _fake_s1_invoke)
    assert stage1_extract.main(
        [
            "--citekey", "adapt1990",
            "--work-dir", str(work_dir),
            "--backend", "vision",
            "--runner", "agy",
            "--adaptive-models", str(tier_map_path),
            "--batch-size", "1",
        ]
    ) == 0

    s1_log = read_json(work_dir / "adapt1990" / "stage1_log.json")
    assert s1_log["tool_details"]["runner"] == "agy"
    assert s1_log["routing_policy"]["source"] == str(tier_map_path.resolve())
    assert all(b["model"] == "model-std" for b in s1_log["batches"])
    assert all(b["routing"]["tier"] == "standard" for b in s1_log["batches"])

    # Stage 2 chunking into 2 chunks
    raw_md = work_dir / "adapt1990" / "stage1_raw.md"
    assert stage2_chunk.main(
        [
            str(raw_md),
            "--citekey", "adapt1990",
            "--work-dir", str(work_dir),
            "--min-score", "30",
            "--target-score", "60",
            "--max-score", "90",
        ]
    ) == 0
    chunks_index = read_json(work_dir / "adapt1990" / "stage2_chunks" / "chunks_index.json")
    assert chunks_index["total_chunks"] == 2

    # Mocked Stage 3 initial adaptive run
    def _fake_s3_invoke(prompt, image_paths=None, **kwargs):
        m = re.search(r"RAW CHUNK TO RECONSTRUCT[^\n]*\n(.*?)\n\n\(If original", prompt, re.DOTALL)
        chunk_body = m.group(1).strip() if m else "<!-- p. 1 -->\nText."
        model_used = kwargs.get("model") or "cli-default"
        return gemini_cli.GeminiRunResult(
            text=chunk_body,
            command=["agy", "--disable-slash-commands", "--model", model_used],
            retries_used=0,
            elapsed_sec=0.1,
            effective_model=model_used,
            runner_name="agy",
        )

    monkeypatch.setattr(stage3_reconstruct, "invoke_gemini_cli", _fake_s3_invoke)
    assert stage3_reconstruct.main(
        [
            "--citekey", "adapt1990",
            "--work-dir", str(work_dir),
            "--runner", "agy",
            "--adaptive-models", str(tier_map_path),
        ]
    ) == 0

    s3_log1 = read_json(work_dir / "adapt1990" / "stage3_log.json")
    assert s3_log1["runner"] == "agy"
    assert s3_log1["routing_policy"]["source"] == str(tier_map_path.resolve())
    orig_chunk1_model = s3_log1["chunks"][0]["model"]
    orig_chunk1_routing = s3_log1["chunks"][0]["routing"]
    assert orig_chunk1_model == "model-light"

    clean_md = (work_dir / "adapt1990" / "stage3_clean.md").read_text(encoding="utf-8")
    assert 'ocr_engine: "pymupdf-300dpi + agy (model-std)"' in clean_md
    assert 'stage3_model: "model-light"' in clean_md

    # Partial retry of chunk 2 with a different model MUST preserve chunk 1's cached metadata
    assert stage3_reconstruct.main(
        [
            "--citekey", "adapt1990",
            "--work-dir", str(work_dir),
            "--runner", "agy",
            "--retry-chunks", "2",
            "--model", "model-esc",
        ]
    ) == 0
    s3_log2 = read_json(work_dir / "adapt1990" / "stage3_log.json")
    assert s3_log2["chunks"][0]["model"] == orig_chunk1_model
    assert s3_log2["chunks"][0]["routing"] == orig_chunk1_routing
    assert s3_log2["chunks"][1]["model"] == "model-esc"
    assert s3_log2["model"] == "adaptive (model-light, model-esc)"


# ---------------------------------------------------------------------------
# Bibliographic Metadata, Unicode-in-LaTeX & Cross-Ref Checks
# ---------------------------------------------------------------------------

def test_bibliographic_metadata_stage0_to_stage3_and_junk_filtering(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"

    # 1. PDF with TeX/scanner junk metadata -> rejected cleanly
    junk_pdf = tmp_path / "junk_meta.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 100), "Theorem 1. Sample text for metadata test.", fontsize=12)
    doc.set_metadata({"title": "TeX output 1995.03.14", "author": "dvips(k) 5.99"})
    doc.save(str(junk_pdf))
    doc.close()

    assert stage0_triage.main(
        [str(junk_pdf), "--citekey", "junk95", "--offline", "--work-dir", str(work_dir)]
    ) == 0
    m_junk = read_json(work_dir / "junk95" / "manifest.json")
    assert m_junk["title"] == ""
    assert m_junk["authors"] == []

    # Also verify extra scanner/editor junk patterns are rejected
    for bad_str in ("Microsoft Word - paper.doc", "Acrobat Distiller", "Scanned Image", "paper.pdf", "Untitled"):
        assert stage0_triage._is_sane_pdf_metadata(bad_str) is False

    # 2. PDF with sane metadata -> extracted while preserving 'Last, First' commas
    sane_pdf = tmp_path / "sane_meta.pdf"
    doc2 = pymupdf.open()
    page2 = doc2.new_page(width=595, height=842)
    page2.insert_text((72, 100), "Theorem 1. Convergence of Fourier integrals.", fontsize=12)
    doc2.set_metadata({
        "title": "How to read a math PDF?",
        "author": "Author, A. B.; Coauthor, C. D.",
    })
    doc2.save(str(sane_pdf))
    doc2.close()

    assert stage0_triage.main(
        [str(sane_pdf), "--citekey", "guide95", "--offline", "--work-dir", str(work_dir)]
    ) == 0
    m_sane = read_json(work_dir / "guide95" / "manifest.json")
    assert m_sane["title"] == "How to read a math PDF?"
    assert m_sane["authors"] == ["Author, A. B.", "Coauthor, C. D."]

    # 3. Explicit CLI repeatable --author / --authors (semicolon) + --meta-json -> Stage 3 YAML
    meta_json = tmp_path / "meta.json"
    meta_json.write_text(
        json.dumps({"venue": "Annals of Math", "mr_number": "MR0765432", "year": 1984}),
        encoding="utf-8",
        newline="\n",
    )
    assert stage0_triage.main(
        [
            str(junk_pdf),
            "--citekey", "serre84",
            "--offline",
            "--work-dir", str(work_dir),
            "--meta-json", str(meta_json),
            "--title", "Modular Forms & Galois Representations",
            "--author", "Serre, J.-P.",
            "--authors", "Tate, J.; Deligne, P.",
            "--doi", "10.1234/annals.1984",
        ]
    ) == 0
    m_cli = read_json(work_dir / "serre84" / "manifest.json")
    assert m_cli["authors"] == ["Serre, J.-P.", "Tate, J.", "Deligne, P."]
    assert m_cli["year"] == 1984
    assert m_cli["venue"] == "Annals of Math"
    assert m_cli["doi"] == "10.1234/annals.1984"
    assert m_cli["mr_number"] == "MR0765432"

    fm = stage3_reconstruct.build_yaml_frontmatter(
        manifest=m_cli,
        chunks_index={"source_raw_sha256": "c" * 64, "total_chunks": 1, "notation_hints": ""},
        generated_at="2026-01-15T00:00:00Z",
        model="test-model-std",
    )
    assert 'title: "Modular Forms & Galois Representations"' in fm
    assert 'authors: ["Serre, J.-P.", "Tate, J.", "Deligne, P."]' in fm
    assert "year: 1984" in fm
    assert 'venue: "Annals of Math"' in fm
    assert '  doi: "10.1234/annals.1984"' in fm
    assert '  mr_number: "MR0765432"' in fm


def test_unicode_math_in_latex_detection_without_prose_false_positives(tmp_path: Path) -> None:
    # Prose Unicode (Poincaré, Gödel, em-dash) must NOT trigger flags
    clean_prose_md = (
        "<!-- p. 1 -->\n"
        "Poincaré—Gödel duality holds for $x \\le y$ with $x \\in \\mathbb{R}$.\n"
    )
    diff_clean = stage3_reconstruct.compute_chunk_math_diff(clean_prose_md, clean_prose_md, [1])
    assert "unicode_math_symbols_in_latex" not in diff_clean.anomaly_flags

    p_clean = tmp_path / "clean_prose.md"
    p_clean.write_text(clean_prose_md, encoding="utf-8", newline="\n")
    rep_clean = stage4_audit.run_audit(p_clean)
    assert rep_clean.passed_hard_gates is True
    assert not any(
        it.category == "unicode_math_in_latex"
        for it in (rep_clean.primary_queue + rep_clean.overflow_queue)
    )

    # Raw Unicode math symbols inside $...$ / $$...$$ MUST trigger Stage 3 flag & Stage 4 MEDIUM item
    leaky_md = (
        "<!-- p. 1 -->\n"
        "Poincaré proved $x ≤ y$ and $v ∈ ℝ$ with $a × b$.\n"
        "$$\nα → β\n$$\n"
    )
    diff_leaky = stage3_reconstruct.compute_chunk_math_diff(leaky_md, leaky_md, [1])
    assert "unicode_math_symbols_in_latex" in diff_leaky.anomaly_flags

    p_leaky = tmp_path / "leaky_math.md"
    p_leaky.write_text(leaky_md, encoding="utf-8", newline="\n")
    rep_leaky = stage4_audit.run_audit(p_leaky)
    assert rep_leaky.passed_hard_gates is True  # non-blocking warning + MEDIUM risk item
    uni_items = [
        it for it in (rep_leaky.primary_queue + rep_leaky.overflow_queue)
        if it.category == "unicode_math_in_latex"
    ]
    assert len(uni_items) >= 2
    assert all(it.risk == "MEDIUM" for it in uni_items)
    assert any("Raw Unicode math symbol" in w for w in rep_leaky.warnings)


def test_stage4_internal_cross_reference_checks_dotted_classic_and_partial(tmp_path: Path) -> None:
    # 1. Dotted theorem & equation numbering (full doc vs partial extract)
    dotted_md = (
        "<!-- p. 1 -->\n"
        "> **Theorem 1.1** *(p. 1)*. First result.\n"
        "> $$\n"
        "> a = b \\tag{1.1}\n"
        "> $$\n\n"
        "<!-- p. 2 -->\n"
        "> **Theorem 1.3** *(p. 2)*. Third result.\n"
        "> $$\n"
        "> c = d \\tag{1.3}\n"
        "> $$\n\n"
        "By Theorem 1.1 and Eq. (1.1), plus missing Theorem 1.2, out-of-range Theorem 1.9, "
        "and missing Eq. (1.2). External refs Theorem 2.1 of [Ser73] and Equation (2.5) in [1] are valid.\n"
    )
    md_dotted = tmp_path / "dotted.md"
    md_dotted.write_text(dotted_md, encoding="utf-8", newline="\n")

    # Full-document audit (no partial manifest) flags Theorem 1.2, Theorem 1.9, Eq. (1.2)
    rep_full = stage4_audit.run_audit(md_dotted)
    assert rep_full.passed_hard_gates is True
    assert rep_full.metrics["unresolved_cross_refs"] == 3
    joined_full = "\n".join(rep_full.warnings)
    assert "Theorem 1.2" in joined_full
    assert "Theorem 1.9" in joined_full
    assert "(1.2)" in joined_full
    assert "Theorem 2.1" not in joined_full
    assert "(2.5)" not in joined_full
    # Cross-reference checks MUST NOT consume Stage 5 visual QA budget
    assert rep_full.qa_budget_report.scheduled_count == 0

    # Partial-page extract (2 of 20 pages) skips out-of-range Theorem 1.9, still flags in-range 1.2 & (1.2)
    partial_manifest = tmp_path / "manifest_partial.json"
    partial_manifest.write_text(
        json.dumps({"selected_pages": [1, 2], "total_pages": 20}),
        encoding="utf-8",
        newline="\n",
    )
    rep_partial = stage4_audit.run_audit(md_dotted, manifest_path=partial_manifest)
    assert rep_partial.passed_hard_gates is True
    assert rep_partial.metrics["unresolved_cross_refs"] == 2
    joined_partial = "\n".join(rep_partial.warnings)
    assert "Theorem 1.2" in joined_partial
    assert "(1.2)" in joined_partial
    assert "Theorem 1.9" not in joined_partial

    # 2. Classic single-integer numbering (`Theorem 1`, `Lemma 2`, skipping `of [1]` / `in [Ser73]`)
    classic_md = (
        "<!-- p. 1 -->\n"
        "> **Theorem 1** *(p. 1)*. Main theorem.\n\n"
        "> **Theorem 3** *(p. 1)*. Third theorem.\n\n"
        "> **Lemma 1** *(p. 1)*. First lemma.\n\n"
        "> **Lemma 3** *(p. 1)*. Third lemma.\n\n"
        "Combining Theorem 1, missing Theorem 2, missing Lemma 2, "
        "Theorem 4 of [1], and Lemma 5 in [Ser73] finishes the proof.\n"
    )
    md_classic = tmp_path / "classic.md"
    md_classic.write_text(classic_md, encoding="utf-8", newline="\n")
    rep_classic = stage4_audit.run_audit(md_classic)
    assert rep_classic.passed_hard_gates is True
    assert rep_classic.metrics["unresolved_cross_refs"] == 2
    joined_classic = "\n".join(rep_classic.warnings)
    assert "Theorem 2" in joined_classic
    assert "Lemma 2" in joined_classic
    assert "Theorem 4" not in joined_classic
    assert "Lemma 5" not in joined_classic


# ---------------------------------------------------------------------------
# QA Viewer v2: Coalescing, Layout Auto-Scroll, Linked Tags, Live-Buffer Patches
# ---------------------------------------------------------------------------

def test_stage4_coalesces_same_block_heuristics_and_keeps_epistemic_separate(tmp_path: Path) -> None:
    md_text = (
        "<!-- p. 1 -->\n"
        "> **Proposition 1** *(p. 1)*. Consider the 5-line display formula:\n"
        ">\n"
        "> $$\n"
        "> \\begin{aligned}\n"
        "> &F_{m}(t, -\\frac{h}{m}) = \\\\\n"
        "> &= \\sum_{k \\in \\mathbb{Z}^n} \\exp\\left(\\pi i t \\|k\\|^2\\right) + \\\\\n"
        "> &\\quad + \\frac{1}{2} \\mathfrak{g}'\n"
        "> \\end{aligned}\n"
        "> $$\n"
        ">\n"
        "> [SIC: p.1, source prints h, likely n] [UNCERTAIN: p.1, \\psi^2 vs \\psi]\n"
    )
    md_path = tmp_path / "coalesce.md"
    md_path.write_text(md_text, encoding="utf-8", newline="\n")

    report = stage4_audit.run_audit(md_path)
    assert report.passed_hard_gates is True
    all_items = report.primary_queue + report.overflow_queue

    # Display math triggered BOTH statement_sensitive_formula (HIGH) and long_multiline_display (MEDIUM),
    # so it MUST coalesce into ONE HIGH item recording both categories.
    formula_items = [it for it in all_items if it.category == "statement_sensitive_formula"]
    assert len(formula_items) == 1
    assert formula_items[0].risk == "HIGH"
    assert formula_items[0].end_line is not None and formula_items[0].end_line > formula_items[0].line
    assert set(formula_items[0].merged_categories) == {
        "statement_sensitive_formula",
        "long_multiline_display",
    }
    assert not any(it.category == "long_multiline_display" for it in all_items)

    # The two epistemic tags on the same line MUST remain separate CRITICAL items with distinct match_text
    sic_items = [it for it in all_items if it.category == "flag_sic"]
    unc_items = [it for it in all_items if it.category == "flag_uncertain"]
    assert len(sic_items) == 1
    assert len(unc_items) == 1
    assert sic_items[0].risk == "CRITICAL" and unc_items[0].risk == "CRITICAL"
    assert sic_items[0].match_text == "[SIC: p.1, source prints h, likely n]"
    assert unc_items[0].match_text == r"[UNCERTAIN: p.1, \psi^2 vs \psi]"


def test_stage1_layout_only_and_stage5_v2_pinpoint_and_document_patches(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    paper_dir = work_dir / "layout95"
    pages_dir = paper_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    # Create a 2-page PDF: page 1 has searchable text lines at distinct vertical coordinates;
    # page 2 is blank (no text layer -> exercises proportional Tier 3 fallback).
    pdf_path = tmp_path / "layout_sample.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((72, 120), "Section 1. Introduction and basic definitions.", fontsize=12)
    p1.insert_text((72, 420), "Proposition 1. For the Fourier kernel we have the expansion (15).", fontsize=12)
    p1.insert_text((72, 680), "Remark. This concludes the first section.", fontsize=12)
    doc.new_page(width=595, height=842)  # page 2 has no text layer
    doc.save(str(pdf_path))
    doc.close()

    assert stage0_triage.main(
        [str(pdf_path), "--citekey", "layout95", "--offline", "--work-dir", str(work_dir)]
    ) == 0

    # Stage 1 --layout-only extracts page_layout.json with 0 LLM calls
    assert stage1_extract.main(
        ["--citekey", "layout95", "--work-dir", str(work_dir), "--layout-only"]
    ) == 0
    layout_path = paper_dir / "page_layout.json"
    assert layout_path.is_file()
    layout_data = read_json(layout_path)
    assert layout_data["pages"]["1"]["source"] == "pdf_text"
    assert len(layout_data["pages"]["1"]["lines"]) >= 3
    assert layout_data["pages"]["2"]["source"] == "none"

    stage1_extract.render_selected_pages(pdf_path, [1, 2], pages_dir, dpi=72)

    stage3_md = paper_dir / "stage3_clean.md"
    stage3_text = (
        "---\n"
        'citekey: "layout95"\n'
        'title: "How to read a math PDF?"\n'
        'authors: ["A. Tester"]\n'
        "year: 1995\n"
        'venue: ""\n'
        "identifiers:\n"
        '  doi: ""\n'
        '  arxiv: ""\n'
        '  mr_number: ""\n'
        "source_provenance:\n"
        '  origin: "born_digital_pdf"\n'
        '  scan_tier: "A"\n'
        '  source_sha256: "0"\n'
        '  pages_extracted: "1-2"\n'
        '  pipeline_version: "0.1.0"\n'
        '  ocr_engine: "pymupdf-72dpi"\n'
        "notation_conventions: []\n"
        'qa_status: "raw"\n'
        "---\n\n"
        "<!-- p. 1 -->\n"
        "Section 1. Introduction and basic definitions.\n\n"
        "> **Proposition 1** *(p. 1)*. For the Fourier kernel we have the expansion:\n"
        ">\n"
        "> $$\n"
        "> \\varphi(x, t) = \\sum_k \\varphi_k(t) \\psi^2(x) \\tag{15}\n"
        "> $$\n\n"
        "[UNCERTAIN: p.1, \\psi^2 vs \\psi]\n\n"
        "Remark. This concludes the first section.\n\n"
        "<!-- p. 2 -->\n"
        "Intro text on page two.\n\n"
        "$$\n"
        "a_1 + a_2 = b_1\n"
        "$$\n\n"
        "[SIC: p.2, source prints b_1, likely b_2]\n"
    )
    stage3_md.write_text(stage3_text, encoding="utf-8", newline="\n")

    qa_queue = paper_dir / "qa_queue.json"
    assert stage4_audit.main([str(stage3_md), "--out", str(qa_queue)]) == 0

    out_html = paper_dir / "qa_viewer.html"
    assert stage5_qa_viewer.main(
        ["build", "--citekey", "layout95", "--work-dir", str(work_dir), "--include-overflow"]
    ) == 0
    html_text = out_html.read_text(encoding="utf-8")
    assert 'role="radiogroup"' in html_text
    assert 'id="split-resizer"' in html_text
    assert "computeDocumentPatches" in html_text

    payload_m = re.search(
        r'<script id="qa-payload" type="application/json">(.*?)</script>',
        html_text,
        re.DOTALL,
    )
    assert payload_m is not None
    payload = json.loads(payload_m.group(1))
    assert payload["source_lines"] == stage3_text.splitlines()

    items_by_cat = {it["category"]: it for it in payload["items"]}
    unc_item = items_by_cat["flag_uncertain"]
    sic_item = items_by_cat["flag_sic"]

    # Standalone epistemic tags immediately after $$ must link to the preceding display equation
    assert unc_item["linked_display_start_line"] is not None
    assert unc_item["linked_display_end_line"] is not None
    assert unc_item["linked_display_start_line"] < unc_item["line"]
    assert sic_item["linked_display_start_line"] is not None

    # Page 1 has PDF text layout -> exact 'matched' region near mid-page (~0.5)
    assert unc_item["scan_region"]["confidence"] == "matched"
    assert unc_item["scan_region"]["method"] == "pdf_text"
    assert 0.35 <= unc_item["scan_region"]["y_center"] <= 0.70

    # Page 2 has no text layer -> proportional fallback 'approx'
    assert sic_item["scan_region"]["confidence"] == "approx"
    assert sic_item["scan_region"]["method"] == "proportional"

    # Apply unified non-overlapping document_patches (even when two edited items have overlapping windows)
    orig_lines = stage3_text.splitlines()
    eq_line_idx = next(i for i, ln in enumerate(orig_lines, start=1) if r"\psi^2(x)" in ln)
    unc_line_idx = next(i for i, ln in enumerate(orig_lines, start=1) if "[UNCERTAIN:" in ln)
    decisions_path = paper_dir / "qa_decisions.json"
    decisions_payload = {
        "pipeline_version": "0.1.0",
        "citekey": "layout95",
        "source_markdown": str(stage3_md.resolve()),
        "source_markdown_sha256": sha256_file(stage3_md),
        "include_overflow": True,
        "reviewer": "Hypatia",
        "qa_status": "statements-verified",
        "reviewed_at": "2026-01-15T12:00:00Z",
        "notes": "Merged overlapping edits cleanly.",
        "document_patches": [
            {
                "start_line": eq_line_idx,
                "end_line": eq_line_idx,
                "original_lines": [orig_lines[eq_line_idx - 1]],
                "replacement_lines": [orig_lines[eq_line_idx - 1].replace(r"\psi^2", r"\psi")],
                "source_item_ids": [unc_item["item_id"]],
            },
            {
                "start_line": unc_line_idx,
                "end_line": unc_line_idx,
                "original_lines": [orig_lines[unc_line_idx - 1]],
                "replacement_lines": [],
                "source_item_ids": [unc_item["item_id"]],
            },
        ],
        "decisions": [
            {
                "item_id": unc_item["item_id"],
                "risk": "CRITICAL",
                "page": 1,
                "line": unc_item["line"],
                "in_primary_budget": True,
                "status": "edit",
                "note": "Confirmed \\psi from scan",
                "context_start_line": unc_item["context_start_line"],
                "context_end_line": unc_item["context_end_line"],
                "context_sha256": unc_item["context_sha256"],
                "edited_markdown": None,
            },
            {
                "item_id": sic_item["item_id"],
                "risk": "CRITICAL",
                "page": 2,
                "line": sic_item["line"],
                "in_primary_budget": True,
                "status": "pass",
                "note": "",
                "context_start_line": sic_item["context_start_line"],
                "context_end_line": sic_item["context_end_line"],
                "context_sha256": sic_item["context_sha256"],
                "edited_markdown": None,
            },
        ],
    }
    decisions_path.write_text(json.dumps(decisions_payload, indent=2), encoding="utf-8", newline="\n")

    assert stage5_qa_viewer.main(
        ["apply", "--citekey", "layout95", "--work-dir", str(work_dir), "--decisions", str(decisions_path)]
    ) == 0

    final_text = (tmp_path / "output" / "layout95.md").read_text(encoding="utf-8")
    assert r"\psi(x)" in final_text
    assert r"\psi^2(x)" not in final_text
    assert "[UNCERTAIN:" not in final_text
    assert "remaining_epistemic_uncertain: 0" in final_text
    assert "remaining_epistemic_sic: 1" in final_text

    # Mismatched original_lines MUST fail safely unless --force is passed
    bad_patches = [
        {
            "start_line": eq_line_idx,
            "end_line": eq_line_idx,
            "original_lines": ["WRONG LINE CONTENT"],
            "replacement_lines": ["SHOULD NOT APPLY"],
            "source_item_ids": ["QA-0001"],
        }
    ]
    with pytest.raises(SystemExit, match="Patch context mismatch"):
        stage5_qa_viewer.apply_document_patches(stage3_text, bad_patches, force=False)


def test_stage5_extract_balanced_context_prevents_orphan_dd_parity_flip() -> None:
    # Build a document where radius=6 around target line 11 lands right on:
    # - line 5: closing $$ of an unrelated preceding display block (prefix_dd is ODD)
    # - line 17: opening $$ of an unrelated trailing display block (window_dd would be EVEN!)
    lines = [
        "$$",               # 1  (eq1 open)
        "a_1 = b_1",        # 2
        "a_2 = b_2",        # 3
        "a_3 = b_3",        # 4
        "$$",               # 5  (eq1 close — old bug started right here!)
        "",                 # 6
        "Prose before.",    # 7
        "",                 # 8
        "$$",               # 9  (target eq2 open)
        "x = y + z",        # 10
        "\\quad + w",       # 11 (target_line)
        "$$",               # 12 (target eq2 close)
        "",                 # 13
        "Prose after.",     # 14
        "",                 # 15
        "Intro next:",      # 16
        "$$",               # 17 (eq3 open — old bug ended right here!)
        "c_1 = d_1",        # 18
        "$$",               # 19 (eq3 close)
    ]

    start, end, snippet = stage5_qa_viewer.extract_balanced_context(
        lines, target_line=11, radius=6, min_include_line=9, max_include_line=12
    )
    assert stage5_qa_viewer._count_dd(lines[: start - 1]) % 2 == 0
    assert stage5_qa_viewer._count_dd(lines[start - 1 : end]) % 2 == 0
    # Unrelated eq1 closing $$ (L5) and eq3 opening $$ (L17) must be trimmed out cleanly
    assert start == 6
    assert end == 16
    assert "x = y + z" in snippet
    assert not snippet.lstrip().startswith("$$")

    # Long (>15 lines) preceding display block cut mid-body before target must also stay balanced
    long_eq = ["$$"] + [f"t_{i} = {i}" for i in range(1, 18)] + ["$$"]  # lines 1..19
    long_doc = long_eq + ["", "Some prose.", "", "$$", "u = v", "$$"]  # target on line 24
    s2, e2, _ = stage5_qa_viewer.extract_balanced_context(
        long_doc, target_line=24, radius=8, min_include_line=23, max_include_line=25
    )
    assert stage5_qa_viewer._count_dd(long_doc[: s2 - 1]) % 2 == 0
    assert stage5_qa_viewer._count_dd(long_doc[s2 - 1 : e2]) % 2 == 0
    assert s2 == 20  # trimmed cleanly past line 19's closing $$

    # Verify JS parity guard is present in HTML template
    assert "function countPrefixDD" in stage5_qa_viewer.HTML_TEMPLATE
    assert "orphanLeadingDisplay" in stage5_qa_viewer.HTML_TEMPLATE


def test_stage5_pinpoint_band_covers_tall_multiline_display_equations() -> None:
    md_lines = [
        "<!-- p. 1 -->",
        "Proposition 2.1. Consider the following identity for the normalized kernel:",
        "",
        "$$",
        "\\begin{aligned}",
        "K(x, y) &= \\frac{1}{2\\pi} \\sum_{n=1}^{\\infty} \\frac{a_n(x)}{n^s} \\\\",
        "&\\quad + \\int_0^1 \\frac{f(t)}{1 + t^2}\\,dt \\tag{2.1}",
        "\\end{aligned}",
        "$$",
        "",
        "where the series converges absolutely on compact subsets.",
    ]
    page_spans = stage5_qa_viewer._build_page_line_spans(md_lines)

    # Simulate PyMuPDF text layout: prose above (0.18-0.21), fragmented 2-line equation with
    # tag (2.1) near top (0.24-0.26) and second row extending down to 0.39, prose below (0.42-0.45).
    layout_with_below = {
        "pages": {
            "1": {
                "page": 1,
                "source": "pdf_text",
                "lines": [
                    {"y0": 0.18, "y1": 0.21, "x0": 0.1, "x1": 0.9, "text": "Proposition 2.1. Consider the following identity for the normalized kernel:"},
                    {"y0": 0.24, "y1": 0.26, "x0": 0.2, "x1": 0.9, "text": "K(x, y) = 1/(2pi) sum a_n(x)/n^s (2.1)"},
                    {"y0": 0.32, "y1": 0.39, "x0": 0.25, "x1": 0.8, "text": "+ int f(t)/(1+t^2) dt"},
                    {"y0": 0.42, "y1": 0.45, "x0": 0.1, "x1": 0.9, "text": "where the series converges absolutely on compact subsets."},
                ],
            }
        }
    }

    region_full = stage5_qa_viewer.compute_item_scan_region(
        md_lines,
        page_spans,
        layout_with_below,
        page=1,
        target_start=4,
        target_end=9,
    )
    assert region_full is not None
    assert region_full["confidence"] == "matched"
    # Must span the full two-line equation (not stop at ~0.285 around the top tag line!)
    assert region_full["y0"] <= 0.22
    assert region_full["y1"] >= 0.40

    # Even without prose below (e.g. equation at bottom of page), tall display height floor applies
    layout_bottom_of_page = {
        "pages": {
            "1": {
                "page": 1,
                "source": "pdf_text",
                "lines": [
                    {"y0": 0.68, "y1": 0.71, "x0": 0.1, "x1": 0.9, "text": "Proposition 2.1. Consider the following identity for the normalized kernel:"},
                    {"y0": 0.74, "y1": 0.76, "x0": 0.2, "x1": 0.9, "text": "K(x, y) = 1/(2pi) sum a_n(x)/n^s (2.1)"},
                    {"y0": 0.82, "y1": 0.88, "x0": 0.25, "x1": 0.8, "text": "+ int f(t)/(1+t^2) dt"},
                ],
            }
        }
    }
    region_bottom = stage5_qa_viewer.compute_item_scan_region(
        md_lines[:-2],
        stage5_qa_viewer._build_page_line_spans(md_lines[:-2]),
        layout_bottom_of_page,
        page=1,
        target_start=4,
        target_end=9,
    )
    assert region_bottom is not None
    assert region_bottom["confidence"] == "matched"
    assert region_bottom["y0"] <= 0.74
    assert (region_bottom["y1"] - region_bottom["y0"]) >= 0.13


