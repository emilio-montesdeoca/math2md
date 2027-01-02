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
from math2md.contracts import read_json, sha256_file, sha256_text, write_json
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

def test_stage0_triage_and_tex_path_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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

    monkeypatch.setattr(
        stage1_extract.shutil,
        "which",
        lambda name: "/usr/bin/pandoc" if name == "pandoc" else None,
    )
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

    final_md = paper_dir / "output" / "smith1984.md"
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


def test_stage1_extract_via_tex_uses_absolute_output_path_across_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Simulate a relative work_root while .tex lives in a completely different directory
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    ext_dir = tmp_path / "downloads"
    ext_dir.mkdir()
    tex_file = ext_dir / "paper.tex"
    tex_file.write_text(
        r"\documentclass{article}\begin{document}$x + y = 1$\end{document}" + "\n",
        encoding="utf-8",
        newline="\n",
    )

    monkeypatch.chdir(repo_dir)
    monkeypatch.setattr(stage1_extract.shutil, "which", lambda name: "/usr/bin/pandoc" if name == "pandoc" else None)

    captured: dict[str, object] = {}

    def _fake_run(cmd, cwd=None, **_kwargs):
        captured["cmd"] = cmd
        captured["cwd"] = cwd
        out_idx = cmd.index("-o") + 1
        out_path = Path(cmd[out_idx])
        assert out_path.is_absolute(), f"Expected absolute -o path, got {out_path!r}"
        out_path.write_text("Let \\(x + y = 1\\).\n", encoding="utf-8", newline="\n")

        class _Proc:
            returncode = 0
            stderr = ""
            stdout = ""

        return _Proc()

    monkeypatch.setattr(stage1_extract.subprocess, "run", _fake_run)

    rel_work_root = Path("work") / "texdemo"
    md_out, details, _warns = stage1_extract.extract_via_tex(
        tex_source=tex_file,
        work_root=rel_work_root,
        selected_pages=[1, 2],
        tex_tool="pandoc",
    )
    assert Path(str(captured["cwd"])).resolve() == ext_dir.resolve()
    assert details["tex_tool"] == "pandoc"
    assert "<!-- p. 1 -->" in md_out
    assert "$x + y = 1$" in md_out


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

    final_text = (paper_dir / "output" / "layout95.md").read_text(encoding="utf-8")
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


def test_stage0_tex_only_and_invalid_extension(tmp_path: Path) -> None:
    tex_file = tmp_path / "sample_paper.tex"
    tex_file.write_text(
        r"\documentclass{article}\begin{document}Hello $x^2$.\end{document}" + "\n",
        encoding="utf-8",
        newline="\n",
    )
    work_dir = tmp_path / "work"
    args = stage0_triage.build_parser().parse_args(
        [
            str(tex_file),
            "--citekey",
            "texonly2024",
            "--work-dir",
            str(work_dir),
            "--title",
            "How to read a math PDF?",
            "--authors",
            "Hypatia; Euclid",
            "--year",
            "2024",
        ]
    )
    manifest, profile = stage0_triage.run_triage(args)
    assert manifest.origin == "tex_source"
    assert manifest.scan_tier == "A"
    assert manifest.source_pdf == ""
    assert manifest.tex_path == str(tex_file.resolve())
    assert manifest.total_pages is None
    assert manifest.selected_pages == [1]
    assert manifest.authors == ["Hypatia", "Euclid"]
    assert profile.pages == []

    # Unsupported non-PDF/non-TeX extension fails with a clean SystemExit (no raw PyMuPDF traceback)
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("not a pdf", encoding="utf-8", newline="\n")
    bad_args = stage0_triage.build_parser().parse_args(
        [str(bad_file), "--citekey", "badfile", "--work-dir", str(work_dir)]
    )
    with pytest.raises(SystemExit, match="Unsupported input file type"):
        stage0_triage.run_triage(bad_args)


def test_stage1_tex_checks_before_render_and_auto_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tex_file = tmp_path / "paper.tex"
    tex_file.write_text(
        r"\documentclass{article}\begin{document}Test $a+b=c$.\end{document}" + "\n",
        encoding="utf-8",
        newline="\n",
    )
    fake_pdf = tmp_path / "paper.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4\n")

    work_dir = tmp_path / "work"
    work_root = work_dir / "texcheck"
    work_root.mkdir(parents=True)
    write_json(
        work_root / "manifest.json",
        {
            "citekey": "texcheck",
            "source_pdf": str(fake_pdf),
            "source_sha256": "a" * 64,
            "total_pages": 3,
            "selected_pages": [1, 2, 3],
            "scan_tier": "A",
            "origin": "tex_source",
            "tex_path": str(tex_file),
        },
    )

    # 1. --backend auto falls back cleanly to vision when neither pandoc nor latexml is in PATH
    monkeypatch.setattr(stage1_extract.shutil, "which", lambda _name: None)
    backend, warns = stage1_extract._pick_backend(
        "auto",
        {"origin": "tex_source"},
        tex_file,
        "mineru",
        tex_tool="auto",
        has_pdf=True,
    )
    assert backend == "vision"
    assert any("tex_tool_missing_fallback" in w for w in warns)

    # 2. Explicit --backend tex fails BEFORE rendering any PNGs when pandoc/latexml are missing
    render_called = {"count": 0}

    def _boom_render(*_a, **_kw):
        render_called["count"] += 1
        raise AssertionError("render_selected_pages must not run when pandoc/latexml are missing")

    monkeypatch.setattr(stage1_extract, "render_selected_pages", _boom_render)
    s1_args = stage1_extract.build_parser().parse_args(
        ["--citekey", "texcheck", "--work-dir", str(work_dir), "--backend", "tex"]
    )
    with pytest.raises(SystemExit, match="pandoc.*latexml"):
        stage1_extract.run_stage1(s1_args)
    assert render_called["count"] == 0

    # 3. When pandoc exists, --backend tex skips PNG rendering by default (unless --render-pages is passed)
    monkeypatch.setattr(
        stage1_extract.shutil,
        "which",
        lambda name: "/usr/bin/pandoc" if name == "pandoc" else None,
    )

    def _fake_pandoc(cmd, cwd=None, **_kwargs):
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_text("Let $x = 1$.\n", encoding="utf-8", newline="\n")

        class _Proc:
            returncode = 0
            stderr = ""
            stdout = ""

        return _Proc()

    monkeypatch.setattr(stage1_extract.subprocess, "run", _fake_pandoc)
    log = stage1_extract.run_stage1(s1_args)
    assert log is not None
    assert log.backend == "tex"
    assert log.pages_dir is None
    assert render_called["count"] == 0


def test_stage3_no_llm_deterministic_and_clean_cli_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Deterministic normalization preserves math, fixes Unicode minus inside math, and converts theorem divs
    raw_pandoc = (
        "<!-- p. 1 -->\n\n"
        "::: {#thm:1 .theorem}\n"
        "**Theorem 1.1.** For all $x \\in \\mathbb{R}$, we have $x \u2212 1 < x$ and\n"
        "\\[\n"
        "a \u2212 b = c. \\tag{1.1}\n"
        "\\]\n"
        ":::\n\n"
        "::: proof\n"
        "*Proof.* Trivial. $\\square$\n"
        ":::\n"
    )
    norm = stage3_reconstruct.deterministic_normalize_tex_chunk(raw_pandoc)
    assert "> **Theorem 1.1.** For all $x \\in \\mathbb{R}$, we have $x - 1 < x$" in norm
    assert "> $$" in norm
    assert "> a - b = c. \\tag{1.1}" in norm
    assert "*Proof.* Trivial. $\\square$" in norm
    assert ":::" not in norm
    assert "\u2212" not in norm

    # End-to-end Stage 3 --no-llm on a tex_source manifest (requires zero LLM CLI)
    work_dir = tmp_path / "work"
    work_root = work_dir / "texdet"
    chunks_dir = work_root / "stage2_chunks"
    chunks_dir.mkdir(parents=True)
    write_json(
        work_root / "manifest.json",
        {
            "citekey": "texdet",
            "source_pdf": "",
            "source_sha256": "c" * 64,
            "total_pages": 1,
            "selected_pages": [1],
            "scan_tier": "A",
            "origin": "tex_source",
            "tex_path": str(tmp_path / "paper.tex"),
            "title": "Deterministic TeX Sample",
            "authors": ["Hypatia"],
            "year": 2024,
        },
    )
    chunk_file = chunks_dir / "chunk_001.md"
    chunk_file.write_text(raw_pandoc, encoding="utf-8", newline="\n")
    write_json(
        chunks_dir / "chunks_index.json",
        {
            "citekey": "texdet",
            "source_raw_sha256": "d" * 64,
            "total_chunks": 1,
            "notation_hints": "",
            "chunks": [
                {
                    "chunk_id": "chunk_001",
                    "index": 1,
                    "filename": "chunk_001.md",
                    "pages": [1],
                    "context_header": "",
                    "density_score": 40,
                    "inline_math_count": 2,
                    "display_math_count": 1,
                }
            ],
        },
    )

    s3_args = stage3_reconstruct.build_parser().parse_args(
        ["--citekey", "texdet", "--work-dir", str(work_dir), "--no-llm"]
    )
    log = stage3_reconstruct.run_stage3(s3_args)
    assert log is not None
    assert log.model == "deterministic-no-llm"
    assert log.runner == "none"
    assert (work_root / "stage3_clean.md").is_file()

    # --no-llm rejects non-TeX manifests
    write_json(
        work_root / "manifest.json",
        {
            "citekey": "texdet",
            "source_pdf": "scan.pdf",
            "source_sha256": "c" * 64,
            "total_pages": 1,
            "selected_pages": [1],
            "scan_tier": "C",
            "origin": "scanned_pdf",
        },
    )
    with pytest.raises(SystemExit, match="--no-llm is only supported for TeX sources"):
        stage3_reconstruct.run_stage3(s3_args)

    # GeminiCLIError in default LLM mode converts into a clean SystemExit (no raw traceback)
    monkeypatch.setattr(
        stage3_reconstruct,
        "invoke_gemini_cli",
        lambda **_kw: (_ for _ in ()).throw(gemini_cli.GeminiCLIError("Simulated missing CLI")),
    )
    s3_llm_args = stage3_reconstruct.build_parser().parse_args(
        ["--citekey", "texdet", "--work-dir", str(work_dir), "--force", "--runner", "gemini"]
    )
    with pytest.raises(SystemExit, match="Simulated missing CLI"):
        stage3_reconstruct.run_stage3(s3_llm_args)


def test_stage4_tex_source_unpaginated_vs_strict_pdf_gate(tmp_path: Path) -> None:
    md_path = tmp_path / "stage3_clean.md"
    raw_path = tmp_path / "stage1_raw.md"
    content = (
        "<!-- p. 1 -->\n\n"
        "> **Theorem 1.1** *(p. 1)*. Let $G$ be a group.\n"
        "> $$\n"
        "> |G| < \\infty. \\tag{1.1}\n"
        "> $$\n\n"
        "*Proof.* Clear. $\\square$\n"
    )
    raw_path.write_text(content, encoding="utf-8", newline="\n")
    md_path.write_text("---\ncitekey: \"demo\"\n---\n\n" + content, encoding="utf-8", newline="\n")

    # 1. TeX source with companion 5-page PDF manifest passes with explicit warning (not hard error)
    tex_manifest = tmp_path / "manifest_tex.json"
    write_json(
        tex_manifest,
        {
            "citekey": "demo",
            "origin": "tex_source",
            "total_pages": 5,
            "selected_pages": [1, 2, 3, 4, 5],
        },
    )
    rep_tex = stage4_audit.run_audit(md_path, raw_path=raw_path, manifest_path=tex_manifest)
    assert rep_tex.passed_hard_gates is True
    assert any("tex_source_unpaginated" in w for w in rep_tex.warnings)

    # 2. Scanned/born-digital PDF with the exact same missing pages MUST still hard-fail
    pdf_manifest = tmp_path / "manifest_pdf.json"
    write_json(
        pdf_manifest,
        {
            "citekey": "demo",
            "origin": "scanned_pdf",
            "total_pages": 5,
            "selected_pages": [1, 2, 3, 4, 5],
        },
    )
    rep_pdf = stage4_audit.run_audit(md_path, raw_path=raw_path, manifest_path=pdf_manifest)
    assert rep_pdf.passed_hard_gates is False
    assert any("Missing expected page anchors" in e for e in rep_pdf.hard_errors)

    # 3. TeX source STILL hard-fails on broken delimiters (never weakens syntax hard gates)
    broken_md = tmp_path / "stage3_broken.md"
    broken_md.write_text(
        "---\ncitekey: \"demo\"\n---\n\n<!-- p. 1 -->\n\n$$\nx + y\n",
        encoding="utf-8",
        newline="\n",
    )
    rep_broken = stage4_audit.run_audit(broken_md, manifest_path=tex_manifest)
    assert rep_broken.passed_hard_gates is False
    assert any("Unclosed display" in e for e in rep_broken.hard_errors)


def test_unified_cli_end_to_end_tex_and_failure_reporting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from math2md import cli as math2md_cli

    tex_file = tmp_path / "monograph.tex"
    tex_file.write_text(
        r"\documentclass{article}\begin{document}Hello $x+y=z$.\end{document}" + "\n",
        encoding="utf-8",
        newline="\n",
    )
    work_dir = tmp_path / "work"

    monkeypatch.setattr(
        stage1_extract.shutil,
        "which",
        lambda name: "/usr/bin/pandoc" if name == "pandoc" else None,
    )

    def _fake_pandoc(cmd, cwd=None, **_kwargs):
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_text(
            "::: {.theorem}\n**Theorem 1.** Let $x + y = z$.\n:::\n\n"
            "*Proof.* Immediate. $\\square$\n",
            encoding="utf-8",
            newline="\n",
        )

        class _Proc:
            returncode = 0
            stderr = ""
            stdout = ""

        return _Proc()

    monkeypatch.setattr(stage1_extract.subprocess, "run", _fake_pandoc)

    # 1. Shorthand invocation (omitting `run`) executes Stages 0..5 in one command
    rc = math2md_cli.main(
        [
            str(tex_file),
            "--citekey",
            "unif2024",
            "--work-dir",
            str(work_dir),
            "--no-llm",
            "--title",
            "How to read a math PDF?",
            "--authors",
            "Hypatia",
            "--year",
            "2024",
        ]
    )
    assert rc == 0
    work_root = work_dir / "unif2024"
    assert (work_root / "manifest.json").is_file()
    assert (work_root / "stage1_raw.md").is_file()
    assert (work_root / "stage3_clean.md").is_file()
    assert (work_root / "qa_queue.json").is_file()
    viewer_html = (work_root / "qa_viewer.html").read_text(encoding="utf-8")
    assert '"source_origin": "tex_source"' in viewer_html

    # 2. `apply` auto-discovers work/<citekey>/qa_decisions.json and writes work/<citekey>/output/<citekey>.md
    clean_sha = sha256_text((work_root / "stage3_clean.md").read_text(encoding="utf-8"))
    write_json(
        work_root / "qa_decisions.json",
        {
            "pipeline_version": "0.1.0",
            "citekey": "unif2024",
            "source_markdown_sha256": clean_sha,
            "reviewer": "Hypatia",
            "qa_status": "full-verified",
            "reviewed_at": "2026-01-15T12:00:00Z",
            "notes": "TeX unified smoke test.",
            "document_patches": [],
            "decisions": [],
        },
    )
    rc_apply = math2md_cli.main(["apply", "--citekey", "unif2024", "--work-dir", str(work_dir)])
    assert rc_apply == 0
    final_md = work_root / "output" / "unif2024.md"
    assert final_md.is_file()
    final_text = final_md.read_text(encoding="utf-8")
    assert 'qa_status: "full-verified"' in final_text
    assert "reviewer: Hypatia" in final_text

    # 3. Failure reporting: inject a Stage 4 hard error and resume with explicit `run --from-stage 4`
    (work_root / "stage3_clean.md").write_text(
        "---\ncitekey: \"unif2024\"\n---\n\n<!-- p. 1 -->\n\n$$\nunclosed\n",
        encoding="utf-8",
        newline="\n",
    )
    rc_fail = math2md_cli.main(
        ["run", "--citekey", "unif2024", "--work-dir", str(work_dir), "--from-stage", "4"]
    )
    assert rc_fail == 1
    captured = capsys.readouterr()
    assert "FAILED at Stage 4" in captured.err
    assert "--from-stage 3 --retry-from-audit" in captured.err


def test_stage4_left_right_escaped_braces_not_false_positive(tmp_path: Path) -> None:
    good_md = tmp_path / "good_braces.md"
    good_md.write_text(
        "---\ncitekey: \"braces\"\n---\n\n"
        "<!-- p. 1 -->\n\n"
        "$$\n"
        "\\max\\left\\{m_1, m_2 - j, \\frac{m_2 - j}{2}\\right\\} = \\max\\left\\{m_1, \\frac{m_2 - j}{2}\\right\\}.\n"
        "$$\n\n"
        "$$\n"
        "i = \\min\\left\\{v\\left(x + y\\right), v\\left(x - y\\right)\\right\\}.\n"
        "$$\n",
        encoding="utf-8",
        newline="\n",
    )
    rep_good = stage4_audit.run_audit(good_md)
    assert rep_good.passed_hard_gates is True
    assert rep_good.hard_errors == []

    # Truly unbalanced \left\{ without \right\} must still fail hard gate
    bad_md = tmp_path / "bad_braces.md"
    bad_md.write_text(
        "---\ncitekey: \"braces\"\n---\n\n"
        "<!-- p. 1 -->\n\n"
        "$$\n"
        "\\max\\left\\{m_1, m_2.\n"
        "$$\n",
        encoding="utf-8",
        newline="\n",
    )
    rep_bad = stage4_audit.run_audit(bad_md)
    assert rep_bad.passed_hard_gates is False
    assert any("Mismatched \\left (1) vs \\right (0)" in e for e in rep_bad.hard_errors)


def test_stage5_apply_auto_discovers_decisions_from_downloads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work_dir = tmp_path / "work"
    work_root = work_dir / "dltest"
    work_root.mkdir(parents=True)
    downloads_dir = tmp_path / "Downloads"
    downloads_dir.mkdir()

    clean_md = work_root / "stage3_clean.md"
    clean_md.write_text(
        "---\n"
        'citekey: "dltest"\n'
        'qa_status: "raw"\n'
        "---\n\n"
        "<!-- p. 1 -->\n\n"
        "Let $x = 1$.\n",
        encoding="utf-8",
        newline="\n",
    )
    clean_sha = sha256_file(clean_md)

    # Put a mismatched citekey file and a mismatched SHA file in Downloads — both must be ignored
    write_json(
        downloads_dir / "qa_decisions_other.json",
        {
            "citekey": "other_paper",
            "source_markdown_sha256": clean_sha,
            "reviewer": "Wrong",
            "qa_status": "full-verified",
            "decisions": [],
        },
    )
    write_json(
        downloads_dir / "qa_decisions_dltest_old.json",
        {
            "citekey": "dltest",
            "source_markdown_sha256": "0" * 64,
            "reviewer": "Stale",
            "qa_status": "full-verified",
            "decisions": [],
        },
    )
    # Matching file exported by the viewer into Downloads
    write_json(
        downloads_dir / "qa_decisions_dltest.json",
        {
            "pipeline_version": "0.1.0",
            "citekey": "dltest",
            "source_markdown_sha256": clean_sha,
            "reviewer": "Hypatia",
            "qa_status": "full-verified",
            "reviewed_at": "2026-01-20T10:00:00Z",
            "notes": "Auto-imported from Downloads.",
            "document_patches": [],
            "decisions": [],
        },
    )

    monkeypatch.setattr(stage5_qa_viewer, "_default_downloads_dir", lambda: downloads_dir)

    from math2md import cli as math2md_cli

    rc = math2md_cli.main(["apply", "--citekey", "dltest", "--work-dir", str(work_dir)])
    assert rc == 0

    # Imported into workspace and applied cleanly to work/dltest/output/dltest.md
    assert (work_root / "qa_decisions.json").is_file()
    out_md = work_root / "output" / "dltest.md"
    assert out_md.is_file()
    out_text = out_md.read_text(encoding="utf-8")
    assert 'qa_status: "full-verified"' in out_text
    assert "reviewer: Hypatia" in out_text
    assert "notes: Auto-imported from Downloads." in out_text


def test_stage4_tex_conversion_risk_profile_vs_pdf_ocr_profile(tmp_path: Path) -> None:
    tex_file = tmp_path / "paper.tex"
    tex_file.write_text(
        r"""\documentclass{article}
\newcommand{\myZ}{\mathbb{Z}}
\renewcommand{\Re}{\operatorname{Re}}
\begin{document}
\begin{theorem}
Let $\mathfrak{g}$ be a Lie algebra and $x \in \myZ$ with $\Re(s) > \frac{1}{2}$.
\begin{equation}\label{eq:synth_bound}
a + b = c.
\end{equation}
\end{theorem}
By \eqref{eq:synth_bound}, the bound holds.
\end{document}
""",
        encoding="utf-8",
        newline="\n",
    )

    work_dir = tmp_path / "work" / "texprof"
    (work_dir / "stage3_chunks").mkdir(parents=True)
    md_path = work_dir / "stage3_clean.md"
    raw_path = work_dir / "stage1_raw.md"

    body = (
        "<!-- p. 1 -->\n\n"
        "> **Theorem 1.1** *(p. 1)*. Let $\\mathfrak{g}$ be a Lie algebra and $g \\in G$ with "
        "$x \\in \\myZ$ and $\\Re(s) > \\frac{1}{2}$.\n"
        "> $$\n"
        "> \\begin{aligned}\n"
        "> A_1 &= x_1 \\\\\n"
        "> A_2 &= x_2 \\\\\n"
        "> A_3 &= x_3 \\\\\n"
        "> A_4 &= x_4\n"
        "> \\end{aligned}\n"
        "> $$\n\n"
        "By (eq:synth_bound), the bound holds [SIC: p.1, source prints +].\n"
    )
    raw_path.write_text(body, encoding="utf-8", newline="\n")
    md_path.write_text("---\ncitekey: \"texprof\"\n---\n\n" + body, encoding="utf-8", newline="\n")
    (work_dir / "stage3_chunks" / "chunk_001.md").write_text(body, encoding="utf-8", newline="\n")
    write_json(
        work_dir / "stage3_log.json",
        {
            "citekey": "texprof",
            "flagged_chunks": ["chunk_001"],
            "chunks": [
                {
                    "chunk_id": "chunk_001",
                    "clean_filename": "chunk_001.md",
                    "math_diff": {
                        "token_jaccard": 0.72,
                        "anomaly_flags": ["low_math_token_jaccard"],
                    },
                }
            ],
        },
    )

    # 1. Under scanned_pdf, classic OCR heuristics fire normally (untouched)
    pdf_manifest = work_dir / "manifest_pdf.json"
    write_json(
        pdf_manifest,
        {
            "citekey": "texprof",
            "origin": "scanned_pdf",
            "total_pages": 1,
            "selected_pages": [1],
        },
    )
    rep_pdf = stage4_audit.run_audit(md_path, raw_path=raw_path, manifest_path=pdf_manifest)
    pdf_cats = {it.category for it in rep_pdf.primary_queue + rep_pdf.overflow_queue}
    assert "statement_sensitive_formula" in pdf_cats
    assert "long_multiline_display" in pdf_cats
    assert "fraktur_collision" in pdf_cats
    assert "flag_sic" in pdf_cats

    # 2. Under tex_source, OCR visual noise is skipped and TeX conversion risks are surfaced
    tex_manifest = work_dir / "manifest_tex.json"
    write_json(
        tex_manifest,
        {
            "citekey": "texprof",
            "origin": "tex_source",
            "tex_path": str(tex_file),
            "total_pages": 1,
            "selected_pages": [1],
        },
    )
    rep_tex = stage4_audit.run_audit(md_path, raw_path=raw_path, manifest_path=tex_manifest)
    tex_items = rep_tex.primary_queue + rep_tex.overflow_queue
    tex_cats = {it.category for it in tex_items}
    assert rep_tex.passed_hard_gates is True
    assert "statement_sensitive_formula" not in tex_cats
    assert "long_multiline_display" not in tex_cats
    assert "fraktur_collision" not in tex_cats
    assert "tex_unexpanded_macro" in tex_cats
    assert "tex_unresolved_ref" in tex_cats
    assert "tex_stage3_math_drift" in tex_cats
    assert "flag_sic" in tex_cats
    # Standard \Re must NOT be flagged as an unexpanded custom macro
    macro_reasons = [it.reason for it in tex_items if it.category == "tex_unexpanded_macro"]
    assert any(r"\myZ" in r for r in macro_reasons)
    assert all(r"\Re" not in r for r in macro_reasons)


def test_stage5_tex_source_pane_aligns_original_tex_without_pngs(tmp_path: Path) -> None:
    tex_file = tmp_path / "paper.tex"
    tex_lines_src = [
        r"\documentclass{article}",
        r"\newcommand{\myZ}{\mathbb{Z}}",
        r"\begin{document}",
        r"\section{Introduction}",
        r"Introductory prose line one.",
        r"Introductory prose line two.",
        r"\section{Main Result}",
        r"\begin{equation}\label{eq:synth_bound}",
        r"\max\{d, a+c\} = m_2 - j.",
        r"\end{equation}",
        r"Moreover, using the fact that $m_2 \le 0$, we have by \eqref{eq:synth_bound} that $x \in \myZ$.",
        r"\end{document}",
    ]
    tex_file.write_text("\n".join(tex_lines_src) + "\n", encoding="utf-8", newline="\n")

    work_dir = tmp_path / "work"
    work_root = work_dir / "texview"
    (work_root / "pages").mkdir(parents=True)
    # Even if a stray page_001.png exists on disk, tex_source viewer MUST NOT link it
    (work_root / "pages" / "page_001.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    write_json(
        work_root / "manifest.json",
        {
            "citekey": "texview",
            "source_pdf": "",
            "source_sha256": "e" * 64,
            "total_pages": 1,
            "selected_pages": [1],
            "scan_tier": "A",
            "origin": "tex_source",
            "tex_path": str(tex_file),
        },
    )
    md_path = work_root / "stage3_clean.md"
    md_path.write_text(
        "---\ncitekey: \"texview\"\n---\n\n"
        "<!-- p. 1 -->\n\n"
        "Moreover, using the fact that $m_2 \\le 0$, we have by (eq:synth_bound) that $x \\in \\myZ$.\n",
        encoding="utf-8",
        newline="\n",
    )

    rep = stage4_audit.run_audit(md_path, manifest_path=work_root / "manifest.json")
    write_json(work_root / "qa_queue.json", rep.to_dict())

    out_html = stage5_qa_viewer.build_viewer(
        stage5_qa_viewer.build_parser().parse_args(
            ["build", "--citekey", "texview", "--work-dir", str(work_dir)]
        )
    )
    html_text = out_html.read_text(encoding="utf-8")
    m_payload = re.search(
        r'<script id="qa-payload" type="application/json">(.*?)</script>',
        html_text,
        re.DOTALL,
    )
    assert m_payload is not None
    payload = json.loads(m_payload.group(1))
    assert payload["source_origin"] == "tex_source"
    assert payload["page_images"] == {}
    assert len(payload["items"]) >= 1

    ref_items = [it for it in payload["items"] if it["category"] == "tex_unresolved_ref"]
    assert ref_items
    reg = ref_items[0]["tex_source_region"]
    assert reg is not None
    assert reg["filename"] == "paper.tex"
    assert reg["confidence"] == "matched"
    matched_slice = "\n".join(
        reg["lines"][reg["match_start"] - reg["start_line"] : reg["match_end"] - reg["start_line"] + 1]
    )
    assert "eq:synth_bound" in matched_slice


def test_stage1_tex_ref_map_aux_bbl_multiline_and_pandoc_postprocess(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. No .aux, adjacent .bbl + multiline align (\nonumber, \intertext, \tag) + ambiguous \newtheorem
    tex_dir = tmp_path / "src_no_aux"
    tex_dir.mkdir()
    main_tex = tex_dir / "synth_paper.tex"
    main_tex.write_text(
        r"""\documentclass{article}
\numberwithin{equation}{section}
\begin{document}
\section{Setup}\label{sec:setup}
\begin{theorem}\label{thm:ambig}
Let $x > 0$.
\end{theorem}
\begin{equation}\label{eq:first}
a + b = c.
\end{equation}
\begin{align}
u &= 1 \nonumber \\
\intertext{and also}
v &= 2 \label{eq:second} \\
w &= 3 \tag{*} \label{eq:starred}
\end{align}
By \eqref{eq:first}, \eqref{eq:second}, \eqref{eq:starred}, Section \ref{sec:setup}, and \cite[Thm 2]{Alpha20}.
\end{document}
""",
        encoding="utf-8",
        newline="\n",
    )
    (tex_dir / "synth_paper.bbl").write_text(
        r"""\begin{thebibliography}{9}
\bibitem[Alp20]{Alpha20} A. Author, Sample Paper, 2020.
\bibitem[Bet21]{Beta21} B. Author, Another Paper, 2021.
\end{thebibliography}
""",
        encoding="utf-8",
        newline="\n",
    )

    ref_map = stage1_extract.build_tex_ref_map(main_tex, citekey="synth_no_aux")
    assert ref_map.ref_map_source == "tex_inferred"
    assert ref_map.bib_source == "bbl"
    assert ref_map.labels["sec:setup"] == "1"
    assert ref_map.labels["eq:first"] == "1.1"
    assert ref_map.labels["eq:second"] == "1.2"
    assert ref_map.labels["eq:starred"] == "*"
    # Ambiguous theorem counter MUST NOT be invented
    assert "thm:ambig" not in ref_map.labels
    assert "thm:ambig" in ref_map.unresolved_labels
    assert ref_map.citations == {"Alpha20": "Alp20", "Beta21": "Bet21"}

    # Pre-rewrite leaves original .tex untouched, injects \tag{...}, resolves \eqref/\ref, leaves \cite for post-Pandoc
    rewritten = stage1_extract._rewrite_tex_with_ref_map(
        main_tex.read_text(encoding="utf-8"), ref_map
    )
    assert r"\tag{1.1}" in rewritten
    assert r"\tag{1.2}" in rewritten
    assert "By (1.1), (1.2), (*), Section 1" in rewritten
    assert r"\cite[Thm 2]{Alpha20}" in rewritten

    # Pandoc post-processing resolves [@Key ...] AFTER Pandoc and never lets normalize_tex_delimiters turn [\[lbl\]](#lbl) into $$
    pandoc_sample = (
        'See [\\[eq:first\\]](#eq:first){reference-type="eqref" reference="eq:first"}, '
        '[\\[thm:ambig\\]](#thm:ambig){reference-type="ref" reference="thm:ambig"}, '
        "[@Alpha20 Thm 2], and [@Alpha20; @Beta21].\n"
    )
    # normalize_tex_delimiters alone must not convert [\[lbl\]](#lbl) into $$
    assert "$$" not in stage1_extract.normalize_tex_delimiters(pandoc_sample)
    cleaned = stage1_extract._postprocess_pandoc_markdown(pandoc_sample, ref_map)
    assert "(1.1)" in cleaned
    assert "[thm:ambig]" in cleaned
    assert "[Alp20, Thm 2]" in cleaned
    assert "[Alp20; Bet21]" in cleaned

    # End-to-end extract_via_tex writes tex_ref_map.json and records ref_map_source in tool_details
    monkeypatch.setattr(
        stage1_extract.shutil,
        "which",
        lambda name: "/usr/bin/pandoc" if name == "pandoc" else None,
    )

    def _fake_pandoc(cmd, cwd=None, **_kwargs):
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_text(pandoc_sample, encoding="utf-8", newline="\n")

        class _Proc:
            returncode = 0
            stderr = ""
            stdout = ""

        return _Proc()

    monkeypatch.setattr(stage1_extract.subprocess, "run", _fake_pandoc)
    work_root = tmp_path / "work" / "synth_no_aux"
    md_out, details, _warns = stage1_extract.extract_via_tex(
        tex_source=main_tex,
        work_root=work_root,
        selected_pages=[1],
        tex_tool="pandoc",
        citekey="synth_no_aux",
    )
    assert (work_root / "tex_ref_map.json").is_file()
    assert details["ref_map_source"] == "tex_inferred"
    assert details["bib_source"] == "bbl"
    assert "[Alp20, Thm 2]" in md_out

    # 2. When .aux exists, aux_exact takes precedence
    (tex_dir / "synth_paper.aux").write_text(
        r"\newlabel{thm:ambig}{{2.3}{4}}" + "\n"
        r"\newlabel{eq:first}{{2.4}{4}}" + "\n"
        r"\bibcite{Alpha20}{A20}" + "\n",
        encoding="utf-8",
        newline="\n",
    )
    aux_map = stage1_extract.build_tex_ref_map(main_tex, citekey="synth_aux")
    assert aux_map.ref_map_source == "aux_exact"
    assert aux_map.bib_source == "aux_exact"
    assert aux_map.labels["thm:ambig"] == "2.3"
    assert aux_map.labels["eq:first"] == "2.4"
    assert aux_map.citations["Alpha20"] == "A20"


def test_stage3_dry_run_injects_only_relevant_tex_ref_map_entries(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    work_root = work_dir / "refctx"
    chunks_dir = work_root / "stage2_chunks"
    chunks_dir.mkdir(parents=True)

    write_json(
        work_root / "manifest.json",
        {
            "citekey": "refctx",
            "source_pdf": "",
            "source_sha256": "a" * 64,
            "total_pages": 1,
            "selected_pages": [1],
            "scan_tier": "A",
            "origin": "tex_source",
            "tex_path": str(tmp_path / "synth.tex"),
        },
    )
    write_json(
        work_root / "tex_ref_map.json",
        {
            "citekey": "refctx",
            "main_tex": str(tmp_path / "synth.tex"),
            "ref_map_source": "tex_inferred",
            "bib_source": "bbl",
            "generated_at": "2026-01-01T00:00:00Z",
            "pipeline_version": "0.1.0",
            "labels": {"eq:used_one": "1.1", "eq:never_mentioned": "9.9"},
            "citations": {"UsedKey24": "UK24", "UnusedKey99": "ZZ99"},
            "unresolved_labels": [],
        },
    )
    chunk_text = (
        "<!-- p. 1 -->\n\n"
        "By (eq:used_one) and [@UsedKey24 Lemma 3], the estimate holds.\n"
    )
    (chunks_dir / "chunk_001.md").write_text(chunk_text, encoding="utf-8", newline="\n")
    write_json(
        chunks_dir / "chunks_index.json",
        {
            "citekey": "refctx",
            "source_raw_sha256": "b" * 64,
            "total_chunks": 1,
            "notation_hints": "",
            "chunks": [
                {
                    "chunk_id": "chunk_001",
                    "index": 1,
                    "filename": "chunk_001.md",
                    "pages": [1],
                    "context_header": "Section 1: Overview",
                    "density_score": 20,
                    "inline_math_count": 0,
                    "display_math_count": 0,
                }
            ],
        },
    )

    s3_args = stage3_reconstruct.build_parser().parse_args(
        ["--citekey", "refctx", "--work-dir", str(work_dir), "--dry-run"]
    )
    stage3_reconstruct.run_stage3(s3_args)

    prompt_txt = (work_root / "stage3_chunks" / "chunk_001.prompt.txt").read_text(encoding="utf-8")
    assert "eq:used_one -> 1.1" in prompt_txt
    assert "@UsedKey24 -> [UK24]" in prompt_txt
    assert "eq:never_mentioned" not in prompt_txt
    assert "UnusedKey99" not in prompt_txt
    assert "{{CONTEXT_HEADER}}" not in prompt_txt
    assert "{{RAW_CHUNK}}" not in prompt_txt


def test_stage4_tex_unresolved_refs_grouped_as_medium(tmp_path: Path) -> None:
    tex_file = tmp_path / "synth_refs.tex"
    tex_file.write_text(
        r"""\documentclass{article}
\begin{document}
\begin{equation}\label{eq:synth_repeat}
x + y = z.
\end{equation}
\end{document}
""",
        encoding="utf-8",
        newline="\n",
    )
    md_path = tmp_path / "stage3_clean.md"
    md_path.write_text(
        "---\ncitekey: \"grp\"\n---\n\n"
        "<!-- p. 1 -->\n\n"
        "First (eq:synth_repeat).\n"
        "Second (eq:synth_repeat).\n"
        "Third (eq:synth_repeat).\n"
        "Fourth (eq:synth_repeat).\n"
        "Fifth (eq:synth_repeat) [SIC: p.1, source prints +].\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest_path = tmp_path / "manifest.json"
    write_json(
        manifest_path,
        {
            "citekey": "grp",
            "origin": "tex_source",
            "tex_path": str(tex_file),
            "total_pages": 1,
            "selected_pages": [1],
        },
    )
    rep = stage4_audit.run_audit(md_path, manifest_path=manifest_path)
    all_items = rep.primary_queue + rep.overflow_queue
    ref_items = [it for it in all_items if it.category == "tex_unresolved_ref"]
    assert len(ref_items) == 1
    assert ref_items[0].risk == "MEDIUM"
    assert "5 occurrences" in ref_items[0].reason
    assert all_items[0].category == "flag_sic"
    assert all_items[0].risk == "CRITICAL"


def test_stage5_queue_signature_macro_expanded_tex_match_and_safe_italics(tmp_path: Path) -> None:
    # 1. Verify bounded 1-letter macro expansion respects command boundaries and terminates on cycles
    tex_lines = [
        r"\documentclass{article}",
        r"\newcommand{\u}{\mu}",
        r"\def\v{\nu}",
        r"\newcommand{\cyca}{\cycb}",
        r"\newcommand{\cycb}{\cyca}",
        r"\begin{document}",
        r"\section{Background}",
        r"We underline \underline{important} facts and vectors \vec{w}.",
        r"\subsection{Auxiliary kernel identity}",
        r"We define the auxiliary product",
        r"$$K(t) = (1 - \u r^{-3/2} t)(1 - \v^{-1} r^{-3/2} t)$$",
        r"and continue the proof.",
        r"\section{Later Estimates}",
        r"Using the series expansion of $(K(t))^{-1}$, we bound terms with $\mu$ and $\nu$ and $r^{-3/2}$.",
        r"\end{document}",
    ]
    macros = stage5_qa_viewer._extract_simple_tex_macros(tex_lines)
    expanded_safe = stage5_qa_viewer._expand_simple_macros_bounded(
        r"\underline{a} + \vec{b} + \u + \v + \cyca", macros, max_passes=3
    )
    # \u and \v MUST expand without corrupting \underline or \vec
    assert r"\underline{a}" in expanded_safe
    assert r"\vec{b}" in expanded_safe
    assert r"\mu" in expanded_safe
    assert r"\nu" in expanded_safe

    # 2. Verify locate_tex_source_region for a flag_sic anchors to the EXACT K(t) line (not Later Estimates)
    tex_index = stage5_qa_viewer._prepare_tex_source_index(tex_lines)
    md_lines = [
        "---",
        'citekey: "synthmac"',
        "---",
        "",
        "<!-- p. 1 -->",
        "",
        "### Auxiliary kernel identity",
        "",
        "We define the auxiliary product",
        "$$",
        r"K(t) = (1 - \mu r^{-3/2} t)(1 - \nu^{-1} r^{-3/2} t)",
        "$$",
        r"[SIC: p.1, source prints second factor (1 - \nu^{-1} r^{-3/2} t), likely (1 - \nu r^{-3/2} t)]",
        "",
        "## Later Estimates",
        "Using the series expansion of $(K(t))^{-1}$, we bound terms.",
    ]
    reg = stage5_qa_viewer.locate_tex_source_region(
        md_lines=md_lines,
        tex_lines=tex_lines,
        tex_filename="synth.tex",
        tex_index=tex_index,
        target_start=10,
        target_end=12,
        match_text=md_lines[12],
        category="flag_sic",
    )
    assert reg is not None
    assert reg["confidence"] == "matched"
    assert reg["match_start"] <= 11 <= reg["match_end"]
    assert reg["match_end"] <= 12

    # 3. Verify queue_signature changes when qa_queue changes on the same stage3_clean.md SHA-256
    work_dir = tmp_path / "work"
    work_root = work_dir / "sigtest"
    work_root.mkdir(parents=True)
    tex_path = tmp_path / "synth.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8", newline="\n")
    write_json(
        work_root / "manifest.json",
        {
            "citekey": "sigtest",
            "source_pdf": "",
            "source_sha256": "f" * 64,
            "total_pages": 1,
            "selected_pages": [1],
            "scan_tier": "A",
            "origin": "tex_source",
            "tex_path": str(tex_path),
        },
    )
    md_path = work_root / "stage3_clean.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8", newline="\n")

    def _build_with_item_line(line_no: int) -> tuple[dict, str]:
        write_json(
            work_root / "qa_queue.json",
            {
                "passed_hard_gates": True,
                "hard_errors": [],
                "warnings": [],
                "qa_budget_report": {"budget_minutes": 30.0, "scheduled_count": 1, "scheduled_minutes": 1.5},
                "primary_queue": [
                    {
                        "item_id": "QA-0001",
                        "risk": "CRITICAL",
                        "category": "flag_sic",
                        "page": 1,
                        "line": line_no,
                        "end_line": line_no,
                        "excerpt": "test",
                        "reason": "test",
                        "est_minutes": 1.5,
                        "in_primary_budget": True,
                    }
                ],
                "overflow_queue": [],
            },
        )
        out_html = stage5_qa_viewer.build_viewer(
            stage5_qa_viewer.build_parser().parse_args(
                ["build", "--citekey", "sigtest", "--work-dir", str(work_dir)]
            )
        )
        html_txt = out_html.read_text(encoding="utf-8")
        m_p = re.search(
            r'<script id="qa-payload" type="application/json">(.*?)</script>',
            html_txt,
            re.DOTALL,
        )
        assert m_p is not None
        return json.loads(m_p.group(1)), html_txt

    payload_a, html_a = _build_with_item_line(9)
    payload_b, _html_b = _build_with_item_line(13)
    assert payload_a["source_markdown_sha256"] == payload_b["source_markdown_sha256"]
    assert payload_a["queue_signature"] != payload_b["queue_signature"]
    # Confirm v3 storage key, baseTargetStart validation, and safe italic formatter are present
    assert "math2md_qa_v3_" in html_a
    assert "savedWin.baseTargetStart === it.line" in html_a
    assert "formatMarkdownInlineSafe" in html_a
    assert "<em>$2</em>" in html_a


def test_stage5_apply_archives_external_decisions_under_work_output_and_custom_output(tmp_path: Path) -> None:
    from math2md import cli as math2md_cli

    work_dir = tmp_path / "work"
    work_root = work_dir / "archtest"
    work_root.mkdir(parents=True)
    ext_dir = tmp_path / "external_downloads"
    ext_dir.mkdir()

    clean_md = work_root / "stage3_clean.md"
    clean_md.write_text(
        "---\n"
        'citekey: "archtest"\n'
        'qa_status: "raw"\n'
        "---\n\n"
        "<!-- p. 1 -->\n\n"
        "Let $a = b$.\n",
        encoding="utf-8",
        newline="\n",
    )
    clean_sha = sha256_file(clean_md)

    # 1. On SHA-256 mismatch failure, nothing is archived and external file stays intact
    bad_ext = ext_dir / "qa_decisions_bad.json"
    write_json(
        bad_ext,
        {
            "pipeline_version": "0.1.0",
            "citekey": "archtest",
            "source_markdown_sha256": "0" * 64,
            "reviewer": "Hypatia",
            "qa_status": "full-verified",
            "document_patches": [],
            "decisions": [],
        },
    )
    bad_args = stage5_qa_viewer.build_parser().parse_args(
        [
            "apply",
            "--citekey",
            "archtest",
            "--work-dir",
            str(work_dir),
            "--decisions",
            str(bad_ext),
        ]
    )
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        stage5_qa_viewer.run_apply(bad_args)
    assert bad_ext.is_file()
    assert not (work_root / "qa_decisions.json").is_file()

    # 2. Default apply writes work/<citekey>/output/<citekey>.md, archives a copy, and preserves external file
    good_ext = ext_dir / "qa_decisions_archtest.json"
    write_json(
        good_ext,
        {
            "pipeline_version": "0.1.0",
            "citekey": "archtest",
            "source_markdown_sha256": clean_sha,
            "reviewer": "Hypatia",
            "qa_status": "statements-verified",
            "reviewed_at": "2026-01-25T10:00:00Z",
            "notes": "Archive copy safely.",
            "document_patches": [],
            "decisions": [],
        },
    )
    assert math2md_cli.main(
        [
            "apply",
            "--citekey",
            "archtest",
            "--work-dir",
            str(work_dir),
            "--decisions",
            str(good_ext),
        ]
    ) == 0
    assert (work_root / "qa_decisions.json").is_file()
    assert good_ext.is_file(), "External decisions file must always be preserved"
    assert (work_root / "output" / "archtest.md").is_file()
    assert not (tmp_path / "output").exists(), "No root output/ directory should be created by default"
    assert (work_root / "stage5_signoff.json").is_file()

    # 3. --output overrides the final deliverable path via unified CLI
    custom_out = tmp_path / "exports" / "custom_final.md"
    assert math2md_cli.main(
        [
            "apply",
            "--citekey",
            "archtest",
            "--work-dir",
            str(work_dir),
            "--output",
            str(custom_out),
        ]
    ) == 0
    assert custom_out.is_file()
    assert 'qa_status: "statements-verified"' in custom_out.read_text(encoding="utf-8")

    # 4. --move-decisions is removed from both stage5_qa_viewer and math2md CLI
    with pytest.raises(SystemExit):
        stage5_qa_viewer.build_parser().parse_args(
            ["apply", "--citekey", "archtest", "--move-decisions"]
        )
    with pytest.raises(SystemExit):
        math2md_cli.build_parser().parse_args(
            ["apply", "--citekey", "archtest", "--move-decisions"]
        )


def test_non_consecutive_page_ranges_end_to_end_stages_0_to_5(tmp_path: Path) -> None:
    # Build a synthetic 10-page PDF and extract non-consecutive blocks: "2-3,7-8" and "1-2,10"
    pdf_path = _make_synthetic_pdf(tmp_path / "long_monograph.pdf", num_pages=10)
    work_dir = tmp_path / "work"

    rc0 = stage0_triage.main(
        [
            str(pdf_path),
            "--citekey",
            "nonconsec",
            "--pages",
            "1-2,10",
            "--offline",
            "--work-dir",
            str(work_dir),
            "--title",
            "How to read a math PDF?",
            "--author",
            "Hypatia",
            "--year",
            "2026",
        ]
    )
    assert rc0 == 0
    work_root = work_dir / "nonconsec"
    manifest = read_json(work_root / "manifest.json")
    assert manifest["selected_pages"] == [1, 2, 10]
    assert manifest["total_pages"] == 10

    # Stage 1 contiguous batching never mixes distant non-adjacent pages in one Vision batch
    assert stage1_extract._group_contiguous_pages([1, 2, 10], batch_size=2) == [[1, 2], [10]]
    assert stage1_extract._group_contiguous_pages([2, 3, 7, 8], batch_size=2) == [[2, 3], [7, 8]]
    assert stage1_extract._group_contiguous_pages([1, 2, 3, 10], batch_size=2) == [[1, 2], [3], [10]]

    # Stage 1 PNG rendering & page_layout extraction for [1, 2, 10]
    rendered = stage1_extract.render_selected_pages(
        pdf_path=pdf_path,
        selected_pages=[1, 2, 10],
        pages_dir=work_root / "pages",
        dpi=150,
    )
    assert sorted(rendered.keys()) == [1, 2, 10]
    layout = stage1_extract.extract_page_layout(
        pdf_path=pdf_path,
        selected_pages=[1, 2, 10],
        citekey="nonconsec",
        source_sha256=manifest["source_sha256"],
        out_path=work_root / "page_layout.json",
    )
    assert sorted(layout.pages.keys()) == ["1", "10", "2"]

    # Stage 2 -> Stage 3 (simulated clean output) -> Stage 4 -> Stage 5 build
    raw_body = (
        "<!-- p. 1 -->\n\n"
        "> **Theorem 1.1** *(p. 1)*. Let $\\mathfrak{g}$ be a real semisimple Lie algebra with $\\frac{1}{2}$ factor.\n\n"
        "<!-- p. 2 -->\n\n"
        "*Proof.* By induction on $n \\ge 2$, the trace formula holds. $\\square$\n\n"
        "<!-- p. 10 -->\n\n"
        "## References\n\n"
        "[1] Hypatia, *On Non-Consecutive Page Extraction*, 2026. [UNCERTAIN: p.10, year 2025 vs 2026]\n"
    )
    raw_path = work_root / "stage1_raw.md"
    raw_path.write_text(raw_body, encoding="utf-8", newline="\n")

    rc2 = stage2_chunk.main([str(raw_path), "--citekey", "nonconsec", "--work-dir", str(work_dir)])
    assert rc2 == 0

    clean_path = work_root / "stage3_clean.md"
    clean_path.write_text(
        "---\n"
        'citekey: "nonconsec"\n'
        'pages_extracted: "1-2, 10"\n'
        'qa_status: "raw"\n'
        "---\n\n"
        + raw_body,
        encoding="utf-8",
        newline="\n",
    )

    rep = stage4_audit.run_audit(clean_path, raw_path=raw_path, manifest_path=work_root / "manifest.json")
    assert rep.passed_hard_gates is True
    assert rep.hard_errors == []
    assert rep.metrics["pages_found"] == 3
    write_json(work_root / "qa_queue.json", rep.to_dict())

    out_html = stage5_qa_viewer.build_viewer(
        stage5_qa_viewer.build_parser().parse_args(
            ["build", "--citekey", "nonconsec", "--work-dir", str(work_dir)]
        )
    )
    html_txt = out_html.read_text(encoding="utf-8")
    m_p = re.search(
        r'<script id="qa-payload" type="application/json">(.*?)</script>',
        html_txt,
        re.DOTALL,
    )
    assert m_p is not None
    payload = json.loads(m_p.group(1))
    assert "1" in payload["page_images"]
    assert "10" in payload["page_images"]
    assert "getAvailablePages" in html_txt
    p10_items = [it for it in payload["items"] if it["page"] == 10]
    assert p10_items and p10_items[0]["scan_region"] is not None


def test_stage1_bib_tarball_explicit_flags_and_tex_only_cite_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tarfile
    from math2md import cli as math2md_cli

    # 1. arXiv-style .tar.gz with main.tex referencing a differently named refs.bib via \bibliography{refs}
    bundle_src = tmp_path / "bundle_src"
    bundle_src.mkdir()
    (bundle_src / "ms.tex").write_text(
        r"""\documentclass{article}
\begin{document}
\section{Overview}\label{sec:ov}
See \cite[Theorem 2]{Alpha20} and \cite{Beta21,Gamma22}.
\bibliography{refs}
\end{document}
""",
        encoding="utf-8",
        newline="\n",
    )
    (bundle_src / "refs.bib").write_text(
        r"""@article{Alpha20,
  author = {Alice Alpha},
  title = {First Paper},
  year = {2020},
}
@book{Beta21,
  author = {Beta, Bob and Delta, Dana},
  title = {Second Book},
  year = {2021},
}
@inproceedings{Gamma22,
  author = {G. Gamma and H. Eta and I. Iota},
  title = {Third Note},
  year = 2022,
}
""",
        encoding="utf-8",
        newline="\n",
    )
    tar_path = tmp_path / "synth_arxiv.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(bundle_src / "ms.tex", arcname="ms.tex")
        tf.add(bundle_src / "refs.bib", arcname="refs.bib")

    monkeypatch.setattr(
        stage1_extract.shutil,
        "which",
        lambda name: "/usr/bin/pandoc" if name == "pandoc" else None,
    )

    def _fake_pandoc_bib(cmd, cwd=None, **_kwargs):
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_text(
            "See [@Alpha20 Theorem 2], [@Beta21; @Gamma22], and [@UnmappedKey Lemma 5].\n",
            encoding="utf-8",
            newline="\n",
        )

        class _Proc:
            returncode = 0
            stderr = ""
            stdout = ""

        return _Proc()

    monkeypatch.setattr(stage1_extract.subprocess, "run", _fake_pandoc_bib)
    work_root = tmp_path / "work" / "tarbib"
    md_out, details, _warns = stage1_extract.extract_via_tex(
        tex_source=tar_path,
        work_root=work_root,
        selected_pages=[1],
        tex_tool="pandoc",
        citekey="tarbib",
    )
    assert details["bib_source"] == "bib"
    # Deterministic author-year labels from .bib (never invented numeric indices!)
    assert "[Alpha 2020, Theorem 2]" in md_out
    assert "[Beta-Delta 2021; Gamma et al. 2022]" in md_out
    # Unmapped citation key still loses Pandoc '@' cleanly without inventing a number
    assert "[UnmappedKey, Lemma 5]" in md_out
    assert "[@" not in md_out

    # 2. Pure .tex-only fallback (no .aux, no .bbl, no .bib) cleans Pandoc [@Key ...] deterministically
    lone_tex = tmp_path / "lone.tex"
    lone_tex.write_text(
        r"\documentclass{article}\begin{document}Hello.\end{document}" + "\n",
        encoding="utf-8",
        newline="\n",
    )
    empty_map = stage1_extract.build_tex_ref_map(lone_tex, citekey="lone")
    assert empty_map.bib_source == "none"
    assert empty_map.citations == {}
    fallback_md = stage1_extract._postprocess_pandoc_markdown(
        "Ref [@KeyA Theorem 2], [@KeyB], and [@K1; @K2]. Keep [email@example.com].\n",
        empty_map,
    )
    assert "[KeyA, Theorem 2]" in fallback_md
    assert "[KeyB]" in fallback_md
    assert "[K1; K2]" in fallback_md
    assert "[email@example.com]" in fallback_md

    # 3. Separate files passed via explicit --bbl and --bib through unified `python -m math2md`
    sep_bbl = tmp_path / "external_refs.bbl"
    sep_bbl.write_text(
        r"""\begin{thebibliography}{9}
\bibitem[Alp20]{Alpha20} A. Alpha, 2020.
\bibitem[Bet21]{Beta21} B. Beta, 2021.
\bibitem[Gam22]{Gamma22} G. Gamma, 2022.
\end{thebibliography}
""",
        encoding="utf-8",
        newline="\n",
    )
    work_dir = tmp_path / "work_cli"
    rc = math2md_cli.main(
        [
            str(lone_tex),
            "--bbl",
            str(sep_bbl),
            "--citekey",
            "sep2024",
            "--work-dir",
            str(work_dir),
            "--no-llm",
            "--to-stage",
            "1",
        ]
    )
    assert rc == 0
    manifest_sep = read_json(work_dir / "sep2024" / "manifest.json")
    assert manifest_sep["bbl_path"] == str(sep_bbl.resolve())
    ref_map_sep = read_json(work_dir / "sep2024" / "tex_ref_map.json")
    assert ref_map_sep["bib_source"] == "bbl"
    assert ref_map_sep["citations"]["Alpha20"] == "Alp20"
    s1_raw_sep = (work_dir / "sep2024" / "stage1_raw.md").read_text(encoding="utf-8")
    assert "[Alp20, Theorem 2]" in s1_raw_sep
    assert "[Bet21; Gam22]" in s1_raw_sep


def test_stage4_ignores_cross_refs_inside_citation_brackets(tmp_path: Path) -> None:
    md_path = tmp_path / "cite_refs.md"
    md_path.write_text(
        "<!-- p. 1 -->\n\n"
        "> **Theorem 1** *(p. 1)*. First main theorem.\n"
        "> $$\n"
        "> x = 1. \\tag{1.1}\n"
        "> $$\n\n"
        "> **Theorem 3** *(p. 1)*. Third main theorem.\n\n"
        "External bracketed citations [@Alpha20 Theorem 2], [Author, Theorem 2], "
        "[12, Lemma 3.4], [Smith 2020, Equation (1.2)], and [4, Section 3, Corollary 2] "
        "must NOT trigger unresolved internal cross-reference warnings. "
        "However, bare internal Theorem 2 and Eq. (1.2) MUST still be flagged.\n",
        encoding="utf-8",
        newline="\n",
    )
    rep = stage4_audit.run_audit(md_path)
    assert rep.passed_hard_gates is True
    # Only the two unbracketed internal refs (`Theorem 2` and `(1.2)`) should fire
    assert rep.metrics["unresolved_cross_refs"] == 2
    joined = "\n".join(rep.warnings)
    assert "Theorem 2" in joined
    assert "(1.2)" in joined
    assert "Lemma 3.4" not in joined
    assert "Corollary 2" not in joined

    # Also verify zero unresolved_cross_ref when ONLY bracketed citation refs exist
    md_clean = tmp_path / "cite_only.md"
    md_clean.write_text(
        "<!-- p. 1 -->\n\n"
        "> **Theorem 1** *(p. 1)*. First main theorem.\n"
        "> $$\n"
        "> x = 1. \\tag{1.1}\n"
        "> $$\n\n"
        "By [@Alpha20 Theorem 2], [Author, Theorem 2], and [12, Equation (1.2)], the claim follows.\n",
        encoding="utf-8",
        newline="\n",
    )
    rep_clean = stage4_audit.run_audit(md_clean)
    assert rep_clean.metrics["unresolved_cross_refs"] == 0


def test_stage5_linked_display_box_wraps_formula_and_sic_without_trailing_prose(tmp_path: Path) -> None:
    md_lines = [
        "---",
        'citekey: "sicbox"',
        "---",
        "",
        "<!-- p. 1 -->",
        "",
        "We consider the product",
        "$$",
        "Q(y) = (1 - a y)(1 - b^{-1} y)",
        "$$",
        "",
        "[SIC: p.1, source prints b^{-1}, likely b] and",
        "",
        "- in case $c > 0$:",
    ]
    # Line 12 starts with [SIC: ...] followed by trailing prose "and" right after a blank line + $$ block (lines 8..10)
    l_start, l_end = stage5_qa_viewer.find_linked_display_block(md_lines, 12)
    assert (l_start, l_end) == (8, 10)

    # Inline [SIC] mid-sentence (not at leading edge) must NOT link to an unrelated preceding $$
    mid_lines = list(md_lines)
    mid_lines[11] = "Here we note [SIC: p.1, typo in prose] and continue."
    assert stage5_qa_viewer.find_linked_display_block(mid_lines, 12) == (None, None)

    # End-to-end viewer build links lines 8..10 and emits unified linked-formula-group JS logic
    work_dir = tmp_path / "work"
    work_root = work_dir / "sicbox"
    work_root.mkdir(parents=True)
    md_path = work_root / "stage3_clean.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8", newline="\n")
    rep = stage4_audit.run_audit(md_path)
    write_json(work_root / "qa_queue.json", rep.to_dict())

    out_html = stage5_qa_viewer.build_viewer(
        stage5_qa_viewer.build_parser().parse_args(
            ["build", "--citekey", "sicbox", "--work-dir", str(work_dir)]
        )
    )
    html_txt = out_html.read_text(encoding="utf-8")
    m_p = re.search(
        r'<script id="qa-payload" type="application/json">(.*?)</script>',
        html_txt,
        re.DOTALL,
    )
    assert m_p is not None
    payload = json.loads(m_p.group(1))
    sic_items = [it for it in payload["items"] if it["category"] == "flag_sic"]
    assert len(sic_items) == 1
    assert sic_items[0]["linked_display_start_line"] == 8
    assert sic_items[0]["linked_display_end_line"] == 10
    assert "linked-formula-group" in html_txt
    assert "linked-tag-row" in html_txt
    assert "trailingProseRaw" in html_txt


def test_stage4_unexpected_page_anchors_and_duplicate_block_hard_gates(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    write_json(
        manifest_path,
        {
            "citekey": "dupcheck",
            "source_pdf": "dummy.pdf",
            "source_sha256": "0" * 64,
            "total_pages": 5,
            "selected_pages": [1, 2],
            "scan_tier": "B",
            "origin": "scanned_pdf",
            "created_at": "2026-01-01T00:00:00Z",
            "pipeline_version": "0.1.0",
        },
    )

    para_a = (
        "For a description of the unitary dual we introduce coordinates on the dual Lie algebra "
        "and define the standard polarization subalgebra with maximal isotropic dimension."
    )
    para_b = (
        "Using this coordinate system we expand the character on the unipotent radical and obtain "
        "the explicit Kirillov orbit parametrization together with the theta series intertwining map."
    )

    # 1. Clean 2-page doc passes with 0 duplicate blocks
    clean_md = tmp_path / "clean.md"
    clean_md.write_text(
        f"<!-- p. 1 -->\n\n{para_a}\n\n{para_b}\n\n<!-- p. 2 -->\n\n"
        "A completely distinct concluding paragraph explaining the relation to classical Fourier coefficients.\n",
        encoding="utf-8",
        newline="\n",
    )
    rep_clean = stage4_audit.run_audit(clean_md, manifest_path=manifest_path)
    assert rep_clean.passed_hard_gates is True
    assert rep_clean.metrics["duplicate_blocks"] == 0

    # 2. Extra unexpected page anchor (p. 3 not in selected_pages=[1, 2]) fails hard gate
    extra_pg_md = tmp_path / "extra_pg.md"
    extra_pg_md.write_text(
        f"<!-- p. 1 -->\n\n{para_a}\n\n<!-- p. 2 -->\n\n{para_b}\n\n<!-- p. 3 -->\n\nExtra tail.\n",
        encoding="utf-8",
        newline="\n",
    )
    rep_extra = stage4_audit.run_audit(extra_pg_md, manifest_path=manifest_path)
    assert rep_extra.passed_hard_gates is False
    assert any("Unexpected page anchors" in e and "[3]" in e for e in rep_extra.hard_errors)

    # 3. Verbatim multi-paragraph duplicate block fails hard gate even with valid page anchors
    dup_md = tmp_path / "dup.md"
    dup_md.write_text(
        f"<!-- p. 1 -->\n\n{para_a}\n\n{para_b}\n\n"
        "Some intermediate unique exposition separating the first occurrence from the duplicate splice.\n\n"
        f"<!-- p. 2 -->\n\n{para_a}\n\n{para_b}\n",
        encoding="utf-8",
        newline="\n",
    )
    rep_dup = stage4_audit.run_audit(dup_md, manifest_path=manifest_path)
    assert rep_dup.passed_hard_gates is False
    assert rep_dup.metrics["duplicate_blocks"] == 1
    assert any("Verbatim multi-paragraph duplicate block" in e for e in rep_dup.hard_errors)
    assert any(it.category == "duplicate_block" and it.risk == "CRITICAL" for it in rep_dup.primary_queue)


def test_stage5_viewer_guards_and_apply_consistency_plus_post_edit_stage4_gate(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    work_root = work_dir / "splicebug"
    work_root.mkdir(parents=True)

    p1_para = (
        "Given a classical tube domain we study four families of simple Euclidean Jordan algebras "
        "and their symmetric cones with fixed signature and positive definite Hermitian matrices."
    )
    p2_para = (
        "Historically the most classical Fourier expansion starts from the maximal parabolic subgroup "
        "whose unipotent radical consists of translations along the real vector space."
    )
    p3_para_a = (
        "For a description of the unitary dual we introduce coordinates on the dual Lie algebra "
        "and express each functional in terms of the dual root-vector basis elements."
    )
    p3_para_b = (
        "For each functional we choose a polarization subalgebra of maximal isotropic dimension "
        "and define the corresponding unitary character on the exponential subgroup."
    )

    stage3_lines = [
        "---",
        'citekey: "splicebug"',
        'qa_status: "raw"',
        "---",
        "",
        "<!-- p. 1 -->",
        "",
        p1_para + " saitsfying [SIC: p.1, source prints saitsfying, likely satisfying] $B(e, e) = 1$.",
        "",
        "<!-- p. 2 -->",
        "",
        p2_para,
        "",
        "<!-- p. 3 -->",
        "",
        p3_para_a,
        "",
        p3_para_b + " [SIC: p.3, source prints l_l, likely l_k].",
        "",
    ]
    stage3_text = "\n".join(stage3_lines)
    stage3_md = work_root / "stage3_clean.md"
    stage3_md.write_text(stage3_text, encoding="utf-8", newline="\n")
    (work_root / "stage1_raw.md").write_text(stage3_text, encoding="utf-8", newline="\n")
    write_json(
        work_root / "manifest.json",
        {
            "citekey": "splicebug",
            "source_pdf": "splicebug.pdf",
            "source_sha256": "1" * 64,
            "total_pages": 3,
            "selected_pages": [1, 2, 3],
            "scan_tier": "B",
            "origin": "scanned_pdf",
            "created_at": "2026-01-01T00:00:00Z",
            "pipeline_version": "0.1.0",
        },
    )

    rep = stage4_audit.run_audit(
        stage3_md,
        raw_path=work_root / "stage1_raw.md",
        manifest_path=work_root / "manifest.json",
    )
    assert rep.passed_hard_gates is True
    write_json(work_root / "qa_queue.json", rep.to_dict())

    # 1. Viewer HTML includes browser-restore & cross-item contamination defenses
    out_html = stage5_qa_viewer.build_viewer(
        stage5_qa_viewer.build_parser().parse_args(
            ["build", "--citekey", "splicebug", "--work-dir", str(work_dir)]
        )
    )
    html_txt = out_html.read_text(encoding="utf-8")
    assert 'id="md-editor" class="md-editor" spellcheck="false" autocomplete="off"' in html_txt
    assert "selectedId: state.selectedId" in html_txt
    assert "editor.dataset.itemId = item.item_id;" in html_txt
    assert "findForeignContextMatch(" in html_txt
    assert 'window.addEventListener("pageshow"' in html_txt

    orig_lines = stage3_text.splitlines()
    p1_line = next(i for i, ln in enumerate(orig_lines, start=1) if "saitsfying" in ln)
    p2_anchor_line = next(i for i, ln in enumerate(orig_lines, start=1) if "<!-- p. 2 -->" in ln)
    src_sha = sha256_file(stage3_md)

    # 2. Apply MUST reject document_patches attributed to a 'pass' item (silent edit bug)
    silent_edit_dec = work_root / "bad_silent.json"
    write_json(
        silent_edit_dec,
        {
            "pipeline_version": "0.1.0",
            "citekey": "splicebug",
            "source_markdown": str(stage3_md.resolve()),
            "source_markdown_sha256": src_sha,
            "include_overflow": True,
            "reviewer": "Tester",
            "qa_status": "statements-verified",
            "reviewed_at": "2026-01-01T12:00:00Z",
            "notes": "",
            "document_patches": [
                {
                    "start_line": p1_line,
                    "end_line": p1_line,
                    "original_lines": [orig_lines[p1_line - 1]],
                    "replacement_lines": [orig_lines[p1_line - 1].replace("saitsfying", "satisfying")],
                    "source_item_ids": ["QA-0001"],
                }
            ],
            "decisions": [
                {"item_id": "QA-0001", "status": "pass"},
                {"item_id": "QA-0002", "status": "pass"},
            ],
        },
    )
    with pytest.raises(SystemExit, match="Inconsistent Stage 5 decisions vs. document_patches"):
        stage5_qa_viewer.run_apply(
            stage5_qa_viewer.build_parser().parse_args(
                ["apply", "--citekey", "splicebug", "--work-dir", str(work_dir), "--decisions", str(silent_edit_dec)]
            )
        )
    assert not (work_root / "output" / "splicebug.md").exists()

    # 3. Apply MUST reject unattributed patch hunks (empty source_item_ids)
    unattr_dec = work_root / "bad_unattr.json"
    write_json(
        unattr_dec,
        {
            "pipeline_version": "0.1.0",
            "citekey": "splicebug",
            "source_markdown": str(stage3_md.resolve()),
            "source_markdown_sha256": src_sha,
            "include_overflow": True,
            "reviewer": "Tester",
            "qa_status": "statements-verified",
            "reviewed_at": "2026-01-01T12:00:00Z",
            "notes": "",
            "document_patches": [
                {
                    "start_line": p1_line,
                    "end_line": p1_line,
                    "original_lines": [orig_lines[p1_line - 1]],
                    "replacement_lines": [orig_lines[p1_line - 1] + " "],
                    "source_item_ids": [],
                }
            ],
            "decisions": [
                {"item_id": "QA-0001", "status": "edit"},
                {"item_id": "QA-0002", "status": "pass"},
            ],
        },
    )
    with pytest.raises(SystemExit, match="empty source_item_ids"):
        stage5_qa_viewer.run_apply(
            stage5_qa_viewer.build_parser().parse_args(
                ["apply", "--citekey", "splicebug", "--work-dir", str(work_dir), "--decisions", str(unattr_dec)]
            )
        )

    # 4. Apply MUST reject a post-edit splice that deletes <!-- p. 2 --> / injects p. 3 / duplicates paragraphs
    corrupt_splice_dec = work_root / "bad_splice.json"
    write_json(
        corrupt_splice_dec,
        {
            "pipeline_version": "0.1.0",
            "citekey": "splicebug",
            "source_markdown": str(stage3_md.resolve()),
            "source_markdown_sha256": src_sha,
            "include_overflow": True,
            "reviewer": "Tester",
            "qa_status": "statements-verified",
            "reviewed_at": "2026-01-01T12:00:00Z",
            "notes": "",
            "document_patches": [
                {
                    "start_line": p1_line,
                    "end_line": p2_anchor_line,
                    "original_lines": orig_lines[p1_line - 1 : p2_anchor_line],
                    "replacement_lines": [
                        p3_para_a,
                        "",
                        "<!-- p. 3 -->",
                        "",
                        p3_para_b + " [SIC: p.3, source prints l_l, likely l_k].",
                    ],
                    "source_item_ids": ["QA-0001"],
                }
            ],
            "decisions": [
                {"item_id": "QA-0001", "status": "edit"},
                {"item_id": "QA-0002", "status": "pass"},
            ],
        },
    )
    with pytest.raises(SystemExit, match="Post-edit Stage 4 hard gates FAILED"):
        stage5_qa_viewer.run_apply(
            stage5_qa_viewer.build_parser().parse_args(
                ["apply", "--citekey", "splicebug", "--work-dir", str(work_dir), "--decisions", str(corrupt_splice_dec)]
            )
        )
    assert not (work_root / "output" / "splicebug.md").exists()

    # 5. --force override allows writing if explicitly requested, and truthfully logs stage4_passed: false
    stage5_qa_viewer.run_apply(
        stage5_qa_viewer.build_parser().parse_args(
            [
                "apply",
                "--citekey",
                "splicebug",
                "--work-dir",
                str(work_dir),
                "--decisions",
                str(corrupt_splice_dec),
                "--force",
            ]
        )
    )
    forced_out = (work_root / "output" / "splicebug.md").read_text(encoding="utf-8")
    assert "stage4_passed: false" in forced_out


# ---------------------------------------------------------------------------
# TeX Preprocessor Regression Suite (Audited Issues 1–6 + Opt-In --compile-aux)
# ---------------------------------------------------------------------------

def test_tex_preprocess_section_scoped_theorems_headings_appendix_and_setcounter() -> None:
    from math2md import tex_preprocess as tp

    tex_src = r"""\documentclass{article}
\newtheorem{theorem}  {Theorem}    [section]
\newtheorem*{theorem*}{Theorem}
\newtheorem{lemma}      [theorem]{Lemma}
\newtheorem{proposition}[theorem]{Proposition}
\newtheorem{remark}     [theorem]{Remark}
\numberwithin{equation}{section}
\begin{document}
\section{Introduction}\label{s:intro}
\subsection*{Notation}
\begin{theorem}\label{t:first}
First statement.
\end{theorem}
\begin{theorem*}
Unnumbered statement.
\end{theorem*}
\begin{lemma}[Borcherds]\label{l:bor}
Second statement in section 1.
\end{lemma}
\section{Local calculations}\label{s:local}
\subsection{Setup}
\subsubsection{Bessel models}\label{s:bessel}
\begin{proposition}\label{p:local}
Resets to 2.1 with inner equation:
\begin{equation}\label{e:inner}
x = 1.
\end{equation}
\end{proposition}
\subsection{Proof of Proposition \ref{p:local}}\label{s:proof}
By Theorem \ref{t:first}, Lemma \ref{l:bor}, Section \ref{s:bessel}, and \eqref{e:inner}.
\appendix
\section{Extra details}\label{s:app}
\setcounter{theorem}{4}
\begin{remark}\label{r:app}
Should be A.5.
\end{remark}
See Section \ref{s:app} and Remark \ref{r:app}.
\end{document}
"""
    analysis = tp.analyze_tex_document(tex_src)
    assert analysis.labels["s:intro"] == "1"
    assert analysis.labels["t:first"] == "1.1"
    assert analysis.labels["l:bor"] == "1.2"
    assert analysis.labels["s:local"] == "2"
    assert analysis.labels["s:bessel"] == "2.1.1"
    assert analysis.labels["p:local"] == "2.1"
    assert analysis.labels["e:inner"] == "2.1"
    assert analysis.labels["s:proof"] == "2.2"
    assert analysis.labels["s:app"] == "A"
    assert analysis.labels["r:app"] == "A.5"
    assert analysis.unresolved_labels == []

    ref_map = stage1_extract.TexRefMap(
        citekey="thmtest",
        main_tex="paper.tex",
        ref_map_source="tex_inferred",
        bib_source="none",
        generated_at="2026-01-01T00:00:00Z",
        pipeline_version="0.1.0",
        labels=analysis.labels,
    )
    rewritten, placeholders = tp.rewrite_tex_for_pandoc(tex_src, ref_map, analysis=analysis)

    # Numbered \newtheorem declarations are converted to \newtheorem* so Pandoc keeps div classes
    # without emitting global counters; \ref inside \subsection title is resolved before Pandoc.
    assert r"\newtheorem*{theorem}{Theorem}" in rewritten
    assert r"\newtheorem*{lemma}{Lemma}" in rewritten
    assert r"\newtheorem*{proposition}{Proposition}" in rewritten
    assert "Proof of Proposition 2.1}" in rewritten
    assert "By Theorem 1.1, Lemma 1.2, Section 2.1.1, and (2.1)." in rewritten
    assert "See Section A and Remark A.5." in rewritten
    # Unstarred headings get section placeholders; starred \subsection*{Notation} does not.
    assert r"\subsection*{Notation}" in rewritten

    # Simulate Pandoc Markdown output containing the placeholders and verify clean restoration
    sec_ph_intro = next(k for k, v in placeholders.sec.items() if v == "1")
    sec_ph_bessel = next(k for k, v in placeholders.sec.items() if v == "2.1.1")
    sec_ph_proof = next(k for k, v in placeholders.sec.items() if v == "2.2")
    sec_ph_app = next(k for k, v in placeholders.sec.items() if v == "A")
    thm_ph_first = next(k for k, v in placeholders.thm.items() if v == "1.1")
    thm_ph_bor = next(k for k, v in placeholders.thm.items() if v == "1.2")
    thm_ph_app = next(k for k, v in placeholders.thm.items() if v == "A.5")

    fake_pandoc_md = (
        f"# QQM2MSEC{sec_ph_intro}QQ Introduction\n\n"
        "## Notation {.unnumbered}\n\n"
        f"::: theorem\n**Theorem** (QQM2MTHM{thm_ph_first}QQ). *First statement.*\n:::\n\n"
        f"::: lemma\n**Lemma** (QQM2MTHM{thm_ph_bor}QQQQM2MOPTQQBorcherds). *Second statement.*\n:::\n\n"
        f"### QQM2MSEC{sec_ph_bessel}QQ Bessel models\n\n"
        f"## QQM2MSEC{sec_ph_proof}QQ Proof of Proposition 2.1\n\n"
        f"# QQM2MSEC{sec_ph_app}QQ Extra details\n\n"
        f"::: remark\n*Remark* (QQM2MTHM{thm_ph_app}QQ). Should be A.5.\n:::\n"
    )
    post = tp.postprocess_pandoc_markdown(fake_pandoc_md, ref_map, placeholders=placeholders)
    assert "# 1. Introduction" in post
    assert "## Notation {.unnumbered}" in post
    assert "**Theorem 1.1**." in post
    assert "**Lemma 1.2** (Borcherds)." in post
    assert "### 2.1.1. Bessel models" in post
    assert "## 2.2. Proof of Proposition 2.1" in post
    assert "# A. Extra details" in post
    assert "*Remark A.5*." in post
    assert "QQM2M" not in post


def test_tex_preprocess_comments_bibitems_and_references_prefixes(tmp_path: Path) -> None:
    from math2md import tex_preprocess as tp

    tex_src = r"""\documentclass{article}
\begin{document}
\section{Main}
\begin{equation}\label{eq:one}
a = 1. \\% trailing comment after double backslash
\end{equation}
\begin{comment}
\begin{equation}\label{Btrafoeq}
b = 2.
\end{equation}
\end{comment}
\iffalse
Note $A \iff B$ must not break iffalse nesting!
\begin{equation}\label{eq:dead_if}
c = 3.
\end{equation}
\else
\begin{equation}\label{eq:two}
d = 4.
\end{equation}
\fi
See \eqref{eq:one}, \eqref{eq:two}, and \cite{Alpha,Gamma}.
\begin{thebibliography}{99}
% \bibitem{Ghost1} Ignored commented entry.
\bibitem{Alpha} A. Alpha, First Paper, 2020.
% \bibitem{Ghost2} Another commented entry.
\begin{comment}
\bibitem{Ghost3} Comment-env bibitem.
\end{comment}
\bibitem{Beta} B. Beta, Second Paper, 2021.
\bibitem{Gamma} G. Gamma, Third Paper, 2022.
\end{thebibliography}
\end{document}
"""
    main_tex = tmp_path / "comments_bib.tex"
    main_tex.write_text(tex_src, encoding="utf-8", newline="\n")

    ref_map, analysis, _warns = tp.build_tex_ref_map(main_tex, citekey="cbib")
    # Dead equations inside \begin{comment} and \iffalse are NOT counted; active \else IS counted
    assert "Btrafoeq" not in ref_map.labels
    assert "eq:dead_if" not in ref_map.labels
    assert ref_map.labels["eq:one"] == "1"
    assert ref_map.labels["eq:two"] == "2"

    # Commented-out \bibitem lines are NOT counted
    assert ref_map.bib_source == "tex_thebibliography"
    assert ref_map.citations == {"Alpha": "1", "Beta": "2", "Gamma": "3"}
    assert "Ghost1" not in ref_map.citations
    assert "Ghost3" not in ref_map.citations

    rewritten, placeholders = tp.rewrite_tex_for_pandoc(tex_src, ref_map, analysis=analysis)
    assert "Btrafoeq" not in rewritten
    assert "eq:dead_if" not in rewritten
    assert r"\section*{References}" in rewritten
    assert r"\begin{thebibliography}{99}" not in rewritten
    assert len(placeholders.bib) == 3

    fake_md = (
        "See (1), (2), and [@Alpha; @Gamma].\n\n"
        "# References\n\n"
        "QQM2MBIB0QQ A. Alpha, First Paper, 2020.\n\n"
        "QQM2MBIB1QQ B. Beta, Second Paper, 2021.\n\n"
        "QQM2MBIB2QQ G. Gamma, Third Paper, 2022.\n"
    )
    post = tp.postprocess_pandoc_markdown(fake_md, ref_map, placeholders=placeholders)
    assert "[1; 3]" in post
    assert "[1] A. Alpha" in post
    assert "[2] B. Beta" in post
    assert "[3] G. Gamma" in post
    assert "QQM2M" not in post

    # Stage 4 _load_tex_source_metadata also ignores labels inside \begin{comment}
    _macros, tex_labels = stage4_audit._load_tex_source_metadata(
        {"tex_path": str(main_tex)}, main_tex
    )
    assert "Btrafoeq" not in tex_labels
    assert "eq:dead_if" not in tex_labels
    assert "eq:one" in tex_labels


def test_tex_preprocess_align_substack_nonumber_and_unlabeled_tags(tmp_path: Path) -> None:
    from math2md import tex_preprocess as tp

    tex_src = r"""\documentclass{article}
\numberwithin{equation}{section}
\begin{document}
\section{Intro}
\begin{equation}
u_1 = 1 % unlabeled with trailing comment
\end{equation}
\begin{equation}\label{eq:two}
u_2 = 2
\end{equation}
\begin{align}\label{weakmaass}
f(\tau) &= \sum_{n} c^+(n) q^n \\
\nonumber &\phantom{=}{}+ \sum_{\substack{n \in \mathbb{Q} \\ n \neq 0}} c^-(n) H(2\pi n v)
\end{align}
\begin{align}\label{wm}
g(\tau) &= 0
\end{align}
\begin{gather}
p = 1 \\
q = 2 \label{eq:q}
\end{gather}
\begin{subequations}\label{eq:subgrp}
\begin{align}
s_1 &= 1 \label{eq:sub_a} \\
s_2 &= 2
\end{align}
\end{subequations}
See \eqref{weakmaass}, \eqref{wm}, \eqref{eq:q}, \eqref{eq:subgrp}, \eqref{eq:sub_a}.
\end{document}
"""
    analysis = tp.analyze_tex_document(tex_src)
    assert analysis.labels["eq:two"] == "1.2"
    assert analysis.labels["weakmaass"] == "1.3"
    # \substack{... \\ ...} inside \nonumber row MUST NOT increment equation counter!
    assert analysis.labels["wm"] == "1.4"
    # gather row 1 (unlabeled) = 1.5, row 2 (labeled eq:q) = 1.6
    assert analysis.labels["eq:q"] == "1.6"
    assert analysis.labels["eq:subgrp"] == "1.7"
    assert analysis.labels["eq:sub_a"] == "1.7a"

    ref_map = stage1_extract.TexRefMap(
        citekey="eqtest",
        main_tex="eq.tex",
        ref_map_source="tex_inferred",
        bib_source="none",
        generated_at="2026-01-01T00:00:00Z",
        pipeline_version="0.1.0",
        labels=analysis.labels,
    )
    rewritten, _ph = tp.rewrite_tex_for_pandoc(tex_src, ref_map, analysis=analysis)
    # Every numbered equation/row (both labeled AND unlabeled!) gets \tag{...}
    assert r"\tag{1.1}" in rewritten
    assert r"\tag{1.2}" in rewritten
    assert r"\tag{1.3}" in rewritten
    assert r"\tag{1.4}" in rewritten
    assert r"\tag{1.5}" in rewritten
    assert r"\tag{1.6}" in rewritten
    assert r"\tag{1.7a}" in rewritten
    assert r"\tag{1.7b}" in rewritten
    # Trailing comment safety: \tag{1.1} is placed on its own uncommented line, not after %
    assert "% unlabeled with trailing comment\n\\tag{1.1}" in rewritten
    assert "See (1.3), (1.4), (1.6), (1.7), (1.7a)." in rewritten

    # .aux ground truth resynchronizes subsequent unlabeled equations too
    aux_path = tmp_path / "sync.aux"
    aux_path.write_text(r"\newlabel{eq:two}{{1.10}{2}}" + "\n", encoding="utf-8", newline="\n")
    aux_lbls, _ = tp.parse_aux_file(aux_path)
    synced = tp.analyze_tex_document(tex_src, aux_labels=aux_lbls)
    assert synced.labels["eq:two"] == "1.10"
    assert synced.labels["weakmaass"] == "1.11"
    assert synced.labels["wm"] == "1.12"


def test_tex_preprocess_table_counter_and_subtable_caption_isolation() -> None:
    from math2md import tex_preprocess as tp

    tex_src = r"""\documentclass{article}
\begin{document}
\section{Bounds}
Values are listed in Table \ref{table:bound-for-h(m,l)} (see also \ref{sub:zero} and \ref{sub:pos}).
\begin{table}[ht]
\caption{The values of $\Xi_{m,\ell}$ for which $|h_{m,\ell}|\leq\Xi_{m,\ell}$.}\label{table:bound-for-h(m,l)}
\begin{subtable}{.9\linewidth}
\centering
\begin{tabular}{|c|c|}
0 & 1 \\
\end{tabular}
\caption{In case $c(\Lambda)=0$.}\label{sub:zero}
\end{subtable}\\\vspace{0.5cm}
\begin{subtable}{.9\linewidth}
\centering
\begin{tabular}{|c|c|}
0 & 0 \\
\end{tabular}
\caption{In case $c(\Lambda)>0$.}\label{sub:pos}
\end{subtable}
\end{table}
\end{document}
"""
    analysis = tp.analyze_tex_document(tex_src)
    assert analysis.labels["table:bound-for-h(m,l)"] == "1"
    assert analysis.labels["sub:zero"] == "1a"
    assert analysis.labels["sub:pos"] == "1b"
    assert len(analysis.table_rewrites) == 1

    ref_map = stage1_extract.TexRefMap(
        citekey="tbltest",
        main_tex="tbl.tex",
        ref_map_source="tex_inferred",
        bib_source="none",
        generated_at="2026-01-01T00:00:00Z",
        pipeline_version="0.1.0",
        labels=analysis.labels,
    )
    rewritten, _ph = tp.rewrite_tex_for_pandoc(tex_src, ref_map, analysis=analysis)
    assert "Table 1 (see also 1a and 1b)." in rewritten
    assert r"\textbf{Table 1:} The values of $\Xi_{m,\ell}$" in rewritten
    assert r"\caption{(a) In case $c(\Lambda)=0$.}" in rewritten
    assert r"\caption{(b) In case $c(\Lambda)>0$.}" in rewritten
    assert r"\begin{subtable}" not in rewritten
    assert ".9\\linewidth" not in rewritten


def test_tex_only_frontmatter_unpaginated_and_compile_aux_opt_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from math2md import cli as math2md_cli
    from math2md import tex_preprocess as tp

    # 1. Stage 3 frontmatter: TeX-only without companion PDF emits total_pages: null & pages_extracted: "unpaginated"
    fm_tex_only = stage3_reconstruct.build_yaml_frontmatter(
        manifest={
            "citekey": "cmbs2023",
            "source_pdf": "",
            "source_sha256": "a" * 64,
            "origin": "tex_source",
            "scan_tier": "A",
            "total_pages": None,
            "selected_pages": [1],
        },
        chunks_index={
            "source_raw_sha256": "b" * 64,
            "total_chunks": 1,
            "notation_hints": "",
        },
        generated_at="2026-01-15T00:00:00Z",
        model="deterministic-no-llm",
        ocr_engine="pandoc (tex_source)",
    )
    assert 'pages_extracted: "unpaginated"' in fm_tex_only
    assert "total_pages: null" in fm_tex_only

    # Companion-PDF TeX mode preserves physical PDF page count
    fm_tex_with_pdf = stage3_reconstruct.build_yaml_frontmatter(
        manifest={
            "citekey": "bf2006",
            "source_pdf": str(tmp_path / "bf.pdf"),
            "source_sha256": "a" * 64,
            "origin": "tex_source",
            "scan_tier": "A",
            "total_pages": 23,
            "selected_pages": list(range(1, 24)),
        },
        chunks_index={
            "source_raw_sha256": "b" * 64,
            "total_chunks": 1,
            "notation_hints": "",
        },
        generated_at="2026-01-15T00:00:00Z",
        model="deterministic-no-llm",
        ocr_engine="pandoc (tex_source)",
    )
    assert 'pages_extracted: "1-23"' in fm_tex_with_pdf
    assert "total_pages: 23" in fm_tex_with_pdf

    # 2. --compile-aux is opt-in (default False) on both Stage 1 and unified CLI
    s1_defaults = stage1_extract.build_parser().parse_args(["--citekey", "demo"])
    assert s1_defaults.compile_aux is False
    cli_defaults = math2md_cli.build_parser().parse_args(["run", "paper.tex", "--citekey", "demo"])
    assert cli_defaults.compile_aux is False
    assert "--compile-aux" not in math2md_cli._build_stage0_argv(cli_defaults)
    assert "--compile-aux" not in math2md_cli._build_stage1_argv(cli_defaults)
    cli_opt_in = math2md_cli.build_parser().parse_args(
        ["run", "paper.tex", "--citekey", "demo", "--compile-aux"]
    )
    assert "--compile-aux" not in math2md_cli._build_stage0_argv(cli_opt_in)
    assert "--compile-aux" in math2md_cli._build_stage1_argv(cli_opt_in)

    # 3. Opt-in compile_tex_for_aux invokes pdflatex with -no-shell-escape & falls back cleanly on error
    paper = tmp_path / "optin.tex"
    paper.write_text(
        r"\documentclass{article}\begin{document}\begin{equation}\label{e:x}x=1\end{equation}\end{document}" + "\n",
        encoding="utf-8",
        newline="\n",
    )
    seen_cmds: list[list[str]] = []

    monkeypatch.setattr(tp.shutil, "which", lambda name: "/usr/bin/pdflatex" if name == "pdflatex" else None)

    def _fake_pdflatex_ok(cmd, **_kwargs):
        seen_cmds.append(list(cmd))
        out_dir_arg = next(a for a in cmd if a.startswith("-output-directory="))
        out_dir = Path(out_dir_arg.split("=", 1)[1])
        (out_dir / "optin.aux").write_text(r"\newlabel{e:x}{{9.9}{3}}" + "\n", encoding="utf-8", newline="\n")

        class _P:
            returncode = 0
            stdout = ""
            stderr = ""

        return _P()

    monkeypatch.setattr(tp.subprocess, "run", _fake_pdflatex_ok)
    ref_ok, _an_ok, warns_ok = tp.build_tex_ref_map(
        paper, "optin", compile_aux=True, scratch_dir=tmp_path / "scratch_ok"
    )
    assert len(seen_cmds) == 2
    assert "-no-shell-escape" in seen_cmds[0]
    assert "-interaction=nonstopmode" in seen_cmds[0]
    assert "-halt-on-error" in seen_cmds[0]
    assert ref_ok.ref_map_source == "aux_exact"
    assert ref_ok.labels["e:x"] == "9.9"
    assert any("aux_compiled" in w for w in warns_ok)

    # Compile failure falls back cleanly to Option A deterministic parsing
    def _fake_pdflatex_fail(cmd, **_kwargs):
        class _P:
            returncode = 1
            stdout = "! LaTeX Error: File `missing.sty' not found."
            stderr = ""

        return _P()

    monkeypatch.setattr(tp.subprocess, "run", _fake_pdflatex_fail)
    ref_fb, _an_fb, warns_fb = tp.build_tex_ref_map(
        paper, "optin_fb", compile_aux=True, scratch_dir=tmp_path / "scratch_fb"
    )
    assert ref_fb.ref_map_source == "tex_inferred"
    assert ref_fb.labels["e:x"] == "1"
    assert any("compile_aux_failed" in w for w in warns_fb)








