"""Deterministic adaptive model routing for math2md Stages 1 & 3 (stdlib-only).

Assigns each Stage 1 OCR batch and Stage 3 reconstruction chunk to one of four
abstract difficulty tiers (`light`, `standard`, `heavy`, `escalation`) using
signals already computed by Stages 0-4, then maps tiers to concrete model IDs
via a user-supplied JSON tier-map file (see `models.example.json`).
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

TierName = Literal["light", "standard", "heavy", "escalation"]
TIERS: tuple[TierName, ...] = ("light", "standard", "heavy", "escalation")
TIER_RANK: dict[TierName, int] = {
    "light": 0,
    "standard": 1,
    "heavy": 2,
    "escalation": 3,
}

ENV_ADAPTIVE_MODELS = "MATH2MD_ADAPTIVE_MODELS"

# --- Deterministic Signal Regexes (Stage 3 Chunk Features) ------------------

PAGE_ANCHOR_RE = re.compile(r"^\s*<!--\s*p\.\s*(\d+)\s*-->\s*$")
FORMAL_ENV_RE = re.compile(
    r"^\s*(?:>\s*)?(?:\*\*|__|\*|_)?(?:Theorem|Lemma|Proposition|Corollary|Definition)\b|"
    r"^\s*\\begin\{(?:theorem|lemma|proposition|corollary|definition)\*?\}",
    re.IGNORECASE | re.MULTILINE,
)
PROOF_RE = re.compile(
    r"^\s*(?:>\s*)?(?:\*\*|__|\*|_)?(?:Proof|Sketch\s+of\s+proof|Proof\s+sketch)\b|"
    r"^\s*\\begin\{proof\}",
    re.IGNORECASE | re.MULTILINE,
)
EPISTEMIC_TAG_RE = re.compile(r"\[(ILLEGIBLE|UNCERTAIN|SIC)\s*:[^\]]*\]")

STAGE1_HEAVY_FLAGS = frozenset({"low_dpi", "garbled_text_layer", "skewed_text_lines"})
STAGE3_PAGE_DEGRADED_FLAGS = frozenset({"low_dpi", "garbled_text_layer"})
STAGE2_OVERSIZED_PREFIXES = (
    "kept_proof_or_block_intact",
    "oversized_block_fallback",
    "unbreakable_tail",
)
STAGE3_HARD_ANOMALY_PREFIXES = (
    "unbalanced_display_math",
    "page_anchor_inside_display_math",
    "dropped_page_anchors",
    "high_math_token_drop",
)


@dataclass
class RoutingDecision:
    tier: TierName
    model: str
    reasons: list[str]
    signals: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ModelRoutingConfig:
    source: str
    stage1_models: dict[TierName, str]
    stage3_models: dict[TierName, str]

    def model_for(self, stage: Literal["stage1", "stage3"], tier: TierName) -> str:
        table = self.stage1_models if stage == "stage1" else self.stage3_models
        return table[tier]

    def to_policy_dict(self, stage: Literal["stage1", "stage3"]) -> dict[str, Any]:
        table = self.stage1_models if stage == "stage1" else self.stage3_models
        return {
            "enabled": True,
            "source": self.source,
            "tier_models": dict(table),
        }


def _validate_tier_map(raw: Mapping[str, Any], label: str) -> dict[TierName, str]:
    validated: dict[TierName, str] = {}
    for tier in TIERS:
        val = raw.get(tier)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(
                f"Adaptive model map ({label}) is missing a non-empty string for tier {tier!r}."
            )
        validated[tier] = val.strip()
    return validated


def load_routing_config(
    spec: str | None,
    *,
    runner_name: str | None = None,
    env: Mapping[str, str] | None = None,
) -> ModelRoutingConfig | None:
    """Resolve `--adaptive-models` / `MATH2MD_ADAPTIVE_MODELS` JSON path into a ModelRoutingConfig.

    Returns None when adaptive routing is not enabled.
    """
    _ = runner_name  # retained for backwards-compatible call signature
    env_map = os.environ if env is None else env
    raw_spec = spec if spec is not None else env_map.get(ENV_ADAPTIVE_MODELS)
    if raw_spec is None:
        return None
    cleaned = raw_spec.strip()
    if not cleaned or cleaned.lower() in ("0", "false", "off", "none", "no"):
        return None

    cfg_path = Path(cleaned)
    if not cfg_path.is_file():
        raise ValueError(
            f"Adaptive models JSON file not found: {cleaned!r}. "
            "Pass a path to a JSON tier map defining 'light', 'standard', 'heavy', "
            "and 'escalation' (see models.example.json)."
        )

    payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Adaptive models JSON must be an object: {cfg_path}")

    if "stage1" in payload or "stage3" in payload:
        base_defaults = {k: payload[k] for k in TIERS if k in payload}
        s1_raw = {**base_defaults, **(payload.get("stage1") or {})}
        s3_raw = {**base_defaults, **(payload.get("stage3") or {})}
        stage1_models = _validate_tier_map(s1_raw, f"{cfg_path.name}:stage1")
        stage3_models = _validate_tier_map(s3_raw, f"{cfg_path.name}:stage3")
    else:
        flat = _validate_tier_map(payload, cfg_path.name)
        stage1_models = flat
        stage3_models = dict(flat)

    return ModelRoutingConfig(
        source=str(cfg_path.resolve()),
        stage1_models=stage1_models,
        stage3_models=stage3_models,
    )


def index_triage_pages(triage_profile: dict[str, Any] | None) -> dict[int, dict[str, Any]]:
    """Map 1-based page number -> PageScanMetrics dict from triage_profile.json."""
    if not triage_profile:
        return {}
    out: dict[int, dict[str, Any]] = {}
    for entry in triage_profile.get("pages", []):
        if isinstance(entry, dict) and entry.get("page") is not None:
            out[int(entry["page"])] = entry
    return out


# ---------------------------------------------------------------------------
# Stage 1 (Vision OCR) Deterministic Routing
# ---------------------------------------------------------------------------

def _classify_stage1_page(
    page_num: int,
    scan_tier: str,
    page_metrics: dict[str, Any] | None,
) -> tuple[TierName, list[str]]:
    reasons: list[str] = []

    flags = list(page_metrics.get("flags", [])) if page_metrics else []
    eff_dpi = page_metrics.get("effective_dpi") if page_metrics else None
    type3_count = int(page_metrics.get("type3_font_count", 0)) if page_metrics else 0
    printable_ratio = float(page_metrics.get("printable_ratio", 1.0)) if page_metrics else 1.0
    img_cov = float(page_metrics.get("image_coverage_ratio", 0.0)) if page_metrics else 0.0
    text_chars = int(page_metrics.get("text_char_count", 0)) if page_metrics else 0

    # Heavy checks
    heavy_reasons: list[str] = []
    if scan_tier == "C":
        heavy_reasons.append("scan_tier=C")
    if eff_dpi is not None and float(eff_dpi) < 220.0:
        heavy_reasons.append(f"p.{page_num}:effective_dpi={eff_dpi}<220")
    bad_flags = [
        f for f in flags if f in STAGE1_HEAVY_FLAGS or str(f).startswith("rotated_")
    ]
    if bad_flags:
        heavy_reasons.append(f"p.{page_num}:flags={','.join(bad_flags)}")
    if type3_count > 0 and printable_ratio < 0.92:
        heavy_reasons.append(
            f"p.{page_num}:type3_fonts={type3_count}&printable={printable_ratio:.2f}<0.92"
        )
    if heavy_reasons:
        return "heavy", heavy_reasons

    # Standard checks
    standard_reasons: list[str] = []
    if scan_tier == "B":
        standard_reasons.append("scan_tier=B")
    if page_metrics is not None:
        if img_cov >= 0.55:
            standard_reasons.append(f"p.{page_num}:image_coverage={img_cov:.2f}>=0.55")
        if type3_count > 0:
            standard_reasons.append(f"p.{page_num}:type3_fonts={type3_count}")
        if eff_dpi is not None and float(eff_dpi) < 300.0:
            standard_reasons.append(f"p.{page_num}:effective_dpi={eff_dpi}<300")
        if text_chars < 150:
            standard_reasons.append(f"p.{page_num}:text_chars={text_chars}<150")
    if standard_reasons:
        return "standard", standard_reasons

    reasons.append(f"p.{page_num}:clean_tier_{scan_tier}_digital")
    return "light", reasons


def route_stage1_batch(
    batch_pages: list[int],
    scan_tier: str,
    triage_pages_by_num: Mapping[int, dict[str, Any]],
    config: ModelRoutingConfig,
    *,
    prior_batch_warnings: list[str] | None = None,
    is_retry: bool = False,
) -> RoutingDecision:
    """Deterministically route a Stage 1 vision OCR batch to a tier and model."""
    prior_warns = list(prior_batch_warnings or [])
    dpis = [
        float(triage_pages_by_num[p]["effective_dpi"])
        for p in batch_pages
        if p in triage_pages_by_num and triage_pages_by_num[p].get("effective_dpi") is not None
    ]
    max_img_cov = max(
        (
            float(triage_pages_by_num[p].get("image_coverage_ratio", 0.0))
            for p in batch_pages
            if p in triage_pages_by_num
        ),
        default=None,
    )
    signals: dict[str, Any] = {
        "scan_tier": scan_tier,
        "pages": list(batch_pages),
        "min_effective_dpi": min(dpis) if dpis else None,
        "max_image_coverage": round(max_img_cov, 4) if max_img_cov is not None else None,
        "is_retry": is_retry,
    }

    if is_retry and any(
        ("missing_page_anchors" in w) or ("auto_prepended_missing_anchor" in w)
        for w in prior_warns
    ):
        tier: TierName = "escalation"
        reasons = ["retry_after_anchor_warning"]
        return RoutingDecision(
            tier=tier,
            model=config.model_for("stage1", tier),
            reasons=reasons,
            signals=signals,
        )

    best_tier: TierName = "light"
    collected_reasons: list[str] = []
    for p in batch_pages:
        p_tier, p_reasons = _classify_stage1_page(
            p, scan_tier, triage_pages_by_num.get(p)
        )
        if TIER_RANK[p_tier] > TIER_RANK[best_tier]:
            best_tier = p_tier
            collected_reasons = list(p_reasons)
        elif p_tier == best_tier:
            for r in p_reasons:
                if r not in collected_reasons:
                    collected_reasons.append(r)

    return RoutingDecision(
        tier=best_tier,
        model=config.model_for("stage1", best_tier),
        reasons=collected_reasons[:6],
        signals=signals,
    )


# ---------------------------------------------------------------------------
# Stage 3 (Verbatim Reconstruction) Deterministic Routing
# ---------------------------------------------------------------------------

def _has_cross_page_display(raw_chunk_text: str, pages: list[int]) -> bool:
    if len(pages) < 2:
        return False
    lines = raw_chunk_text.splitlines()
    anchor_indices = [i for i, ln in enumerate(lines) if PAGE_ANCHOR_RE.match(ln)]
    if not anchor_indices:
        return False
    for idx in anchor_indices:
        lo = max(0, idx - 3)
        hi = min(len(lines), idx + 4)
        for j in range(lo, hi):
            if j == idx:
                continue
            if "$$" in lines[j] or r"\begin{equation" in lines[j] or r"\begin{align" in lines[j]:
                return True
    return False


def route_stage3_chunk(
    chunk_meta: Mapping[str, Any],
    raw_chunk_text: str,
    scan_tier: str,
    triage_pages_by_num: Mapping[int, dict[str, Any]],
    config: ModelRoutingConfig,
    *,
    attached_image_count: int = 0,
    is_audit_retry: bool = False,
    is_manual_retry: bool = False,
    prior_record: Mapping[str, Any] | None = None,
) -> RoutingDecision:
    """Deterministically route a Stage 3 reconstruction chunk to a tier and model."""
    pages = [int(p) for p in chunk_meta.get("pages", [])]
    density_score = int(chunk_meta.get("density_score", 0))
    inline_math = int(chunk_meta.get("inline_math", 0))
    display_math = int(chunk_meta.get("display_math", 0))
    chunk_warnings = [str(w) for w in chunk_meta.get("warnings", [])]

    math_density_ratio = round(
        (4 * inline_math + 12 * display_math) / max(density_score, 1), 4
    )
    formal_env_count = len(FORMAL_ENV_RE.findall(raw_chunk_text))
    proof_count = len(PROOF_RE.findall(raw_chunk_text))
    epistemic_tag_count = len(EPISTEMIC_TAG_RE.findall(raw_chunk_text))
    cross_page_display = _has_cross_page_display(raw_chunk_text, pages)

    degraded_pages: list[int] = []
    for p in pages:
        pm = triage_pages_by_num.get(p)
        if pm and any(f in STAGE3_PAGE_DEGRADED_FLAGS for f in pm.get("flags", [])):
            degraded_pages.append(p)

    prior_diff = (prior_record or {}).get("math_diff") or {}
    prior_anomalies = [str(f) for f in prior_diff.get("anomaly_flags", [])]
    prior_jaccard_val = prior_diff.get("token_jaccard")
    prior_low_jaccard = (
        prior_jaccard_val is not None and float(prior_jaccard_val) < 0.90
    )
    prior_hard_anomalies = [
        f for f in prior_anomalies if f.startswith(STAGE3_HARD_ANOMALY_PREFIXES)
    ]

    signals: dict[str, Any] = {
        "scan_tier": scan_tier,
        "density_score": density_score,
        "inline_math": inline_math,
        "display_math": display_math,
        "math_density_ratio": math_density_ratio,
        "formal_env_count": formal_env_count,
        "proof_count": proof_count,
        "epistemic_tag_count": epistemic_tag_count,
        "cross_page_display": cross_page_display,
        "attached_image_count": attached_image_count,
        "degraded_pages": degraded_pages,
        "is_audit_retry": is_audit_retry,
        "is_manual_retry": is_manual_retry,
        "prior_low_jaccard": prior_low_jaccard,
    }

    # 1. Escalation
    esc_reasons: list[str] = []
    if is_audit_retry:
        esc_reasons.append("retry_from_stage4_audit")
    if is_manual_retry and (prior_anomalies or prior_low_jaccard):
        esc_reasons.append("manual_retry_with_prior_issues")
    if prior_hard_anomalies:
        esc_reasons.append(f"prior_hard_anomalies={','.join(prior_hard_anomalies)}")
    if esc_reasons:
        return RoutingDecision(
            tier="escalation",
            model=config.model_for("stage3", "escalation"),
            reasons=esc_reasons,
            signals=signals,
        )

    # 2. Heavy
    heavy_reasons: list[str] = []
    if scan_tier == "C":
        heavy_reasons.append("scan_tier=C")
    if degraded_pages:
        heavy_reasons.append(f"degraded_pages={degraded_pages}")
    if density_score >= 1600:
        heavy_reasons.append(f"density_score={density_score}>=1600")
    if display_math >= 18:
        heavy_reasons.append(f"display_math={display_math}>=18")
    oversized_warns = [w for w in chunk_warnings if w.startswith(STAGE2_OVERSIZED_PREFIXES)]
    if oversized_warns:
        heavy_reasons.append(f"stage2_warning={oversized_warns[0]}")
    if epistemic_tag_count >= 3:
        heavy_reasons.append(f"epistemic_tags={epistemic_tag_count}>=3")
    if attached_image_count >= 4:
        heavy_reasons.append(f"attached_images={attached_image_count}>=4")
    if formal_env_count >= 4 and display_math >= 10:
        heavy_reasons.append(f"formal_envs={formal_env_count}&display_math={display_math}")
    if heavy_reasons:
        return RoutingDecision(
            tier="heavy",
            model=config.model_for("stage3", "heavy"),
            reasons=heavy_reasons,
            signals=signals,
        )

    # 3. Standard
    standard_reasons: list[str] = []
    if density_score >= 700:
        standard_reasons.append(f"density_score={density_score}>=700")
    if display_math >= 5:
        standard_reasons.append(f"display_math={display_math}>=5")
    if math_density_ratio >= 0.45:
        standard_reasons.append(f"math_density_ratio={math_density_ratio:.2f}>=0.45")
    if formal_env_count >= 1:
        standard_reasons.append(f"formal_envs={formal_env_count}")
    if proof_count >= 1:
        standard_reasons.append(f"proofs={proof_count}")
    if epistemic_tag_count >= 1:
        standard_reasons.append(f"epistemic_tags={epistemic_tag_count}")
    if cross_page_display:
        standard_reasons.append("cross_page_display")
    if scan_tier == "B" and display_math >= 3:
        standard_reasons.append(f"scan_tier=B&display_math={display_math}>=3")
    if standard_reasons:
        return RoutingDecision(
            tier="standard",
            model=config.model_for("stage3", "standard"),
            reasons=standard_reasons,
            signals=signals,
        )

    # 4. Light
    return RoutingDecision(
        tier="light",
        model=config.model_for("stage3", "light"),
        reasons=["low_density_prose_chunk"],
        signals=signals,
    )
