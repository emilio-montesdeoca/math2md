"""Shared Windows-safe multimodal LLM CLI runner for math2md Stages 1 & 3 (stdlib-only).

Supports `@google/gemini-cli` (`gemini`, public default), Antigravity CLI (`agy`),
and arbitrary stdin-compatible custom CLIs via `--runner`, `--gemini-cmd`/`--llm-cmd`,
`--model`, and `MATH2MD_*` environment variables.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

OUTER_FENCE_RE = re.compile(
    r"^\s*```(?:markdown|md|latex|tex)?\s*\r?\n(.*?)\r?\n```\s*$",
    re.DOTALL | re.IGNORECASE,
)

ENV_RUNNER = "MATH2MD_RUNNER"
ENV_LLM_CMD = "MATH2MD_LLM_CMD"
ENV_MODEL = "MATH2MD_MODEL"
CLI_DEFAULT_MODEL_LABEL = "cli-default"


class GeminiCLIError(RuntimeError):
    """Raised when LLM CLI invocation fails after all retries."""


@dataclass(frozen=True)
class RunnerProfile:
    name: str
    base_cmd: str
    model_flag: str
    default_model: str | None
    display_name: str


RUNNER_PROFILES: dict[str, RunnerProfile] = {
    "gemini": RunnerProfile(
        name="gemini",
        base_cmd="gemini",
        model_flag="-m",
        default_model=None,
        display_name="gemini-cli",
    ),
    "agy": RunnerProfile(
        name="agy",
        base_cmd="agy --disable-slash-commands",
        model_flag="--model",
        default_model=None,
        display_name="agy",
    ),
}

VALID_RUNNERS = ("gemini", "agy", "custom")


@dataclass
class ResolvedRunner:
    runner: str
    display_name: str
    base_cmd: str
    base_tokens: list[str]
    model_flag: str
    effective_model: str | None
    model_label: str
    model_explicit: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass
class GeminiRunResult:
    text: str
    command: list[str]
    retries_used: int
    elapsed_sec: float
    effective_model: str = CLI_DEFAULT_MODEL_LABEL
    runner_name: str = "gemini-cli"


def format_image_reference(image_path: Path, cwd: Path) -> str:
    """Format an @-reference relative to cwd using POSIX slashes for CLI tools."""
    resolved_img = image_path.resolve()
    resolved_cwd = cwd.resolve()
    try:
        rel = resolved_img.relative_to(resolved_cwd)
        ref = rel.as_posix()
    except ValueError:
        ref = resolved_img.as_posix()
    return f"@{ref}"


def strip_outer_markdown_fence(text: str) -> str:
    """Unwrap a single outer ```markdown ... ``` fence if the LLM wrapped its entire output."""
    cleaned = text.strip()
    match = OUTER_FENCE_RE.match(cleaned)
    if match:
        return match.group(1).strip()
    return cleaned


def _unquote_windows_token(token: str) -> str:
    """Strip a single layer of matching outer quotes retained by shlex(posix=False)."""
    if len(token) >= 2 and token[0] == token[-1] and token[0] in ('"', "'"):
        return token[1:-1]
    return token


def split_cli_command(base_cmd: str, *, is_windows: bool | None = None) -> list[str]:
    """Split a CLI command string safely across POSIX and Windows shells."""
    win = (os.name == "nt") if is_windows is None else is_windows
    tokens = shlex.split(base_cmd, posix=(not win))
    if win:
        tokens = [_unquote_windows_token(tok) for tok in tokens]
    return tokens


def _exe_stem(token: str) -> str:
    """Extract lowercase executable stem (e.g. 'C:\\npm\\gemini.cmd' -> 'gemini')."""
    name = token.replace("\\", "/").rsplit("/", 1)[-1]
    return Path(name).stem.lower()


def extract_model_from_tokens(tokens: list[str]) -> tuple[str | None, str | None]:
    """Return (model_id, flag) from CLI tokens, supporting -m/--model and '=' forms."""
    found_model: str | None = None
    found_flag: str | None = None
    i = 1  # skip executable token
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("-m", "--model"):
            if i + 1 < len(tokens):
                found_model = tokens[i + 1]
                found_flag = tok
                i += 2
                continue
        elif tok.startswith("--model="):
            val = tok.split("=", 1)[1]
            if val:
                found_model = val
                found_flag = "--model"
        elif tok.startswith("-m="):
            val = tok.split("=", 1)[1]
            if val:
                found_model = val
                found_flag = "-m"
        i += 1
    return found_model, found_flag


def set_model_in_tokens(
    tokens: list[str],
    model: str | None,
    model_flag: str,
) -> list[str]:
    """Return a copy of tokens with any existing -m/--model removed and `model` applied."""
    if not tokens:
        return []
    out = [tokens[0]]
    i = 1
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("-m", "--model"):
            i += 2 if (i + 1 < len(tokens)) else 1
            continue
        if tok.startswith("--model=") or tok.startswith("-m="):
            i += 1
            continue
        out.append(tok)
        i += 1
    if model:
        out.extend([model_flag, model])
    return out


def resolve_runner_config(
    *,
    runner: str | None = None,
    gemini_cmd: str | None = None,
    model: str | None = None,
    env: Mapping[str, str] | None = None,
) -> ResolvedRunner:
    """Resolve effective runner profile, CLI command, model flag, and model ID.

    Precedence for effective model:
      1. Explicit CLI `model` argument
      2. Model embedded in `--gemini-cmd` / `MATH2MD_LLM_CMD`
      3. `MATH2MD_MODEL` environment variable
      4. Runner profile default (`None`, delegating to the CLI's own default model)
    """
    env_map = os.environ if env is None else env
    env_runner = (env_map.get(ENV_RUNNER) or "").strip().lower() or None
    env_cmd = (env_map.get(ENV_LLM_CMD) or "").strip() or None
    env_model = (env_map.get(ENV_MODEL) or "").strip() or None

    cli_cmd = (gemini_cmd or "").strip() or None
    cli_model = (model or "").strip() or None
    chosen_cmd = cli_cmd or env_cmd

    chosen_runner = (runner.strip().lower() if runner else None) or env_runner
    if chosen_runner is None:
        if chosen_cmd:
            probe_tokens = split_cli_command(chosen_cmd)
            stem = _exe_stem(probe_tokens[0]) if probe_tokens else ""
            if stem == "agy":
                chosen_runner = "agy"
            elif stem == "gemini":
                chosen_runner = "gemini"
            else:
                chosen_runner = "custom"
        else:
            chosen_runner = "gemini"

    if chosen_runner not in VALID_RUNNERS:
        raise GeminiCLIError(
            f"Unsupported runner {chosen_runner!r}; expected one of {VALID_RUNNERS}."
        )

    if chosen_cmd:
        effective_cmd = chosen_cmd
    elif chosen_runner in RUNNER_PROFILES:
        effective_cmd = RUNNER_PROFILES[chosen_runner].base_cmd
    else:
        raise GeminiCLIError(
            "Runner 'custom' requires --gemini-cmd / --llm-cmd or MATH2MD_LLM_CMD."
        )

    tokens = split_cli_command(effective_cmd)
    if not tokens:
        raise GeminiCLIError("Empty --gemini-cmd / MATH2MD_LLM_CMD value.")

    stem = _exe_stem(tokens[0])
    is_agy = (chosen_runner == "agy") or (stem == "agy")
    warnings: list[str] = []
    if is_agy and "--disable-slash-commands" not in tokens[1:]:
        warnings.append(
            "agy_missing_disable_slash_commands: recommended flag '--disable-slash-commands' "
            "is not present in command; LaTeX/prompt tokens may trigger slash commands."
        )

    embedded_model, embedded_flag = extract_model_from_tokens(tokens)

    if is_agy:
        model_flag = "--model"
        display_name = "agy"
    elif stem == "gemini" or chosen_runner == "gemini":
        model_flag = embedded_flag or "-m"
        display_name = "gemini-cli"
    else:
        model_flag = embedded_flag or "-m"
        display_name = stem or "custom-cli"

    profile = RUNNER_PROFILES.get(chosen_runner)
    if cli_model:
        effective_model: str | None = cli_model
        model_explicit = True
    elif embedded_model:
        effective_model = embedded_model
        model_explicit = False
    elif env_model:
        effective_model = env_model
        model_explicit = True
    else:
        effective_model = profile.default_model if profile else None
        model_explicit = False

    return ResolvedRunner(
        runner="agy" if is_agy else chosen_runner,
        display_name=display_name,
        base_cmd=effective_cmd,
        base_tokens=tokens,
        model_flag=model_flag,
        effective_model=effective_model,
        model_label=effective_model or CLI_DEFAULT_MODEL_LABEL,
        model_explicit=model_explicit,
        warnings=warnings,
    )


def _which_executable(exe: str) -> str | None:
    resolved = shutil.which(exe)
    if not resolved and os.name == "nt":
        for suffix in (".cmd", ".exe", ".bat"):
            candidate = shutil.which(exe + suffix)
            if candidate:
                return candidate
    return resolved


def _locate_executable(exe: str) -> str:
    resolved = _which_executable(exe)
    if resolved:
        return resolved

    stem = _exe_stem(exe)
    if stem == "gemini":
        if _which_executable("agy"):
            raise GeminiCLIError(
                f"Could not locate LLM CLI executable {exe!r} in PATH. "
                "Detected 'agy' in PATH — pass --runner agy (or set MATH2MD_RUNNER=agy) "
                "to use it instead, install Node.js + @google/gemini-cli, "
                "or pass --llm-cmd / --dry-run."
            )
        raise GeminiCLIError(
            f"Could not locate LLM CLI executable {exe!r} in PATH. "
            "Install Node.js + @google/gemini-cli (`npm install -g @google/gemini-cli`), "
            "or use another installed CLI via --runner agy / --llm-cmd / MATH2MD_RUNNER "
            "(or inspect prompts without calling an LLM via --dry-run)."
        )

    raise GeminiCLIError(
        f"Could not locate LLM CLI executable {exe!r} in PATH. "
        "Ensure it is installed and on PATH, or pass --runner / --llm-cmd / "
        "MATH2MD_LLM_CMD / --dry-run."
    )


def _resolve_command(
    base_cmd: str,
    model: str | None,
    extra_args: list[str],
    *,
    model_flag: str | None = None,
    override_embedded_model: bool = False,
) -> list[str]:
    tokens = split_cli_command(base_cmd)
    if not tokens:
        raise GeminiCLIError("Empty --gemini-cmd value.")

    resolved = _locate_executable(tokens[0])
    stem = _exe_stem(tokens[0])
    embedded_model, embedded_flag = extract_model_from_tokens(tokens)

    effective_flag = model_flag or ("--model" if stem == "agy" else (embedded_flag or "-m"))

    cmd = [resolved, *tokens[1:]]
    if model:
        if override_embedded_model:
            cmd = set_model_in_tokens(cmd, model, effective_flag)
        elif embedded_model is None:
            cmd.extend([effective_flag, model])
        elif stem == "agy" and embedded_flag == "-m":
            # Normalize accidental -m on agy to --model
            cmd = set_model_in_tokens(cmd, embedded_model, "--model")

    cmd.extend(extra_args)
    return cmd


def invoke_gemini_cli(
    prompt: str,
    image_paths: list[Path] | None = None,
    *,
    gemini_cmd: str | None = None,
    runner: str | None = None,
    model: str | None = None,
    override_embedded_model: bool = False,
    extra_args: list[str] | None = None,
    cwd: Path | None = None,
    timeout_sec: int = 300,
    max_retries: int = 3,
    retry_delay_sec: float = 4.0,
    unwrap_fence: bool = True,
) -> GeminiRunResult:
    """Invoke configured LLM CLI via UTF-8 stdin with optional @image attachments."""
    run_cwd = (cwd or Path.cwd()).resolve()
    images = image_paths or []

    full_prompt = prompt
    if images:
        refs = [format_image_reference(p, run_cwd) for p in images]
        attachment_block = (
            "Attached page scan image(s) for visual verification (in order):\n"
            + "\n".join(refs)
            + "\n\n"
        )
        full_prompt = attachment_block + prompt

    cfg = resolve_runner_config(runner=runner, gemini_cmd=gemini_cmd, model=model)
    cmd = _resolve_command(
        cfg.base_cmd,
        cfg.effective_model,
        list(extra_args or []),
        model_flag=cfg.model_flag,
        override_embedded_model=override_embedded_model or cfg.model_explicit,
    )
    actual_model, _ = extract_model_from_tokens(cmd)
    effective_model_label = actual_model or cfg.model_label

    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")

    last_err = ""
    start_time = time.monotonic()

    for attempt in range(max_retries + 1):
        try:
            proc = subprocess.run(
                cmd,
                input=full_prompt,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(run_cwd),
                env=env,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired as exc:
            last_err = f"Timed out after {timeout_sec}s: {exc}"
        except OSError as exc:
            raise GeminiCLIError(f"Failed to launch {cmd[0]}: {exc}") from exc
        else:
            stdout = (proc.stdout or "").strip()
            stderr = (proc.stderr or "").strip()
            if proc.returncode == 0 and stdout:
                output = strip_outer_markdown_fence(stdout) if unwrap_fence else stdout
                return GeminiRunResult(
                    text=output,
                    command=cmd,
                    retries_used=attempt,
                    elapsed_sec=round(time.monotonic() - start_time, 2),
                    effective_model=effective_model_label,
                    runner_name=cfg.display_name,
                )
            last_err = (
                f"exit={proc.returncode}; stderr={stderr[:600]!r}; "
                f"stdout_len={len(stdout)}"
            )

        if attempt < max_retries:
            sleep_s = retry_delay_sec * (2**attempt)
            print(
                f"  [{cfg.display_name}] attempt {attempt + 1} failed ({last_err}); "
                f"retrying in {sleep_s:.1f}s...",
                flush=True,
            )
            time.sleep(sleep_s)

    raise GeminiCLIError(
        f"{cfg.display_name} CLI failed after {max_retries + 1} attempt(s): {last_err}"
    )
