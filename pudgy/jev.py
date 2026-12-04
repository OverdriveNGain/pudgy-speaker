"""TypeSafe AI Jev follow-up decision client (with local heuristic fallback)."""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from pudgy.config import Settings
from pudgy.logging import VoiceLogger
from pudgy.text import needs_followup

TYPESAFE_SYSTEM_ONE_URL: str = "https://api.typesafe.ai/v1/systemone"
OPENROUTER_SYSTEM_ONE_URL: str = "https://openrouter.ai/api/v1/systemone"
DEFAULT_TYPESAFE_MODEL: str = "jev-latest"
DEFAULT_OPENROUTER_MODEL: str = "typesafe/jev-latest"
JEV_API_KEY_ENV_VARS: tuple[str, ...] = ("TYPESAFE_API_KEY", "OPENROUTER_API_KEY")

_FOLLOWUP_INSTRUCTIONS: str = (
    "Determine whether the voice assistant's reply is actively asking the user a question or "
    "prompting them to reply right now in a follow-up turn. Passive polite closings or "
    "reminders of future availability (for example 'Just say the word when you need something', "
    "'Let me know if you need anything else', 'I'm here if you need help') are FALSE."
)


class FollowupDeciderProto(Protocol):
    """Interface for deciding whether a spoken reply expects an immediate follow-up turn."""

    @property
    def enabled(self) -> bool: ...

    @property
    def provider(self) -> str: ...

    @property
    def model(self) -> str: ...

    def decide_followup(
        self,
        reply: str,
        *,
        user_command: str = "",
    ) -> tuple[bool, float | None]: ...


JsonTransport = Callable[[str, dict[str, str], dict[str, object], float], dict[str, object]]


def _http_post_json(
    url: str,
    headers: dict[str, str],
    body: dict[str, object],
    timeout: float,
) -> dict[str, object]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"unexpected Jev JSON root: {type(parsed).__name__}")
    return parsed


def _extract_noul_prob(payload: Mapping[str, object]) -> float:
    answers = payload.get("answers")
    if not isinstance(answers, Mapping):
        raise ValueError("missing 'answers' object in Jev response")
    answer = answers.get("needs_followup")
    if isinstance(answer, (int, float)) and not isinstance(answer, bool):
        return max(0.0, min(1.0, float(answer)))
    if not isinstance(answer, Mapping):
        raise ValueError("missing 'needs_followup' answer in Jev response")
    for key in ("noul", "probability", "value"):
        val = answer.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return max(0.0, min(1.0, float(val)))
    raise ValueError("missing numeric probability in Jev 'needs_followup' answer")


class JevFollowupClient:
    """Queries TypeSafe AI Jev (`noul`) over HTTPS, falling back cleanly to `needs_followup`."""

    def __init__(
        self,
        settings: Settings,
        logger: VoiceLogger,
        *,
        transport: JsonTransport | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger
        self._transport = transport or _http_post_json
        self._provider = "local"
        self._url = ""
        self._model = ""
        self._api_key = ""

        if settings.jev_enabled and not settings.mock_agent:
            if settings.typesafe_api_key:
                self._provider = "typesafe"
                self._url = settings.jev_url or TYPESAFE_SYSTEM_ONE_URL
                self._model = settings.jev_model or DEFAULT_TYPESAFE_MODEL
                self._api_key = settings.typesafe_api_key
            elif settings.openrouter_api_key:
                self._provider = "openrouter"
                self._url = settings.jev_url or OPENROUTER_SYSTEM_ONE_URL
                self._model = settings.jev_model or DEFAULT_OPENROUTER_MODEL
                self._api_key = settings.openrouter_api_key

    @property
    def enabled(self) -> bool:
        return bool(self._api_key)

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def model(self) -> str:
        return self._model

    def decide_followup(
        self,
        reply: str,
        *,
        user_command: str = "",
    ) -> tuple[bool, float | None]:
        """Return `(should_open_followup, jev_noul_score_or_none)`."""
        text = (reply or "").strip()
        if not text:
            return False, None
        if not self.enabled:
            return needs_followup(text), None

        body: dict[str, object] = {
            "model": self._model,
            "state": {
                "user_command": user_command,
                "assistant_reply": text,
            },
            "questions": {
                "needs_followup": {
                    "type": "noul",
                    "instructions": _FOLLOWUP_INSTRUCTIONS,
                    "criteria": {
                        "true": (
                            "The assistant asks a direct question, requests clarification, or "
                            "explicitly prompts the user to speak next right now."
                        ),
                        "false": (
                            "The assistant completed the turn, gave an answer, or closed with a "
                            "polite sign-off like saying the word when help is needed later."
                        ),
                    },
                }
            },
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        try:
            resp = self._transport(self._url, headers, body, self._settings.jev_timeout)
            prob = _extract_noul_prob(resp)
            return prob >= self._settings.jev_threshold, prob
        except (OSError, urllib.error.URLError, ValueError, TimeoutError) as exc:
            self._logger.log(f"followup: Jev error ({exc}), using local fallback")
            return needs_followup(text), None


@dataclass(frozen=True)
class SystemdKeyCheckResult:
    """Result of verifying whether a Jev API key is configured for the systemd service."""

    ok: bool
    key_name: str | None = None
    source: str | None = None
    error: str | None = None
    remediation: str | None = None


CommandRunner = Callable[[Sequence[str], float], subprocess.CompletedProcess[str]]

_ENV_FILE_PROP_RE = re.compile(r"(\S+)\s+\(ignore_errors=(yes|no)\)")


def _strip_matching_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def _parse_env_assignments(text: str, *, multiline: bool) -> dict[str, str]:
    """Parse KEY=VALUE assignments without exposing values in logs or errors."""
    result: dict[str, str] = {}
    if multiline:
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].lstrip()
            if "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            if not key:
                continue
            result[key] = _strip_matching_quotes(val.strip())
        return result

    try:
        tokens = shlex.split(text)
    except ValueError:
        tokens = text.split()
    for token in tokens:
        if "=" not in token:
            continue
        key, _, val = token.partition("=")
        key = key.strip()
        if not key:
            continue
        result[key] = val.strip()
    return result


def _parse_environment_files_prop(prop_value: str) -> list[tuple[Path, bool]]:
    """Parse systemd `EnvironmentFiles=` property into `(path, ignore_errors)` entries."""
    stripped = prop_value.strip()
    if not stripped:
        return []
    matches = list(_ENV_FILE_PROP_RE.finditer(stripped))
    if matches:
        return [(Path(m.group(1)), m.group(2) == "yes") for m in matches]
    entries: list[tuple[Path, bool]] = []
    for token in stripped.split():
        ignore_errors = token.startswith("-")
        raw_path = token[1:] if ignore_errors else token
        if raw_path:
            entries.append((Path(raw_path), ignore_errors))
    return entries


def _first_present_key(env: Mapping[str, str]) -> str | None:
    """Return the first configured Jev API key variable name, or None."""
    for name in JEV_API_KEY_ENV_VARS:
        val = env.get(name, "")
        if val.strip():
            return name
    return None


def _run_cmd(args: Sequence[str], timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(args),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _missing_key_remediation(unit: str) -> str:
    return (
        "ACTION REQUIRED (for OpenClaw agent or operator):\n"
        f"1. Option A (persistent, recommended): write "
        f"~/.config/systemd/user/{unit}.d/override.conf:\n"
        "     [Service]\n"
        '     Environment="TYPESAFE_API_KEY=<your-typesafe-key>"\n'
        "   (or use OPENROUTER_API_KEY), then run:\n"
        f"     chmod 600 ~/.config/systemd/user/{unit}.d/override.conf && "
        "systemctl --user daemon-reload && make run\n"
        "2. Option B (current systemd user session only, if already exported in shell):\n"
        "     systemctl --user import-environment TYPESAFE_API_KEY && make run\n"
        "   (or import OPENROUTER_API_KEY).\n"
        "3. If you do not have TYPESAFE_API_KEY or OPENROUTER_API_KEY, stop and ask the user "
        "for one — never invent a key or commit secrets to git."
    )


def check_systemd_api_key(
    unit: str = "pudgy-voice.service",
    *,
    run_cmd: CommandRunner | None = None,
    which: Callable[[str], str | None] | None = None,
    environ: Mapping[str, str] | None = None,
    timeout: float = 5.0,
) -> SystemdKeyCheckResult:
    """Verify TYPESAFE_API_KEY or OPENROUTER_API_KEY is available to the systemd user unit."""
    which_fn = which or shutil.which
    if which_fn("systemctl") is None:
        return SystemdKeyCheckResult(
            ok=False,
            error="systemctl not found on PATH.",
            remediation=(
                "ACTION REQUIRED:\n"
                f"`make run` manages the Linux systemd user service ({unit}) and requires "
                "`systemctl`.\n"
                "On macOS, export TYPESAFE_API_KEY (or OPENROUTER_API_KEY) and run "
                "`make dev` or `make dev-mock` instead."
            ),
        )

    runner = run_cmd or _run_cmd
    show_cmd = [
        "systemctl",
        "--user",
        "show",
        "--property=LoadState",
        "--property=Environment",
        "--property=EnvironmentFiles",
        unit,
    ]
    try:
        show_proc = runner(show_cmd, timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return SystemdKeyCheckResult(
            ok=False,
            error=f"Failed to query systemd unit {unit}: {exc}",
            remediation=(
                "ACTION REQUIRED:\n"
                "Verify the systemd user session is reachable "
                "(check XDG_RUNTIME_DIR and DBUS_SESSION_BUS_ADDRESS) and run:\n"
                f"  systemctl --user status {unit}"
            ),
        )

    if show_proc.returncode != 0:
        detail = (
            show_proc.stderr or show_proc.stdout or f"exit code {show_proc.returncode}"
        ).strip()
        return SystemdKeyCheckResult(
            ok=False,
            error=f"systemctl --user show {unit} failed: {detail}",
            remediation=(
                "ACTION REQUIRED:\n"
                "Verify the systemd user session is reachable "
                "(check XDG_RUNTIME_DIR and DBUS_SESSION_BUS_ADDRESS) and run:\n"
                f"  systemctl --user status {unit}"
            ),
        )

    props: dict[str, str] = {}
    for line in show_proc.stdout.splitlines():
        if "=" not in line:
            continue
        prop_name, _, prop_val = line.partition("=")
        props[prop_name.strip()] = prop_val

    load_state = props.get("LoadState", "").strip()
    if load_state != "loaded":
        return SystemdKeyCheckResult(
            ok=False,
            error=f"systemd unit {unit} is not loaded (LoadState={load_state or 'unknown'}).",
            remediation=(
                "ACTION REQUIRED:\n"
                "Install the systemd user unit, configure the Jev API key, then re-run:\n"
                "  make install\n"
                f"  mkdir -p ~/.config/systemd/user/{unit}.d\n"
                f'  printf \'[Service]\\nEnvironment="TYPESAFE_API_KEY=<your-key>"\\n\' '
                f"> ~/.config/systemd/user/{unit}.d/override.conf\n"
                f"  chmod 600 ~/.config/systemd/user/{unit}.d/override.conf\n"
                "  systemctl --user daemon-reload && make run"
            ),
        )

    unit_env = _parse_env_assignments(props.get("Environment", ""), multiline=False)
    unit_key = _first_present_key(unit_env)
    if unit_key is not None:
        return SystemdKeyCheckResult(
            ok=True,
            key_name=unit_key,
            source=f"systemd unit {unit} Environment=",
        )

    for env_path, ignore_errors in _parse_environment_files_prop(
        props.get("EnvironmentFiles", ""),
    ):
        try:
            content = env_path.read_text(encoding="utf-8")
        except OSError as exc:
            if ignore_errors:
                continue
            return SystemdKeyCheckResult(
                ok=False,
                error=f"Cannot read required EnvironmentFile {env_path} for {unit}: {exc}",
                remediation=(
                    "ACTION REQUIRED:\n"
                    f"Create/fix permissions on {env_path} or remove the broken "
                    f"EnvironmentFile= entry from {unit}, run `systemctl --user daemon-reload`, "
                    "and re-run `make run`."
                ),
            )
        file_env = _parse_env_assignments(content, multiline=True)
        file_key = _first_present_key(file_env)
        if file_key is not None:
            return SystemdKeyCheckResult(
                ok=True,
                key_name=file_key,
                source=f"EnvironmentFile {env_path}",
            )

    try:
        env_proc = runner(["systemctl", "--user", "show-environment"], timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return SystemdKeyCheckResult(
            ok=False,
            error=f"Failed to query systemd user manager environment: {exc}",
            remediation=(
                "ACTION REQUIRED:\n"
                "Check the systemd user session and retry `systemctl --user show-environment`."
            ),
        )

    if env_proc.returncode != 0:
        detail = (env_proc.stderr or env_proc.stdout or f"exit code {env_proc.returncode}").strip()
        return SystemdKeyCheckResult(
            ok=False,
            error=f"systemctl --user show-environment failed: {detail}",
            remediation=(
                "ACTION REQUIRED:\n"
                "Check the systemd user session and retry `systemctl --user show-environment`."
            ),
        )

    mgr_env = _parse_env_assignments(env_proc.stdout, multiline=True)
    mgr_key = _first_present_key(mgr_env)
    if mgr_key is not None:
        return SystemdKeyCheckResult(
            ok=True,
            key_name=mgr_key,
            source="systemd user manager environment",
        )

    caller_env = os.environ if environ is None else environ
    shell_key = _first_present_key(caller_env)
    if shell_key is not None:
        err = (
            f"Missing Jev API key in systemd unit {unit}: {shell_key} is set in the current "
            "shell, but systemd user services do not inherit shell exports."
        )
    else:
        err = (
            f"Missing Jev API key in systemd unit {unit}: neither TYPESAFE_API_KEY nor "
            "OPENROUTER_API_KEY is configured in unit Environment=, EnvironmentFile=, or "
            "systemd user environment."
        )
    return SystemdKeyCheckResult(
        ok=False,
        error=err,
        remediation=_missing_key_remediation(unit),
    )


def format_systemd_check_error(result: SystemdKeyCheckResult) -> str:
    """Format a failed SystemdKeyCheckResult for terminal and agent consumption."""
    parts: list[str] = [f"ERROR: {result.error or 'Jev API key check failed.'}"]
    if result.remediation:
        parts.append(result.remediation)
    return "\n".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for checking Jev API key availability in systemd."""
    parser = argparse.ArgumentParser(description="Verify Jev API key configuration.")
    parser.add_argument(
        "--check-systemd",
        nargs="?",
        const="pudgy-voice.service",
        metavar="UNIT",
        help="Verify TYPESAFE_API_KEY or OPENROUTER_API_KEY is configured for UNIT.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not args.check_systemd:
        parser.print_help(sys.stderr)
        return 2
    result = check_systemd_api_key(str(args.check_systemd))
    if result.ok:
        print(f"[OK] Jev API key detected: {result.key_name} ({result.source})")
        return 0
    print(format_systemd_check_error(result), file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
