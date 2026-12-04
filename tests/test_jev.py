"""Tests for TypeSafe AI Jev follow-up detection client and local fallback."""
from __future__ import annotations

import subprocess
import urllib.error
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from pudgy.config import Settings
from pudgy.jev import (
    DEFAULT_OPENROUTER_MODEL,
    DEFAULT_TYPESAFE_MODEL,
    OPENROUTER_SYSTEM_ONE_URL,
    TYPESAFE_SYSTEM_ONE_URL,
    JevFollowupClient,
    check_systemd_api_key,
    format_systemd_check_error,
    main,
)
from pudgy.logging import VoiceLogger


def test_jev_provider_selection_and_mock_disable(
    tmp_settings: Settings,
    logger: VoiceLogger,
) -> None:
    s_none = replace(tmp_settings, typesafe_api_key=None, openrouter_api_key=None)
    assert JevFollowupClient(s_none, logger).enabled is False
    assert JevFollowupClient(s_none, logger).provider == "local"

    s_ts = replace(tmp_settings, typesafe_api_key="ts-key", openrouter_api_key="or-key")
    c_ts = JevFollowupClient(s_ts, logger)
    assert c_ts.enabled is True
    assert c_ts.provider == "typesafe"
    assert c_ts.model == DEFAULT_TYPESAFE_MODEL

    s_or = replace(tmp_settings, typesafe_api_key=None, openrouter_api_key="or-key")
    c_or = JevFollowupClient(s_or, logger)
    assert c_or.enabled is True
    assert c_or.provider == "openrouter"
    assert c_or.model == DEFAULT_OPENROUTER_MODEL

    s_mock = replace(s_ts, mock_agent=True)
    assert JevFollowupClient(s_mock, logger).enabled is False

    s_off = replace(s_ts, jev_enabled=False)
    assert JevFollowupClient(s_off, logger).enabled is False


def test_jev_client_payload_threshold_and_error_fallback(
    tmp_settings: Settings,
    logger: VoiceLogger,
) -> None:
    seen: list[tuple[str, dict[str, str], dict[str, object], float]] = []

    def _ok_transport(
        url: str,
        headers: dict[str, str],
        body: dict[str, object],
        timeout: float,
    ) -> dict[str, object]:
        seen.append((url, headers, body, timeout))
        return {"answers": {"needs_followup": {"type": "noul", "noul": 0.08}}}

    s_ts = replace(
        tmp_settings,
        typesafe_api_key="secret-ts-123",
        jev_threshold=0.5,
        jev_timeout=2.5,
    )
    client = JevFollowupClient(s_ts, logger, transport=_ok_transport)
    decision, prob = client.decide_followup(
        "Okay. Just say the word when you need something.",
        user_command="never mind",
    )
    assert decision is False
    assert prob == pytest.approx(0.08)
    assert len(seen) == 1
    url, headers, body, timeout = seen[0]
    assert url == TYPESAFE_SYSTEM_ONE_URL
    assert headers["Authorization"] == "Bearer secret-ts-123"
    assert timeout == 2.5
    assert body["model"] == DEFAULT_TYPESAFE_MODEL
    assert body["state"] == {
        "user_command": "never mind",
        "assistant_reply": "Okay. Just say the word when you need something.",
    }

    # OpenRouter endpoint & active true response.
    s_or = replace(tmp_settings, typesafe_api_key=None, openrouter_api_key="or-secret")
    or_urls: list[str] = []

    def _or_transport(
        url: str,
        _headers: dict[str, str],
        _body: dict[str, object],
        _timeout: float,
    ) -> dict[str, object]:
        or_urls.append(url)
        return {"answers": {"needs_followup": {"type": "noul", "noul": 0.91}}}

    c_or = JevFollowupClient(s_or, logger, transport=_or_transport)
    or_dec, or_prob = c_or.decide_followup("Which list should I add that to?")
    assert or_dec is True
    assert or_prob == pytest.approx(0.91)
    assert or_urls == [OPENROUTER_SYSTEM_ONE_URL]

    # Network error safely falls back to local needs_followup() without raising.
    def _fail_transport(
        _url: str,
        _headers: dict[str, str],
        _body: dict[str, object],
        _timeout: float,
    ) -> dict[str, object]:
        raise urllib.error.URLError("offline")

    c_err = JevFollowupClient(s_ts, logger, transport=_fail_transport)
    assert c_err.decide_followup("What time?") == (True, None)
    assert c_err.decide_followup("Okay. Just say the word when you need something.") == (
        False,
        None,
    )
    assert any("Jev error" in msg for _, msg in logger.recent_entries())


def _ok_proc(args: Sequence[str], stdout: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(list(args), returncode=0, stdout=stdout, stderr="")


def _err_proc(
    args: Sequence[str],
    returncode: int,
    stderr: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(list(args), returncode=returncode, stdout="", stderr=stderr)


def test_systemd_key_found_in_unit_environment_never_leaks_secret(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_ts = "super-secret-ts-key"
    secret_or = "super-secret-or-key"

    def run_ts(args: Sequence[str], _timeout: float) -> subprocess.CompletedProcess[str]:
        return _ok_proc(
            args,
            stdout=(
                "LoadState=loaded\n"
                f'Environment="OTHER=hello world" TYPESAFE_API_KEY={secret_ts}\n'
                "EnvironmentFiles=\n"
            ),
        )

    res_ts = check_systemd_api_key(
        "pudgy-voice.service",
        run_cmd=run_ts,
        which=lambda _n: "/usr/bin/systemctl",
        environ={},
    )
    assert res_ts.ok is True
    assert res_ts.key_name == "TYPESAFE_API_KEY"
    assert res_ts.source == "systemd unit pudgy-voice.service Environment="
    assert secret_ts not in repr(res_ts)

    def run_or(args: Sequence[str], _timeout: float) -> subprocess.CompletedProcess[str]:
        return _ok_proc(
            args,
            stdout=(
                "LoadState=loaded\n"
                f"Environment='OTHER=two words' OPENROUTER_API_KEY={secret_or}\n"
                "EnvironmentFiles=\n"
            ),
        )

    monkeypatch.setattr("pudgy.jev.shutil.which", lambda _n: "/usr/bin/systemctl")
    monkeypatch.setattr("pudgy.jev._run_cmd", run_or)
    rc = main(["--check-systemd", "pudgy-voice.service"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "[OK] Jev API key detected: OPENROUTER_API_KEY" in captured.out
    assert secret_or not in captured.out
    assert secret_or not in captured.err


def test_systemd_key_found_in_environment_file(tmp_path: Path) -> None:
    env_file = tmp_path / "pudgy.env"
    secret = "ts-from-env-file"
    env_file.write_text(
        "# comment line\n"
        'TYPESAFE_API_KEY=""\n'
        f'export OPENROUTER_API_KEY="{secret}"\n',
        encoding="utf-8",
    )

    def run_cmd(args: Sequence[str], _timeout: float) -> subprocess.CompletedProcess[str]:
        return _ok_proc(
            args,
            stdout=(
                "LoadState=loaded\n"
                "Environment=\n"
                f"EnvironmentFiles={env_file} (ignore_errors=no)\n"
            ),
        )

    res = check_systemd_api_key(
        run_cmd=run_cmd,
        which=lambda _n: "/usr/bin/systemctl",
        environ={},
    )
    assert res.ok is True
    assert res.key_name == "OPENROUTER_API_KEY"
    assert res.source == f"EnvironmentFile {env_file}"
    assert secret not in repr(res)


def test_systemd_environment_file_error_handling(tmp_path: Path) -> None:
    missing_req = tmp_path / "missing_required.env"

    def run_missing_req(args: Sequence[str], _timeout: float) -> subprocess.CompletedProcess[str]:
        return _ok_proc(
            args,
            stdout=(
                "LoadState=loaded\n"
                "Environment=\n"
                f"EnvironmentFiles={missing_req} (ignore_errors=no)\n"
            ),
        )

    res_fail = check_systemd_api_key(
        run_cmd=run_missing_req,
        which=lambda _n: "/usr/bin/systemctl",
        environ={},
    )
    assert res_fail.ok is False
    assert res_fail.error is not None
    assert str(missing_req) in res_fail.error
    assert res_fail.remediation is not None

    missing_opt = tmp_path / "missing_optional.env"
    valid_file = tmp_path / "valid.env"
    valid_file.write_text("TYPESAFE_API_KEY='from-second-file'\n", encoding="utf-8")

    def run_missing_opt(args: Sequence[str], _timeout: float) -> subprocess.CompletedProcess[str]:
        return _ok_proc(
            args,
            stdout=(
                "LoadState=loaded\n"
                "Environment=\n"
                f"EnvironmentFiles={missing_opt} (ignore_errors=yes) "
                f"{valid_file} (ignore_errors=no)\n"
            ),
        )

    res_ok = check_systemd_api_key(
        run_cmd=run_missing_opt,
        which=lambda _n: "/usr/bin/systemctl",
        environ={},
    )
    assert res_ok.ok is True
    assert res_ok.key_name == "TYPESAFE_API_KEY"
    assert res_ok.source == f"EnvironmentFile {valid_file}"


def test_systemd_key_found_in_user_manager_environment() -> None:
    secret = "mgr-secret"

    def run_cmd(args: Sequence[str], _timeout: float) -> subprocess.CompletedProcess[str]:
        if "show" in args:
            return _ok_proc(args, stdout="LoadState=loaded\nEnvironment=\nEnvironmentFiles=\n")
        return _ok_proc(args, stdout=f"HOME=/home/jeremy\nTYPESAFE_API_KEY={secret}\n")

    res = check_systemd_api_key(
        run_cmd=run_cmd,
        which=lambda _n: "/usr/bin/systemctl",
        environ={},
    )
    assert res.ok is True
    assert res.key_name == "TYPESAFE_API_KEY"
    assert res.source == "systemd user manager environment"
    assert secret not in repr(res)


def test_systemd_key_missing_everywhere_cli_fails_loudly(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def run_cmd(args: Sequence[str], _timeout: float) -> subprocess.CompletedProcess[str]:
        if "show" in args:
            return _ok_proc(args, stdout="LoadState=loaded\nEnvironment=\nEnvironmentFiles=\n")
        return _ok_proc(args, stdout="PATH=/usr/bin:/bin\n")

    monkeypatch.setattr("pudgy.jev.shutil.which", lambda _n: "/usr/bin/systemctl")
    monkeypatch.setattr("pudgy.jev._run_cmd", run_cmd)
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    rc = main(["--check-systemd", "pudgy-voice.service"])
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out == ""
    assert "ERROR: Missing Jev API key in systemd unit pudgy-voice.service" in captured.err
    assert "override.conf" in captured.err
    assert "ask the user" in captured.err


def test_systemd_key_only_in_shell_environ_explains_not_inherited_and_hides_secret() -> None:
    shell_secret = "shell-only-secret-value-123"

    def run_cmd(args: Sequence[str], _timeout: float) -> subprocess.CompletedProcess[str]:
        if "show" in args:
            return _ok_proc(args, stdout="LoadState=loaded\nEnvironment=\nEnvironmentFiles=\n")
        return _ok_proc(args, stdout="PATH=/usr/bin:/bin\n")

    res = check_systemd_api_key(
        "pudgy-voice.service",
        run_cmd=run_cmd,
        which=lambda _n: "/usr/bin/systemctl",
        environ={"TYPESAFE_API_KEY": shell_secret},
    )
    assert res.ok is False
    assert res.error is not None
    assert "TYPESAFE_API_KEY is set in the current shell" in res.error
    assert "do not inherit shell exports" in res.error
    assert res.remediation is not None
    assert "override.conf" in res.remediation
    assert "import-environment" in res.remediation
    formatted = format_systemd_check_error(res)
    assert shell_secret not in formatted


def test_systemd_missing_systemctl_and_unloaded_unit() -> None:
    res_no_ctl = check_systemd_api_key(which=lambda _n: None, environ={})
    assert res_no_ctl.ok is False
    assert res_no_ctl.error is not None
    assert "systemctl not found on PATH" in res_no_ctl.error
    assert res_no_ctl.remediation is not None
    assert "make dev" in res_no_ctl.remediation

    def run_not_loaded(args: Sequence[str], _timeout: float) -> subprocess.CompletedProcess[str]:
        return _ok_proc(args, stdout="LoadState=not-found\nEnvironment=\nEnvironmentFiles=\n")

    res_unloaded = check_systemd_api_key(
        "pudgy-voice.service",
        run_cmd=run_not_loaded,
        which=lambda _n: "/usr/bin/systemctl",
        environ={},
    )
    assert res_unloaded.ok is False
    assert res_unloaded.error is not None
    assert "LoadState=not-found" in res_unloaded.error
    assert res_unloaded.remediation is not None
    assert "make install" in res_unloaded.remediation


def test_systemd_command_failures_never_fail_silently() -> None:
    def run_show_fail(args: Sequence[str], _timeout: float) -> subprocess.CompletedProcess[str]:
        return _err_proc(args, 1, "Failed to connect to bus: No medium found")

    res_show_fail = check_systemd_api_key(
        run_cmd=run_show_fail,
        which=lambda _n: "/usr/bin/systemctl",
        environ={},
    )
    assert res_show_fail.ok is False
    assert res_show_fail.error is not None
    assert "No medium found" in res_show_fail.error

    def run_env_timeout(args: Sequence[str], _timeout: float) -> subprocess.CompletedProcess[str]:
        if "show" in args:
            return _ok_proc(args, stdout="LoadState=loaded\nEnvironment=\nEnvironmentFiles=\n")
        raise subprocess.TimeoutExpired(cmd=list(args), timeout=5.0)

    res_timeout = check_systemd_api_key(
        run_cmd=run_env_timeout,
        which=lambda _n: "/usr/bin/systemctl",
        environ={},
    )
    assert res_timeout.ok is False
    assert res_timeout.error is not None
    assert "timed out" in res_timeout.error.lower()
