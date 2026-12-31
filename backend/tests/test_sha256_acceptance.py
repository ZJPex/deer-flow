"""Raw-byte SHA256 acceptance contracts."""

import hashlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from deerflow.subagents import acceptance_checks as checks


@pytest.mark.parametrize("content", [b"", b"\xff\x00\r\n", b"a" * 50000], ids=["empty", "binary", "cap"])
@pytest.mark.parametrize("matches", [True, False])
def test_digest_checks_raw_bytes(tmp_path, content, matches):
    (tmp_path / "artifact.bin").write_bytes(content)
    digest = hashlib.sha256(content if matches else b"other").hexdigest().upper()
    criterion = f"file:artifact.bin sha256:{digest}"
    assert checks.parse_file_criterion(criterion) == ("file_sha256", "artifact.bin")
    verdict = checks.check_acceptance_criteria([criterion], runtime=SimpleNamespace(state={"sandbox": {"sandbox_id": "local"}}), thread_data={"workspace_path": str(tmp_path)})
    leaf = verdict["leaves"][0]
    assert (leaf["checked"], leaf["holds"]) == (True, matches)


@pytest.mark.parametrize("size,payload", [(50001, b"x"), (3, None), (3, b"xx"), (3, b"x" * 50001)], ids=["oversize", "unknown", "short", "growth"])
def test_incomplete_digest_is_unverified(tmp_path, monkeypatch, size, payload):
    reader = Mock(return_value=payload)
    monkeypatch.setattr(checks, "_read_bounded_file_content", reader)
    result = checks.check_acceptance_criteria(["file:artifact sha256:" + "a" * 64], runtime=SimpleNamespace(state={"sandbox": {"sandbox_id": "local"}}), thread_data={"workspace_path": str(tmp_path)}, size_prober=lambda *args: size)
    assert result["unchecked"]
    if size > 50000:
        reader.assert_not_called()


@pytest.mark.parametrize("digest", ["", "a" * 63, "g" * 64, "a" * 65])
def test_malformed_digest_never_reads(tmp_path, monkeypatch, digest):
    reader = Mock(side_effect=AssertionError("must not read"))
    monkeypatch.setattr(checks, "_read_bounded_file_content", reader)
    result = checks.check_acceptance_criteria([f"file:artifact sha256:{digest}"], thread_data={"workspace_path": str(tmp_path)})
    assert result["unchecked"]
    reader.assert_not_called()


@pytest.mark.parametrize("path,expected", [("missing", True), ("../outside", False)])
def test_missing_and_out_of_scope(tmp_path, path, expected):
    result = checks.check_acceptance_criteria([f"file:{path} sha256:" + "a" * 64], runtime=SimpleNamespace(state={"sandbox": {"sandbox_id": "local"}}), thread_data={"workspace_path": str(tmp_path)})
    assert (result["leaves"][0]["checked"], result["leaves"][0]["holds"]) == (expected, False)


def test_revoked_authorization_prevents_metadata(tmp_path, monkeypatch):
    from deerflow.sandbox.exceptions import SandboxError

    authorize = Mock(side_effect=SandboxError("denied"))
    monkeypatch.setattr("deerflow.authz.sandbox_authz.authorize_sandbox_execution", authorize)
    probe = Mock(side_effect=AssertionError("metadata must not be read"))
    result = checks.check_acceptance_criteria(["file:artifact sha256:" + "a" * 64], runtime=SimpleNamespace(state={"sandbox": {"sandbox_id": "local"}}), thread_data={"workspace_path": str(tmp_path)}, size_prober=probe)
    assert result["unchecked"]
    probe.assert_not_called()


def test_remote_raw_bytes_use_bounded_provider_transport(tmp_path, monkeypatch):
    import base64

    payload = b"\xff\r\n\x00"
    sandbox = Mock()
    sandbox.execute_command.return_value = "JSON\n" + base64.b64encode(payload + b"\n000").decode() + "\nEND"
    monkeypatch.setattr("deerflow.sandbox.tools.ensure_sandbox_initialized", lambda runtime: sandbox)
    result = checks.check_acceptance_criteria(["file:artifact sha256:" + hashlib.sha256(payload).hexdigest()], runtime=SimpleNamespace(state=None), thread_data={"workspace_path": str(tmp_path)}, size_prober=lambda *args: len(payload))
    assert result["all_hold"]
    assert "50001" in sandbox.execute_command.call_args.args[0]
    sandbox.read_file.assert_not_called()
