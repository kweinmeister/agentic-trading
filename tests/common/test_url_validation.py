"""Tests for SSRF and host-allowlist URL validation utilities."""

import os
from unittest.mock import MagicMock, patch

import pytest
from a2a.types import AgentInterface

from common.utils.url_validation import (
    validate_agent_card_urls,
    validate_service_url,
)


@pytest.mark.parametrize(
    ("url", "configured_url", "env", "expected"),
    [
        pytest.param(
            "http://127.0.0.1:8080/",
            None,
            {},
            "http://127.0.0.1:8080",
            id="local-loopback-allowed",
        ),
        pytest.param(
            "https://riskguard-abc.a.run.app/",
            "https://riskguard-abc.a.run.app",
            {"K_SERVICE": "simulator-service"},
            "https://riskguard-abc.a.run.app",
            id="cloud-run-configured-host-allowed",
        ),
        pytest.param(
            "http://localhost.:8080/",
            None,
            {},
            "http://localhost:8080",
            id="local-trailing-dot-normalized",
        ),
        pytest.param(
            "http://[::1]:8080/",
            None,
            {},
            "http://[::1]:8080",
            id="local-ipv6-loopback-allowed",
        ),
        pytest.param(
            "http://[fd00::1]:8080",
            None,
            {
                "K_SERVICE": "simulator-service",
                "ALLOWED_AGENT_HOSTS": "[fd00::1]",
            },
            "http://[fd00::1]:8080",
            id="explicit-allowlist-bracketed-ipv6-allowed",
        ),
        pytest.param(
            "http://smoke-riskguard:8080",
            None,
            {
                "K_SERVICE": "simulator-service",
                "ALLOWED_AGENT_HOSTS": "smoke-riskguard",
            },
            "http://smoke-riskguard:8080",
            id="explicit-allowlist-env-host-allowed",
        ),
    ],
)
def test_validate_service_url_valid(
    url: str,
    configured_url: str | None,
    env: dict[str, str],
    expected: str,
) -> None:
    """Valid and allowlisted service URLs are normalized and returned."""
    with patch.dict(os.environ, env, clear=True):
        assert validate_service_url(url, configured_url=configured_url) == expected


@pytest.mark.parametrize(
    ("url", "configured_url", "env", "error_fragment"),
    [
        pytest.param(
            "file:///etc/passwd",
            None,
            {},
            "Unsupported URL scheme",
            id="rejects-file-scheme",
        ),
        pytest.param(
            "http://user:pass@127.0.0.1:8080",
            None,
            {},
            "embedded credentials",
            id="rejects-embedded-credentials",
        ),
        pytest.param(
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://metadata.google.internal",
            {},
            "metadata host",
            id="rejects-gcp-metadata-host",
        ),
        pytest.param(
            "http://metadata.google.internal./computeMetadata/v1/",
            None,
            {},
            "metadata host",
            id="rejects-gcp-metadata-host-trailing-dot",
        ),
        pytest.param(
            "http://169.254.169.254/latest/meta-data/",
            None,
            {},
            "metadata host",
            id="rejects-link-local-metadata-ip",
        ),
        pytest.param(
            "http://169.254.1.1:8080",
            None,
            {},
            "restricted IP",
            id="rejects-link-local-range",
        ),
        pytest.param(
            "https://evil.example.com",
            "https://riskguard-abc.a.run.app",
            {"K_SERVICE": "simulator-service"},
            "not in the allowed hosts list",
            id="rejects-arbitrary-external-host",
        ),
        pytest.param(
            "http://metadata.goog/computeMetadata/v1/",
            None,
            {"ALLOWED_AGENT_HOSTS": "metadata.goog"},
            "metadata host",
            id="rejects-metadata-goog-even-if-in-allowlist",
        ),
        pytest.param(
            "http://[::ffff:169.254.169.254]/latest/meta-data/",
            None,
            {},
            "metadata host|restricted IP",
            id="rejects-ipv4-mapped-ipv6-metadata-ip",
        ),
        pytest.param(
            "http://0.0.0.0:8080",
            None,
            {},
            "restricted IP",
            id="rejects-unspecified-ipv4",
        ),
        pytest.param(
            "http://224.0.0.1:8080",
            None,
            {},
            "restricted IP",
            id="rejects-multicast-ipv4",
        ),
        pytest.param(
            "http://127.0.0.1:99999",
            None,
            {},
            "Invalid port",
            id="rejects-out-of-range-port",
        ),
        pytest.param(
            "http://127.0.0.1:8080?foo=bar",
            None,
            {},
            "query or fragment",
            id="rejects-query-string",
        ),
        pytest.param(
            "http://127.0.0.1:8080#frag",
            None,
            {},
            "query or fragment",
            id="rejects-fragment",
        ),
        pytest.param(
            "http://127.0.0.1:8080/\x00evil",
            None,
            {},
            "control characters",
            id="rejects-nul-control-character",
        ),
        pytest.param(
            "http:///path",
            None,
            {},
            "valid hostname",
            id="rejects-missing-hostname",
        ),
        pytest.param(
            "http://127.0.0.1\\@evil.com",
            None,
            {},
            "control characters or backslashes",
            id="rejects-backslash",
        ),
        pytest.param(
            "http://127.0.0.1:8080/\x7fevil",
            None,
            {},
            "control characters",
            id="rejects-del-control-character",
        ),
        pytest.param(
            "http://127.0.0.1:8080/\r\nX-Injected: 1",
            None,
            {},
            "control characters",
            id="rejects-control-characters",
        ),
        pytest.param(
            "http://127.0.0.1:8080",
            "https://riskguard-abc.a.run.app",
            {"K_SERVICE": "simulator-service"},
            "not in the allowed hosts list",
            id="rejects-loopback-on-cloud-run",
        ),
    ],
)
def test_validate_service_url_rejected(
    url: str,
    configured_url: str | None,
    env: dict[str, str],
    error_fragment: str,
) -> None:
    """Disallowed schemes, metadata hosts, and unapproved hosts raise ValueError."""
    with (
        patch.dict(os.environ, env, clear=True),
        pytest.raises(ValueError, match=error_fragment),
    ):
        validate_service_url(url, configured_url=configured_url)


def test_validate_agent_card_urls_rejects_ssrf_interface(test_agent_card) -> None:
    """AgentCard with an interface URL pointing at metadata/disallowed host is rejected."""
    test_agent_card.supported_interfaces[
        0
    ].url = "http://metadata.google.internal/a2a/jsonrpc"
    with pytest.raises(ValueError, match="metadata host"):
        validate_agent_card_urls(
            test_agent_card,
            configured_url="http://127.0.0.1:8080",
        )


def test_validate_agent_card_urls_accepts_allowlisted_interface(
    test_agent_card,
) -> None:
    """AgentCard with an interface URL matching configured_url passes validation."""
    test_agent_card.supported_interfaces[
        0
    ].url = "https://riskguard.run.app/a2a/jsonrpc"
    with patch.dict(os.environ, {"K_SERVICE": "alphabot-service"}, clear=True):
        validate_agent_card_urls(
            test_agent_card,
            configured_url="https://riskguard.run.app",
        )


def test_validate_agent_card_urls_rejects_second_interface_ssrf(
    test_agent_card,
) -> None:
    """A valid first interface must not mask an SSRF URL on a subsequent interface."""
    test_agent_card.supported_interfaces[
        0
    ].url = "https://riskguard.run.app/a2a/jsonrpc"
    test_agent_card.supported_interfaces.append(
        AgentInterface(
            protocol_binding="HTTP+JSON",
            protocol_version="1.0",
            url="http://169.254.169.254/a2a/rest",
        ),
    )
    with (
        patch.dict(os.environ, {"K_SERVICE": "alphabot-service"}, clear=True),
        pytest.raises(ValueError, match="metadata host"),
    ):
        validate_agent_card_urls(
            test_agent_card,
            configured_url="https://riskguard.run.app",
        )


@pytest.mark.parametrize("interfaces", [[], None], ids=["empty", "none"])
def test_validate_agent_card_urls_handles_empty_interfaces(interfaces) -> None:
    """AgentCard with no supported_interfaces passes cleanly."""
    card = MagicMock(supported_interfaces=interfaces)
    validate_agent_card_urls(card, configured_url="http://127.0.0.1:8080")
