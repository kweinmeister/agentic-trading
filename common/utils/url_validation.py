"""SSRF and host-allowlist validation utilities for agent service URLs."""

import ipaddress
import os
from urllib.parse import urlparse

BLOCKED_METADATA_HOSTS: frozenset[str] = frozenset(
    {
        "metadata.google.internal",
        "metadata.goog",
        "169.254.169.254",
    },
)
LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def validate_service_url(
    url: str,
    *,
    configured_url: str | None = None,
    allowed_hosts_env: str = "ALLOWED_AGENT_HOSTS",
) -> str:
    """Validate an agent service URL against SSRF rules and a host allowlist.

    Args:
        url: The candidate service URL to validate.
        configured_url: The trusted default/configured URL for this service.
        allowed_hosts_env: Optional env var containing comma-separated extra allowed hosts.

    Returns:
        The normalized URL (stripped, without trailing slash).

    Raises:
        ValueError: If the URL is malformed, uses a disallowed scheme, targets
            metadata/link-local addresses, or is not in the allowed hosts list.

    """
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch == "\\" for ch in url):
        msg = "Service URL must not contain control characters or backslashes."
        raise ValueError(msg)

    normalized = url.strip().rstrip("/")
    parsed = urlparse(normalized)

    if parsed.scheme not in ("http", "https"):
        msg = f"Unsupported URL scheme '{parsed.scheme}'; only http and https are allowed."
        raise ValueError(msg)

    if not parsed.hostname:
        msg = "Service URL must include a valid hostname."
        raise ValueError(msg)

    if parsed.username is not None or parsed.password is not None:
        msg = "Service URL must not contain embedded credentials."
        raise ValueError(msg)

    if parsed.query or parsed.fragment:
        msg = "Service URL must not contain query or fragment components."
        raise ValueError(msg)

    try:
        _ = parsed.port
    except ValueError as e:
        msg = f"Invalid port in service URL: {e}"
        raise ValueError(msg) from e

    host = parsed.hostname.lower().rstrip(".")

    if host in BLOCKED_METADATA_HOSTS:
        msg = f"Access to metadata host '{host}' is forbidden."
        raise ValueError(msg)

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None

    if ip is not None:
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if str(ip) in BLOCKED_METADATA_HOSTS:
            msg = f"Access to metadata host '{host}' is forbidden."
            raise ValueError(msg)
        if ip.is_link_local or ip.is_unspecified or ip.is_multicast:
            msg = f"Access to restricted IP address '{host}' is forbidden."
            raise ValueError(msg)

    allowed_hosts: set[str] = set()
    if configured_url:
        configured_host = urlparse(configured_url.strip()).hostname
        if configured_host:
            cfg_norm = configured_host.lower().rstrip(".")
            if cfg_norm not in BLOCKED_METADATA_HOSTS:
                allowed_hosts.add(cfg_norm)

    if extra_hosts := os.environ.get(allowed_hosts_env, ""):
        for raw_host in extra_hosts.split(","):
            cleaned = raw_host.strip().lower().rstrip(".").strip("[]")
            if cleaned and cleaned not in BLOCKED_METADATA_HOSTS:
                allowed_hosts.add(cleaned)

    # Allow loopback in local development/tests, but not when running on Cloud Run.
    if "K_SERVICE" not in os.environ:
        allowed_hosts.update(LOOPBACK_HOSTS)

    if host not in allowed_hosts:
        msg = f"Service URL host '{host}' is not in the allowed hosts list."
        raise ValueError(msg)

    # Reconstruct URL from canonical matched host and validated components
    # (normalizes trailing dots and breaks raw-input taint propagation).
    matched_host = next(h for h in allowed_hosts if h == host)
    scheme = "https" if parsed.scheme == "https" else "http"
    formatted_host = f"[{matched_host}]" if ":" in matched_host else matched_host
    port_suffix = f":{parsed.port}" if parsed.port is not None else ""
    path = parsed.path.rstrip("/")
    return f"{scheme}://{formatted_host}{port_suffix}{path}"


def validate_agent_card_urls(
    agent_card: object,
    *,
    configured_url: str | None = None,
    allowed_hosts_env: str = "ALLOWED_AGENT_HOSTS",
) -> None:
    """Validate all interface URLs advertised by a resolved A2A AgentCard."""
    interfaces = getattr(agent_card, "supported_interfaces", None) or []
    for interface in interfaces:
        iface_url = getattr(interface, "url", None)
        if iface_url:
            validate_service_url(
                iface_url,
                configured_url=configured_url,
                allowed_hosts_env=allowed_hosts_env,
            )
