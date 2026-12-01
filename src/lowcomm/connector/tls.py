"""TLS for a coordinator that is reached directly (a VPS, a router port forward).

Behind a tunnel (Tailscale Funnel, ngrok, ...) you don't need this: the tunnel
gives you an ``https://`` URL with a CA-signed certificate.

Without a domain there is no CA-signed certificate, so the coordinator makes
its own, self-signed. A self-signed certificate proves nothing by itself, so
nodes *pin* it: the room code carries the SHA-256 fingerprint of the exact
certificate, and a node checks it before sending its key. Hostnames and CAs are
not consulted at all. The certificate is generated once and reused, because a
new one would invalidate every room code already handed out.
"""

import datetime
import hashlib
import hmac
import http.client
import os
import re
import ssl
import urllib.request
from functools import partial
from pathlib import Path

from lowcomm.connector.errors import ConnectorError

PIN_PATTERN = re.compile(r"[0-9a-f]{64}")
CERT_FILE = "cert.pem"
KEY_FILE = "key.pem"


class PinMismatch(ConnectorError):
    """The server's certificate is not the one the room code names."""

    code = "pin_mismatch"


def fingerprint(der: bytes) -> str:
    return hashlib.sha256(der).hexdigest()


def cert_fingerprint(cert_file: Path) -> str:
    return fingerprint(ssl.PEM_cert_to_DER_cert(cert_file.read_text()))


def server_context(cert_file: Path, key_file: Path) -> ssl.SSLContext:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(cert_file, key_file)
    return context


def ensure_self_signed(directory: Path) -> tuple[Path, Path]:
    """Return (cert, key) paths in ``directory``, generating them on first use."""
    cert, key = directory / CERT_FILE, directory / KEY_FILE
    if cert.exists() != key.exists():
        raise ValueError(f"{directory} has only one of {CERT_FILE}, {KEY_FILE}; remove it")
    if not cert.exists():
        directory.mkdir(parents=True, exist_ok=True)
        cert_pem, key_pem = _generate()
        _write_private(key, key_pem)
        _write_private(cert, cert_pem)
    return cert, key


def _generate() -> tuple[bytes, bytes]:
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID
    except ImportError:
        raise SystemExit("generating a certificate needs: pip install 'lowcomm[tls]'") from None

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "lowcomm coordinator")])
    now = datetime.datetime.now(datetime.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        # Trust comes from the pin, not from expiry; nodes don't check dates.
        .not_valid_after(now + datetime.timedelta(days=3650))
        .sign(key, hashes.SHA256())
    )
    key_pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    return cert.public_bytes(serialization.Encoding.PEM), key_pem


def _write_private(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ---- client side: stdlib only, so nodes need no extra packages ---------------


class _PinnedConnection(http.client.HTTPSConnection):
    def __init__(
        self, host: str, *, pin: str, timeout: float | None, context: ssl.SSLContext
    ) -> None:
        super().__init__(host, timeout=timeout, context=context)
        self._pin = pin

    def connect(self) -> None:
        super().connect()
        # Checked right after the handshake, before any request bytes (and so
        # the key) are sent.
        der = self.sock.getpeercert(binary_form=True)
        if der is None or not hmac.compare_digest(fingerprint(der), self._pin):
            self.close()
            raise PinMismatch(
                "the coordinator's TLS certificate does not match the room code: "
                "someone is in the middle, or the coordinator's certificate changed"
            )


class PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    """urllib handler that trusts exactly one certificate, by fingerprint."""

    def __init__(self, pin: str) -> None:
        if not PIN_PATTERN.fullmatch(pin):
            raise ValueError("a pin is 64 lowercase hex characters (SHA-256)")
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        # The fingerprint check replaces CA and hostname verification.
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        super().__init__(context=context)
        self._pin = pin

    def https_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        return self.do_open(
            partial(_PinnedConnection, pin=self._pin),
            req,
            context=self._context,  # type: ignore[attr-defined]
        )
