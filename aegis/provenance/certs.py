"""Local signing identity for Content Credentials.

Creates (once) a private root CA and a creator signing certificate that satisfy the C2PA certificate
profile (ES256, digitalSignature, emailProtection EKU, SKI/AKI). Files signed with it carry a
cryptographically valid signature, but because the root is *yours* and not on the public C2PA trust
list, other tools will correctly report the signer as "unrecognised" until you obtain a certificate from
a recognised issuer. Replace ``signer.pem`` / ``signer.key`` in ``AEGIS_HOME/keys`` to use one.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from dataclasses import dataclass
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from .. import config

CA_VALID_DAYS = 3650
LEAF_VALID_DAYS = 365


@dataclass
class Identity:
    name: str
    chain_pem: bytes            # leaf first, then the root
    key_pem: bytes
    fingerprint: str            # SHA-256 of the leaf certificate
    expires: str
    ca_pem: bytes


def _write_private(path: Path, data: bytes) -> None:
    path.write_bytes(data)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _name(cn: str, org: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COUNTRY_NAME, "ZZ"),
                      x509.NameAttribute(NameOID.ORGANIZATION_NAME, org),
                      x509.NameAttribute(NameOID.COMMON_NAME, cn)])


def _pem_key(key) -> bytes:
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption())


def _make_ca() -> tuple[bytes, bytes]:
    key = ec.generate_private_key(ec.SECP256R1())
    now = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=5)
    name = _name("AegisShield Local Root CA", "AegisShield (local)")
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now)
            .not_valid_after(now + dt.timedelta(days=CA_VALID_DAYS))
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(x509.KeyUsage(digital_signature=False, content_commitment=False, key_encipherment=False,
                                         data_encipherment=False, key_agreement=False, key_cert_sign=True,
                                         crl_sign=True, encipher_only=False, decipher_only=False), critical=True)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
            .sign(key, hashes.SHA256()))
    return cert.public_bytes(serialization.Encoding.PEM), _pem_key(key)


def _make_leaf(ca_pem: bytes, ca_key_pem: bytes, creator: str) -> tuple[bytes, bytes]:
    ca = x509.load_pem_x509_certificate(ca_pem)
    ca_key = serialization.load_pem_private_key(ca_key_pem, None)
    key = ec.generate_private_key(ec.SECP256R1())
    now = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=5)
    cert = (x509.CertificateBuilder().subject_name(_name(creator, "AegisShield Creator"))
            .issuer_name(ca.subject).public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now).not_valid_after(now + dt.timedelta(days=LEAF_VALID_DAYS))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.KeyUsage(digital_signature=True, content_commitment=False, key_encipherment=False,
                                         data_encipherment=False, key_agreement=False, key_cert_sign=False,
                                         crl_sign=False, encipher_only=False, decipher_only=False), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.EMAIL_PROTECTION]), critical=False)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
            .sign(ca_key, hashes.SHA256()))
    return cert.public_bytes(serialization.Encoding.PEM), _pem_key(key)


def load_identity(creator_name: str | None = None) -> Identity:
    """Return the signing identity, creating or re-issuing it if needed."""
    config.ensure_dirs()
    d = config.KEYS_DIR
    ca_pem_p, ca_key_p = d / "root_ca.pem", d / "root_ca.key"
    leaf_p, leaf_key_p, meta_p = d / "signer.pem", d / "signer.key", d / "identity.json"

    if not ca_pem_p.exists():
        ca_pem, ca_key = _make_ca()
        ca_pem_p.write_bytes(ca_pem)
        _write_private(ca_key_p, ca_key)
    ca_pem, ca_key = ca_pem_p.read_bytes(), ca_key_p.read_bytes()

    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    name = creator_name or meta.get("name") or "AegisShield Creator"
    need = (not leaf_p.exists()) or meta.get("name") != name
    if not need:
        leaf = x509.load_pem_x509_certificate(leaf_p.read_bytes().split(b"-----END CERTIFICATE-----")[0]
                                              + b"-----END CERTIFICATE-----\n")
        need = leaf.not_valid_after_utc < dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=14)
    if need:
        leaf_pem, leaf_key = _make_leaf(ca_pem, ca_key, name)
        leaf_p.write_bytes(leaf_pem + ca_pem)
        _write_private(leaf_key_p, leaf_key)
        meta_p.write_text(json.dumps({"name": name}))
    chain = leaf_p.read_bytes()
    leaf_cert = x509.load_pem_x509_certificate(chain.split(b"-----END CERTIFICATE-----")[0] + b"-----END CERTIFICATE-----\n")
    return Identity(name=name, chain_pem=chain, key_pem=leaf_key_p.read_bytes(),
                    fingerprint=leaf_cert.fingerprint(hashes.SHA256()).hex(),
                    expires=leaf_cert.not_valid_after_utc.date().isoformat(), ca_pem=ca_pem)
