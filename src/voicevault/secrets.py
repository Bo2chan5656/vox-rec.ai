"""Secrets (e.g. the Hugging Face token) in the macOS Keychain via ``keyring`` (OPS-01).

Lookup order for :func:`get_secret`: environment variable(s) first, then the keychain
(service ``"voicevault"``, account = secret name). Env names: see :data:`ENV_VARS`; any other
secret ``name`` maps to ``name.upper()``.
"""

from __future__ import annotations

import logging
import os

log = logging.getLogger("voicevault.secrets")

SERVICE = "voicevault"

ENV_VARS: dict[str, tuple[str, ...]] = {
    "hf_token": ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"),
}


def env_names(name: str) -> tuple[str, ...]:
    return ENV_VARS.get(name, (name.upper(),))


def get_secret(name: str) -> str | None:
    """Return the secret from the environment or the keychain, or None."""
    for var in env_names(name):
        value = os.environ.get(var)
        if value:
            return value
    try:
        import keyring

        return keyring.get_password(SERVICE, name) or None
    except Exception as e:  # noqa: BLE001 - keyring backends raise various errors
        log.warning("keychain read failed for %s: %s", name, type(e).__name__)
        return None


def set_secret(name: str, value: str) -> None:
    """Store a secret in the keychain. Raises on keychain errors."""
    import keyring

    keyring.set_password(SERVICE, name, value)


def delete_secret(name: str) -> None:
    """Remove a secret from the keychain (no error if it is absent)."""
    import keyring
    from keyring.errors import PasswordDeleteError

    try:
        keyring.delete_password(SERVICE, name)
    except PasswordDeleteError:
        pass
