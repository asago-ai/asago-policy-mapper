"""Credential redaction for assessor responses, error details, and escaping exceptions."""

from __future__ import annotations

REDACTED = "[redacted]"


class RedactedError(Exception):
    """Carrier for an escaping exception whose type cannot be safely rebuilt without the secret."""

    def __init__(self, original_type: str, message: str):
        super().__init__(f"[{original_type}] {message}")
        self.original_type = original_type


def redact_text(text: str, secret: str) -> str:
    """Replace every occurrence of ``secret`` in ``text`` with ``[redacted]``."""
    if not secret:
        return text
    return text.replace(secret, REDACTED)


def redact_payload(value: object, secret: str) -> object:
    """Recursively redact ``secret`` in strings, lists, and dict keys/values.

    Colliding redacted dict keys are numbered (``[redacted](2)``, ...) so no entry is dropped.
    """
    if not secret:
        return value
    if isinstance(value, str):
        return value.replace(secret, REDACTED)
    if isinstance(value, dict):
        redacted: dict = {}
        for key, item in value.items():
            red_key = redact_payload(key, secret)
            if red_key in redacted:
                n = 2
                while f"{red_key}({n})" in redacted:
                    n += 1
                red_key = f"{red_key}({n})"
            redacted[red_key] = redact_payload(item, secret)
        return redacted
    if isinstance(value, list):
        return [redact_payload(item, secret) for item in value]
    return value


def redact_exception(error: Exception, secret: str) -> Exception:
    """Return ``error`` with ``secret`` redacted, preserving type when safely rebuildable.

    Clean exceptions return unchanged (preserving identity). Unrebuildable constructors or
    constructors that re-inject the secret are wrapped in ``RedactedError``. Callers must
    re-raise outside the ``except`` block with ``raise escaping from None`` so ``__context__``
    cannot carry an unredacted ancestor.
    """
    message = str(error)
    if not secret or secret not in message:
        return error
    redacted_message = redact_text(message, secret)
    try:
        rebuilt = type(error)(redacted_message)
        # Verify the rebuilt exception did not re-inject the secret via class/env state.
        try:
            if secret in str(rebuilt):
                return RedactedError(type(error).__name__, redacted_message)
        except Exception:
            return RedactedError(type(error).__name__, redacted_message)
        return rebuilt
    except Exception:
        return RedactedError(type(error).__name__, redacted_message)
