"""Localized-string helpers for the spyder-web backend.

Design: the backend never *selects* a language. It simply emits structures
where translatable fields are ``{"en": ..., "ja": ...}`` dicts (or plain
strings when only one language is available), and the frontend picks the
right one from the user's ``LangContext``.

Why not accept-language negotiation server-side?
- The same API payload is cached by the browser; locking it to one
  language would require per-language caches.
- The pyodide bundle runs client-only — there is no server at all in the
  web build. Doing resolution client-side is the only consistent model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_LOCALES_DIR = Path(__file__).resolve().parent / "locales"


def load_translations(resource: str) -> dict[str, dict[str, Any]]:
    """Load ``locales/<resource>.<lang>.json`` for every language present.

    Returns ``{lang_code: {entry_id: {field: translated_string, ...}, ...}}``
    so callers can look up ``translations["ja"]["geom.rotate3d"]["doc"]``
    without re-reading the file per request.

    Silently skips missing or malformed files — a broken translation must
    not take down the catalog.
    """
    out: dict[str, dict[str, Any]] = {}
    if not _LOCALES_DIR.is_dir():
        return out
    for f in sorted(_LOCALES_DIR.glob(f"{resource}.*.json")):
        # locales/nodes.ja.json -> "ja"
        parts = f.stem.split(".")
        if len(parts) < 2:
            continue
        lang = parts[-1]
        try:
            out[lang] = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
    return out


def localize(
    value: Any,
    overrides: dict[str, str] | None = None,
) -> Any:
    """Build a ``{"en": value, "ja": override_or_value, ...}`` dict.

    ``value`` is the English (source) string. ``overrides`` is the subset
    of other-language strings available for this field. When there are no
    overrides, returns ``value`` unchanged — the frontend's ``pick()``
    tolerates both the dict and the bare string form.
    """
    if not overrides:
        return value
    out = {"en": value}
    for lang, translated in overrides.items():
        if translated:
            out[lang] = translated
    return out
