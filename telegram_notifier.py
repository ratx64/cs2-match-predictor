from __future__ import annotations

import json
import logging
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from config import (
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_CHAT_ID,
    TELEGRAM_DISABLE_NOTIFICATIONS,
    TELEGRAM_ENABLED,
)

LOGGER = logging.getLogger(__name__)

# Bot API hard cap is 4096; stay under it so a long daily card still delivers.
TELEGRAM_MAX_MESSAGE_CHARS = 3500


def telegram_is_configured() -> bool:
    return bool(TELEGRAM_ENABLED and TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)


def _split_telegram_text(text: str, limit: int = TELEGRAM_MAX_MESSAGE_CHARS) -> list[str]:
    if len(text) <= limit:
        return [text] if text else [""]
    chunks: list[str] = []
    remaining = text
    while remaining:
        if len(remaining) <= limit:
            chunks.append(remaining)
            break
        cut = remaining.rfind("\n", 0, limit)
        if cut <= 0:
            cut = limit
        chunks.append(remaining[:cut])
        remaining = remaining[cut:].lstrip("\n")
    return chunks


def _telegram_error_detail(exc: BaseException) -> str:
    if isinstance(exc, HTTPError):
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
            parsed = json.loads(body)
            description = parsed.get("description")
            if description:
                return str(description)
        except Exception:
            pass
        if body:
            return f"HTTP {exc.code}: {body[:200]}"
        return f"HTTP {exc.code}: {exc.reason}"
    return str(exc)


def send_telegram_message(
    text: str,
    *,
    disable_notification: bool | None = None,
    timeout_seconds: int = 15,
) -> tuple[bool, str]:
    if not TELEGRAM_ENABLED:
        return False, "telegram disabled in config"
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return False, "missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID"

    mute = (
        TELEGRAM_DISABLE_NOTIFICATIONS
        if disable_notification is None
        else bool(disable_notification)
    )
    last_detail = "ok"
    for chunk in _split_telegram_text(text):
        ok, last_detail = _post_telegram_message(
            chunk, disable_notification=mute, timeout_seconds=timeout_seconds
        )
        if not ok:
            return False, last_detail
    return True, last_detail


def _post_telegram_message(
    text: str,
    *,
    disable_notification: bool,
    timeout_seconds: int,
) -> tuple[bool, str]:
    payload: dict[str, Any] = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "disable_web_page_preview": True,
        "disable_notification": disable_notification,
    }
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    request = Request(
        url,
        data=json.dumps(payload, ensure_ascii=True).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            body = response.read().decode("utf-8", errors="replace")
    except (HTTPError, URLError, OSError) as exc:
        detail = _telegram_error_detail(exc)
        LOGGER.warning("Telegram send failed: %s", detail)
        return False, detail

    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        return False, "telegram response was not valid JSON"
    if not parsed.get("ok"):
        description = str(parsed.get("description") or "telegram API returned ok=false")
        LOGGER.warning("Telegram send rejected: %s", description)
        return False, description
    return True, "ok"
