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


def telegram_is_configured() -> bool:
    return bool(TELEGRAM_ENABLED and TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)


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

    payload: dict[str, Any] = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "disable_web_page_preview": True,
        "disable_notification": (
            TELEGRAM_DISABLE_NOTIFICATIONS
            if disable_notification is None
            else bool(disable_notification)
        ),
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
        LOGGER.warning("Telegram send failed: %s", exc)
        return False, str(exc)

    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        return False, "telegram response was not valid JSON"
    if not parsed.get("ok"):
        description = str(parsed.get("description") or "telegram API returned ok=false")
        LOGGER.warning("Telegram send rejected: %s", description)
        return False, description
    return True, "ok"
